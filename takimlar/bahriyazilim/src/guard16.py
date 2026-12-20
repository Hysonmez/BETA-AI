"""Optional single-producer application boundary for the frozen V1.6 policy.

Only the producer of completed, contiguous IMU blocks may call push. Timestamps
are device monotonic nanoseconds, captured at block closure, not at dequeue.
There is no actuator, queue, network access or change to the trained policy.
"""
from collections import deque
from dataclasses import dataclass
import math
from numbers import Integral, Real
import time

import numpy as np

from .stop16 import Planner


DEADLINE_NS = 900_000_000
MIN_STEP_NS = 40_000_000
MAX_STEP_NS = 160_000_000
PREP_NS = 20_000_000


@dataclass(frozen=True)
class _Request:
    seq: int
    end: int


@dataclass
class _Ticket:
    due: int
    mu: float
    release_by: int
    approved: bool
    event: dict
    taken: bool = False


class _ClockFault(Exception):
    pass


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool) and x >= 0


class GuardedPlanner:
    """Single-threaded streaming adapter. A second request never pauses the first.

    Pass a physical block sequence number. Feed the RMS from the same block,
    even when the consumer does not need a measurement. The policy receives
    feedback only at the selected block + 2. Call take(row) at point of use.
    """
    def __init__(self, *, clock_ns=time.monotonic_ns, net=None):
        # Startup / weight-integrity errors must remain visible to the caller.
        self._core = Planner(net=net)
        self._clock = clock_ns
        self.reset()

    def reset(self):
        """Start a new stream. Drop pending labels and all vessel-specific state."""
        self._core.reset()
        self._history = deque(maxlen=20)
        self._active = self._ticket = self._last = self._last_now = None
        self._count = 0

    @property
    def residuals(self):
        return tuple(self._core.cal.res)

    @property
    def due(self):
        return None if self._ticket is None else self._ticket.due

    def _now(self):
        try:
            stamp = self._clock()
        except Exception as exc:
            raise _ClockFault from exc
        if not _integer(stamp) or (self._last_now is not None and stamp < self._last_now):
            raise _ClockFault
        self._last_now = int(stamp)
        return self._last_now

    def _reset(self, reason):
        self.reset()
        return dict(state='reset', decision='temkinli', reason=reason, fallback=True)

    def _discard(self):
        # decide() provisionally commits a scale on selection. Cancel just that
        # commitment, retaining earlier, already confirmed residuals.
        self._core.cal.pending = None
        self._ticket = self._active = None

    def take(self, row):
        """Recheck a positive event once, immediately before synchronous use.

        Only the exact event object returned by the last selection is accepted.
        An expired handoff cannot leave a calibration commitment behind.
        """
        t = self._ticket
        if t is None or t.taken or not t.approved or row is not t.event:
            return False
        try:
            now = self._now()
        except _ClockFault:
            self.reset()
            return False
        if now > t.release_by:
            self._discard()
            return False
        t.taken = True
        return True

    def push(self, seq, end_ns, gyro, rms, request=None):
        """Process one synchronized block. None schedules every 50th after warmup.

        Check state and decision before interpreting the result. incoming='busy'
        refers only to a second request, never to the in-flight result.
        """
        try:
            now = self._now()
            if not _integer(seq) or not _integer(end_ns) or end_ns > now:
                return self._reset('timestamp')
            seq, end_ns = int(seq), int(end_ns)
            if self._last is not None:
                prev, stamp = self._last
                if seq != prev+1 or not MIN_STEP_NS <= end_ns-stamp <= MAX_STEP_NS:
                    return self._reset('discontinuity')
            if request is not None and not isinstance(request, (bool, np.bool_)):
                return self._reset('request')
            if not isinstance(rms, Real) or isinstance(rms, bool):
                return self._reset('sample')
            try:
                g = np.asarray(gyro, dtype=np.float64)
                rms = float(rms)
            except (ValueError, TypeError, OverflowError):
                return self._reset('sample')
            if (g.shape != (3,) or not np.isfinite(g).all() or max(abs(g)) > 1000
                    or not math.isfinite(rms) or not 0 <= rms <= 1000*math.sqrt(3)
                    or math.hypot(*g) > rms + 1.e-5*max(1., rms)):
                return self._reset('sample')
            self._last = seq, end_ns
            self._history.append(g.astype(np.float32))
            want = self._count % 50 == 19 if request is None else bool(request)
            self._count += 1
            return self._step(seq, end_ns, rms, want, now)
        except _ClockFault:
            return self._reset('clock')

    def _step(self, seq, end_ns, rms, want, now):
        meta = dict(seq=seq, incoming='none')
        ticket = self._ticket
        if ticket is not None and seq == ticket.due:
            self._core.cal.observe(ticket.mu, rms)
            self._ticket = None
            meta['observed_seq'] = seq
        if want:
            if self._active is not None or self._ticket is not None:
                meta['incoming'] = 'busy'
            elif len(self._history) < 20:
                return dict(seq=seq, state='warming', incoming='warming')
            else:
                self._active = _Request(seq, end_ns)
                meta['incoming'] = 'accepted'
        active = self._active
        if active is None:
            return dict(meta, state='idle')

        j = seq-active.seq
        deadline = active.end + DEADLINE_NS
        meta.update(request_seq=active.seq, request_end_ns=active.end,
                    slot=j, deadline_ns=deadline)
        if now > deadline:
            return self._abort(meta, 'deadline', now)

        # Only the provider boundary catches arbitrary Exceptions. In particular
        # pybind11 InvalidArgument, Fail and RuntimeException can bypass RuntimeError.
        x = np.asarray(self._history)[None]
        try:
            z = self._core.net.infer(x)
        except Exception as exc:
            meta['exception'] = type(exc).__name__
            return self._abort(meta, 'inference_fault', self._now())
        if (not isinstance(z, np.ndarray) or z.shape != (1, 31)
                or z.dtype.kind != 'f' or not np.isfinite(z).all()
                or np.any(z[0, :10] < 0) or z[0, 21] < 0 or not 0 <= z[0, 20] <= 1):
            return self._abort(meta, 'invalid_output', self._now())

        row = self._core.decide(z[0], j)
        row.update(meta)
        selected = row['state'] == 'selected'
        if selected:
            # The next block is preparation. Its earliest *valid* end is 40 ms
            # away. Never let delayed delivery consume the last 20 ms of that.
            by = min(deadline, end_ns + MIN_STEP_NS - PREP_NS)
            row.update(target_seq=seq+2, release_by_ns=by)
            self._ticket = _Ticket(seq+2, row['estimate'], by, row['decision'] == 'oner', row)
            self._active = None
        # Include queueing, feature construction, provider execution and policy.
        # Check again at consumer handoff with take() if the caller was preempted.
        checked = self._now()
        if checked > deadline:
            return self._abort(meta, 'deadline', checked)
        if selected and checked > by:
            return self._abort(meta, 'preparation', checked)
        row['checked_ns'] = checked
        row['elapsed_ns'] = checked-active.end
        if selected:
            row['preparation_floor_ns'] = end_ns + MIN_STEP_NS - checked
        return row

    def _abort(self, meta, reason, checked):
        self._discard()
        return dict(meta, state='aborted', decision='temkinli', reason=reason,
                    checked_ns=checked, elapsed_ns=checked-meta['request_end_ns'], fallback=True)
