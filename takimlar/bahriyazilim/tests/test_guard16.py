"""Guard tests run entirely on the CPU, without a connected IMU or actuator."""
import unittest

import numpy as np

from src.guard16 import GuardedPlanner, DEADLINE_NS, MIN_STEP_NS, PREP_NS
from src.stop16 import Planner, Settings
from training.guard16 import (Clock, MS, PERIOD, ZERO, failures, fixture, nominal,
                              signature)


class Driver:
    """Inject deterministic delays or faults, leaving the real decision rule intact."""
    def __init__(self, clock, wait=0):
        self.seed = Settings.load().seed
        self.clock = clock
        self.wait = wait
        self.calls = 0
        self.extra = 0
        self.error = None
        self.output = None
        self.mu = .25

    def infer(self, x):
        self.calls += 1
        if self.error is not None:
            raise self.error
        if self.output is not None:
            return self.output
        z = np.zeros((1, 31), dtype='d')
        z[0, 0] = self.mu
        z[0, 21] = .5
        z[0, 22:] = 1. if self.calls <= self.wait else -1.
        if self.calls > self.wait:
            self.clock.now += self.extra
        return z


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.net = Driver(self.clock)
        self.app = GuardedPlanner(net=self.net, clock_ns=self.clock)

    def send(self, i, want=False, rms=.2, step=PERIOD, offset=0, g=ZERO):
        self.clock.now = i*step + offset
        return self.app.push(i, i*step, g, rms, want)

    def warm(self, step=PERIOD):
        for i in range(19):
            self.assertEqual(self.send(i, step=step)['state'], 'idle')

    def test_nominal_real_onnx_last_slot(self):
        history, target = fixture()
        labels = np.full(10, np.nan)
        labels[8] = target
        raw = Planner()
        guarded = GuardedPlanner(net=raw.net, clock_ns=self.clock)
        event = nominal(guarded, raw, self.clock, history, labels, 0)
        self.assertEqual((event['slot'], event['decision'], event['elapsed_ns']),
                         (8, 'oner', 800*MS))
        self.assertEqual(len(guarded.residuals), 1)

    def test_earlier_requests_during_warmup_and_concurrent_requests(self):
        self.net.wait = 8
        for i in range(19):
            self.assertEqual(self.send(i, True)['state'], 'warming')
        for j in range(9):
            event = self.send(19+j, True)
            self.assertEqual(event['incoming'], 'accepted' if j == 0 else 'busy')
            self.assertEqual(event['request_seq'], 19)
            self.assertEqual(event['slot'], j)
        self.assertEqual(self.net.calls, 9)
        self.assertTrue(self.app.take(event))
        self.assertEqual(self.send(28, True, 123.)['incoming'], 'busy')
        self.assertEqual(self.app.residuals, ())
        following = self.send(29, True, .75)
        self.assertEqual(following['observed_seq'], 29)
        self.assertEqual(following['incoming'], 'accepted')
        self.assertEqual(following['past'], 1)
        self.assertEqual(self.app.residuals, (2.,))

    def test_exact_900ms_allowed_one_ns_past_withheld(self):
        for extra, state in ((12*MS, 'selected'), (12*MS+1, 'aborted')):
            with self.subTest(extra=extra):
                self.app.reset()
                self.net.calls = 0
                self.net.wait = 8
                self.net.extra = extra
                self.warm(111*MS)
                for i in range(19, 28):
                    row = self.send(i, i == 19, step=111*MS)
                self.assertEqual(row['state'], state)
                self.assertEqual(row['elapsed_ns'], 888*MS+extra)
                self.assertEqual(self.app.take(row), state == 'selected')
                if state == 'selected':
                    self.assertEqual(row['release_by_ns'], row['deadline_ns'])
                else:
                    self.assertEqual(row['reason'], 'deadline')
                    self.assertIsNone(self.app.due)

    def test_prediction_not_run_after_expiry(self):
        self.net.wait = 8
        self.warm(120*MS)
        for i in range(19, 28):
            row = self.send(i, i == 19, step=120*MS)
        self.assertEqual((row['state'], row['reason']), ('aborted', 'deadline'))
        self.assertEqual(row['elapsed_ns'], 960*MS)
        self.assertEqual(self.net.calls, 8)
        self.assertIsNone(self.app.due)

    def test_preparation_boundary_includes_inference_and_queue_time(self):
        self.warm()
        self.net.extra = 8*MS
        row = self.send(19, True, offset=MIN_STEP_NS-PREP_NS-self.net.extra)
        self.assertEqual(row['preparation_floor_ns'], PREP_NS)
        self.assertEqual(row['release_by_ns'], row['checked_ns'])
        self.assertTrue(self.app.take(row))
        self.send(20)
        self.send(21, rms=.5)
        old = self.app.residuals
        row = self.send(22, True, offset=MIN_STEP_NS-PREP_NS-self.net.extra+1)
        self.assertEqual((row['state'], row['reason']), ('aborted', 'preparation'))
        self.assertIsNone(self.app.due)
        self.assertFalse(self.app.take(row))
        self.send(23, rms=100.)
        self.send(24, rms=200.)
        self.assertEqual(self.app.residuals, old)
        self.net.extra = 0
        self.assertTrue(self.app.take(self.send(25, True)))

    def test_handoff_identity_and_expiry_do_not_leak_a_label(self):
        self.warm()
        row = self.send(19, True)
        self.assertFalse(self.app.take(row.copy()))
        self.clock.now = row['release_by_ns']+1
        self.assertFalse(self.app.take(row))
        self.assertIsNone(self.app.due)
        now = self.send(20, True)
        self.assertFalse(self.app.take(row))
        self.assertTrue(self.app.take(now))
        self.assertFalse(self.app.take(now))
        self.send(21, rms=123.)
        self.assertEqual(self.app.residuals, ())
        self.send(22, rms=.75)
        self.assertEqual(self.app.residuals, (2.,))

    def test_negative_prediction_never_authorizes_but_still_tracks_imu(self):
        self.net.mu = 3.
        self.warm()
        row = self.send(19, True)
        self.assertEqual(row['decision'], 'temkinli')
        row['decision'] = 'oner'
        self.assertFalse(self.app.take(row))
        self.send(20)
        self.send(21, rms=3.)
        self.assertEqual(self.app.residuals, (0.,))

    def test_gap_on_target_discards_ticket_then_requires_new_warmup(self):
        self.warm()
        self.assertTrue(self.app.take(self.send(19, True)))
        self.send(20, rms=100.)
        self.assertEqual(self.send(22, rms=200.)['reason'], 'discontinuity')
        self.assertIsNone(self.app.due)
        self.assertEqual(self.app.residuals, ())
        self.assertEqual(self.send(23, True)['state'], 'warming')
        for i in range(24, 42):
            self.send(i)
        self.assertEqual(self.send(42, True)['past'], 0)

    def test_bad_samples_never_reach_adaptation(self):
        bad = ((np.nan, ZERO), (-1., ZERO), (1., [np.inf, 0., 0.]),
               (.2, [2., 0., 0.]), (.2, [0., 0.]), (2.e5, ZERO))
        for rms, g in bad:
            with self.subTest(rms=rms, g=g):
                self.app.reset()
                self.warm()
                self.send(19, True)
                self.send(20)
                self.assertEqual(self.send(21, rms=rms, g=g)['state'], 'reset')
                self.assertEqual(self.app.residuals, ())
                self.assertIsNone(self.app.due)

    def test_bad_time_duplicate_and_noninteger_index(self):
        self.send(0)
        self.assertEqual(self.send(0)['reason'], 'discontinuity')
        self.assertEqual(self.send(1, offset=-1)['reason'], 'timestamp')
        self.clock.now = 2*PERIOD
        self.assertEqual(self.app.push(2., 2*PERIOD, ZERO, .2)['reason'], 'timestamp')
        self.send(0)
        self.assertEqual(self.send(1, step=MIN_STEP_NS-1)['reason'], 'discontinuity')
        self.send(0)
        self.assertEqual(self.send(1, step=161*MS)['reason'], 'discontinuity')

    def test_clock_reversal_after_inference_cancels_selection(self):
        self.warm()
        self.net.extra = -1
        row = self.send(19, True)
        self.assertEqual((row['state'], row['reason']), ('reset', 'clock'))
        self.assertIsNone(self.app.due)

    def test_native_ort_failure_and_recovery(self):
        report = failures(Planner().net)
        self.assertEqual(report['native_ort']['exception'], 'InvalidArgument')
        self.assertEqual(report['inference_overrun']['elapsed_ns'], DEADLINE_NS+1)
        self.assertTrue(all(r['rejected'] and r['recovered'] for r in report.values()))

    def test_fault_in_middle_of_a_request_then_restart(self):
        self.net.wait = 1
        self.warm()
        self.assertEqual(self.send(19, True)['state'], 'wait')
        self.net.error = Exception('provider test')
        row = self.send(20, True)
        self.assertEqual((row['reason'], row['incoming']), ('inference_fault', 'busy'))
        self.net.error = None
        self.assertTrue(self.app.take(self.send(21, True)))
        self.send(22, rms=400.)
        self.send(23, rms=.5)
        self.assertEqual(self.app.residuals, (1.,))

    def test_invalid_provider_output_is_rejected(self):
        self.warm()
        for i, invalid in enumerate([np.zeros((1, 30)), np.full((1, 31), np.nan),
                                     np.ones((1, 31))*-1., np.ones((1, 31))*2.]):
            self.net.output = invalid
            row = self.send(19+i, True)
            self.assertEqual((row['state'], row['reason']), ('aborted', 'invalid_output'))
            self.assertIsNone(self.app.due)
        self.assertEqual(self.app.residuals, ())

    def test_unseen_future_samples_never_decide_the_current_request(self):
        history, _ = fixture()
        reference = Planner()
        traces = []
        for future in (0., 80.):
            guarded = GuardedPlanner(net=reference.net, clock_ns=self.clock)
            rows = []
            for i in range(30):
                self.clock.now = i*PERIOD
                x = history[i] if i <= 27 else np.full(3, future)
                r = guarded.push(i, self.clock.now, x, float(np.linalg.norm(x)))
                if r['state'] in ('wait', 'selected'):
                    rows.append(signature(r))
            traces.append(rows)
        self.assertEqual(len(traces[0]), 9)
        self.assertEqual(traces[0], traces[1])


if __name__ == '__main__':
    unittest.main()
