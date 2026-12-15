"""ADR-0027 E2: CPU cost of the ardupilot-1125 chain, v1 (ADR-0023) vs v2 (fused path + fast drain), off the board.

    python3 scripts/chain_v2_profile.py --out profil.json [--seconds 60] [--repeats 5] [--chain ardupilot-1125]

Runs the chain on the register-map simulator with an instant clock (SimClock: the wait between drains costs
nothing), so the measured time is the per-sample processing. Per run: CPU time of this thread (time.thread_time) of the whole read
loop, the part of it spent inside the simulated SPI transport (the simulator's own cost; on the board this is the
spidev ioctl instead), and the number of transport calls (ioctl-equivalents) and transfers. Reported per INPUT
sample (chip frame): CPU excluding the simulated transport, transport calls, transfers. Median over the repeats;
v1 and v2 alternate. Also checks that both runs give the same output (ADR-0027 E1, quick form).

SIMULATOR, NOT A BOARD MEASUREMENT: the board's spidev ioctl cost, SPI clock and scheduling are not modelled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
if str(HERE / "src") not in sys.path:
    sys.path.insert(0, str(HERE / "src"))

from tiny_aero.sensors.chain import CHAIN_SPECS, SensorChainProvider  # noqa: E402
from tiny_aero.sensors.icm20948_spi import Icm20948Provider  # noqa: E402
from tiny_aero.sensors.sim_icm20948 import SimClock, SimIcm20948  # noqa: E402


class TimedSim(SimIcm20948):
    """Simulator that counts transport calls and the thread CPU time spent inside them."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.calls = self.transfers = 0
        self.t_in = 0.0
        self._depth = 0

    def _timed(self, fn, *args):
        outer = self._depth == 0
        if outer:
            self.calls += 1
            t0 = time.thread_time()
        self._depth += 1
        try:
            return fn(*args)
        finally:
            self._depth -= 1
            if outer:
                self.t_in += time.thread_time() - t0

    def xfer(self, tx):
        self.transfers += 1
        return self._timed(super().xfer, tx)

    def xfer_multi(self, txs):
        return self._timed(lambda: [self.xfer(t) for t in txs])


def run_once(impl: str, chain: str, seconds: float, seed: int = 1):
    spec = CHAIN_SPECS[chain]
    clock = SimClock()
    sim = TimedSim(clock, seed=seed, phase=0.37)
    cfg = spec.chip_config(fifo_fast=(impl == "v2"))
    inner = Icm20948Provider(cfg, transport=sim, clock=clock, sleep=clock.sleep, settle_sleep=clock.sleep)
    prov = SensorChainProvider(inner, spec, impl=impl)
    n_out = int(round(seconds * spec.output_rate_hz))
    with prov:
        c0, t0, x0, tr0 = sim.calls, sim.t_in, sim.transfers, time.thread_time()
        last = None
        checksum = 0.0
        for _ in range(n_out):
            s = prov.read()
            checksum += s.ax + s.gz
            last = s
        cpu = time.thread_time() - tr0
        calls, t_in, transfers = sim.calls - c0, sim.t_in - t0, sim.transfers - x0
        frames = inner.stats.samples
    return {"impl": impl, "outputs": n_out, "input_frames": frames, "bursts": prov.bursts, "cpu_s": cpu,
            "transport_cpu_s": t_in, "transport_calls": calls, "transfers": transfers,
            "cpu_excl_transport_us_per_input": 1e6 * (cpu - t_in) / frames,
            "cpu_total_us_per_input": 1e6 * cpu / frames,
            "transport_calls_per_input": calls / frames, "transfers_per_input": transfers / frames,
            "last": [last.t_mono, last.seq, last.vector()], "checksum": checksum}


def _git() -> str:
    try:
        return subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def src_tree_sha256(root: Path = HERE / "src") -> str:
    """SHA-256 over the relative paths and bytes of every .py file under src/ (sorted): identifies the code that ran
    even where there is no .git (e.g. a synced tree in a container)."""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py")):
        h.update(p.relative_to(root).as_posix().encode() + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def git_commit(explicit: str = "") -> str:
    """--git-commit, else TINY_AERO_GIT_COMMIT, else `git rev-parse` (\"unknown\" without .git)."""
    return explicit or os.environ.get("TINY_AERO_GIT_COMMIT", "") or _git()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=60.0, help="chip time per run (60 s = 67500 input frames)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--chain", default="ardupilot-1125", choices=sorted(CHAIN_SPECS))
    ap.add_argument("--label", default="", help="environment label written into the file")
    ap.add_argument("--git-commit", default="", help="commit of the synced tree when there is no .git "
                    "(default: $TINY_AERO_GIT_COMMIT, then git rev-parse)")
    a = ap.parse_args(argv)
    runs = {"v1": [], "v2": []}
    for r in range(a.repeats):
        for impl in ("v1", "v2"):
            res = run_once(impl, a.chain, a.seconds)
            runs[impl].append(res)
            print(f"repeat {r + 1} {impl}: {res['cpu_excl_transport_us_per_input']:.2f} us/input (excl. sim), "
                  f"{res['transport_calls_per_input']:.4f} calls/input", file=sys.stderr)
    same = all(x["last"] == y["last"] and x["checksum"] == y["checksum"] for x, y in zip(runs["v1"], runs["v2"]))
    keys = ("cpu_excl_transport_us_per_input", "cpu_total_us_per_input", "transport_calls_per_input",
            "transfers_per_input")
    med = {impl: {k: statistics.median(r[k] for r in rs) for k in keys} for impl, rs in runs.items()}
    out = {"what": "ADR-0027 E2 profile: sensor chain v1 vs v2 on the register-map simulator",
           "label": "SIMULATOR, NOT A BOARD MEASUREMENT", "environment": a.label,
           "platform": {"machine": platform.machine(), "python": platform.python_version(),
                        "system": platform.system()},
           "git_commit": git_commit(a.git_commit), "src_tree_sha256": src_tree_sha256(), "chain": a.chain, "seconds_chip_time": a.seconds, "repeats": a.repeats,
           "median": med,
           "ratio_v2_over_v1": {k: med["v2"][k] / med["v1"][k] for k in keys},
           "same_output_v1_v2": same,
           "runs": {impl: [{k: v for k, v in r.items() if k not in ("last", "checksum")} for r in rs]
                    for impl, rs in runs.items()},
           "note": "cpu_excl_transport = thread CPU time of the read loop minus the time inside the simulated SPI "
                   "transport (the simulator's own cost); transport_calls = ioctl-equivalents (one per xfer, one "
                   "per xfer_multi)"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"median": med, "ratio_v2_over_v1": out["ratio_v2_over_v1"], "same_output": same}, indent=1))
    return 0 if same else 3


if __name__ == "__main__":
    sys.exit(main())
