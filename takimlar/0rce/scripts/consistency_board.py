"""ADR-0030 board helper: live rest run with the consistency monitor ON + raw samples with die temperature.

Called by scripts/board_consistency_check.sh. Writes into --out:
  rest_tutarlilik.jsonl.gz   live JSONL (identity, window, event, health with "consistency", health_event, summary)
  ham_sicaklik.csv.gz        "# source=...; SIMULATED|board" line, then raw samples t, ax..gz (SI), temp_c
  ozet.json                  flag onsets, final consistency snapshot, temperature range, simulated yes/no

No injection, no stimulus. With TINY_AERO_DRY_RUN=1 the sensor is the simulated ICM-20948 and every output says
SIMULATED (organizer rule: simulated data must be labelled as such).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_aero.cli import DRY_RUN_PREFIX, make_live_source  # noqa: E402
from tiny_aero.events import JsonlLogger  # noqa: E402
from tiny_aero.inference import OnnxModel  # noqa: E402
from tiny_aero.monitor import Monitor  # noqa: E402
from tiny_aero.runtime import StopFlag, ThreadedSource, identity_record, run_stream  # noqa: E402


class RawTee:
    """Iterates a provider and streams every sample (with meta temp_c) to a gzip CSV."""

    def __init__(self, provider, path: Path):
        self.provider = provider  # runtime.sensor_stats_of looks through .provider
        self.source_id = provider.source_id
        self.nominal_rate_hz = provider.nominal_rate_hz
        self.path = path
        self.simulated = str(self.source_id).startswith(DRY_RUN_PREFIX)
        self.n = 0
        self.t_min = self.t_max = None

    def __iter__(self):
        with gzip.open(self.path, "wt", encoding="utf-8", newline="") as fh:
            # first line: where the samples come from (organizer rule: simulated data must say so); read with
            # comments="#" (numpy) / comment="#" (pandas)
            fh.write(f"# source={self.source_id}; "
                     + ("SIMULATED (simule IMU, gercek sensor degil)" if self.simulated else "board, real sensor")
                     + "\n")
            fh.write("t,ax,ay,az,gx,gy,gz,temp_c\n")
            t0 = None
            for s in self.provider:
                if t0 is None:
                    t0 = s.t_mono
                tc = s.meta.get("temp_c") if s.meta else None
                fh.write(f"{s.t_mono - t0:.6f}," + ",".join(f"{v:.6f}" for v in s.vector())
                         + ("," if tc is None else f",{float(tc):.3f}") + "\n")
                self.n += 1
                if tc is not None:
                    tc = float(tc)
                    self.t_min = tc if self.t_min is None else min(self.t_min, tc)
                    self.t_max = tc if self.t_max is None else max(self.t_max, tc)
                yield s

    def stop(self):
        stop = getattr(self.provider, "stop", None)
        if callable(stop):
            stop()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=480.0)
    ap.add_argument("--backend", default="auto", choices=("tidl", "cpu", "auto"))
    ap.add_argument("--device", default="/dev/spidev0.3")
    ap.add_argument("--spi-hz", type=int, default=1_000_000)
    ap.add_argument("--stride", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model = OnnxModel(ROOT / "model", backend=a.backend, allow_cpu_fallback=a.backend == "auto")
    m = model.manifest
    ns = SimpleNamespace(device=a.device, spi_hz=a.spi_hz, imu_read_mode=None, sensor_chain=None)
    # default chain / read mode (dlpf, poll; ADR-0034 KALDI kept poll the default) unless the environment says otherwise
    inner = make_live_source(m.sample_rate_hz, ns)
    mon = Monitor(model, stride=a.stride, consistency=True)
    max_windows = max(1, int(a.seconds * m.sample_rate_hz / a.stride))
    log_path = out / "rest_tutarlilik.jsonl.gz"
    stop = StopFlag().install()
    ident = identity_record(model, source=inner.source_id)
    with gzip.open(log_path, "wt", encoding="utf-8") as fh:
        logger = JsonlLogger(fh)
        with inner as prov:
            tee = RawTee(prov, out / "ham_sicaklik.csv.gz")
            logger.write("identity", ident)
            src = ThreadedSource(tee, maxsize=int(10 * prov.nominal_rate_hz))
            stats = run_stream(src, model, logger, stride=a.stride, stop=stop, max_windows=max_windows, monitor=mon)
    simulated = str(inner.source_id).startswith(DRY_RUN_PREFIX)
    snap = mon.consistency.snapshot()
    onsets = {}
    with gzip.open(log_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("kind") == "health_event" and r.get("category") == "consistency" and r.get("active"):
                onsets[r["flag"]] = onsets.get(r["flag"], 0) + 1
    ozet = {
        "veri": "SİMÜLASYON (simüle ICM-20948, gerçek sensör değil)" if simulated else "kart, gerçek sensör, hareketsiz",
        "simulated": simulated, "source": inner.source_id, "backend": model.info.active,
        "seconds_requested": a.seconds, "windows": stats.windows, "samples_raw": tee.n,
        "temp_c_range": [tee.t_min, tee.t_max], "flag_onsets": onsets, "n_flag_onsets_total": sum(onsets.values()),
        "consistency_final": snap, "adr": "docs/adr/0030-rest-cross-sensor-consistency.md",
    }
    (out / "ozet.json").write_text(json.dumps(ozet, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
