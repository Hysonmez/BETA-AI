"""1 Hz sampler for B02/B05 (stdlib only, run on O1 next to the demo).

    python3 scripts/observe.py --url http://127.0.0.1:8080/durum --pid PID --seconds 600 --out b05.csv

Columns: t_s, seq, islenen_kare, kutulu_kare, atlanan_kare, fps, jpeg_bytes, kamera, cpu_pct, rss_kib,
temps_mC (zone:value;...), cpu0_khz, error. Empty cells mean "not measured", never zero.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import time
import urllib.request
from pathlib import Path

CLK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def proc_cpu_ticks(pid: int) -> int:
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])


def rss_kib(pid: int) -> str:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return line.split()[1]
    return ""


def temps() -> str:
    out = []
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        try:
            out.append(f"{Path(z, 'type').read_text().strip()}:{Path(z, 'temp').read_text().strip()}")
        except OSError:
            continue
    return ";".join(out)


def freq() -> str:
    p = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    return p.read_text().strip() if p.exists() else ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--seconds", type=int, default=600)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    cols = ["t_s", "seq", "islenen_kare", "kutulu_kare", "atlanan_kare", "fps", "jpeg_bytes", "kamera", "cpu_pct",
            "rss_kib", "temps_mC", "cpu0_khz", "error"]
    t0 = time.monotonic()
    prev_ticks, prev_t = proc_cpu_ticks(a.pid), t0
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for i in range(1, a.seconds + 1):
            time.sleep(max(0.0, t0 + i - time.monotonic()))
            row = {c: "" for c in cols}
            now = time.monotonic()
            row["t_s"] = f"{now - t0:.3f}"
            try:
                with urllib.request.urlopen(a.url, timeout=0.8) as r:
                    st = json.load(r)
                for k in ("seq", "islenen_kare", "kutulu_kare", "atlanan_kare", "fps", "jpeg_bytes", "kamera"):
                    row[k] = st.get(k, "")
            except (OSError, ValueError) as e:
                row["error"] = type(e).__name__
            try:
                ticks = proc_cpu_ticks(a.pid)
                row["cpu_pct"] = f"{100.0 * (ticks - prev_ticks) / CLK / (now - prev_t):.1f}"
                prev_ticks, prev_t = ticks, now
                row["rss_kib"] = rss_kib(a.pid)
            except OSError:
                row["error"] = (row["error"] + " proc_gone").strip()
            row["temps_mC"], row["cpu0_khz"] = temps(), freq()
            w.writerow(row)
            f.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
