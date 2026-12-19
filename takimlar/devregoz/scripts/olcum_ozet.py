"""Summary of an observe.py CSV: B02 (60 s), B05 (600 s) and H04 (60 s without a board). Stdlib only.

    python3 scripts/olcum_ozet.py b05.csv --test B05

Rates come from counter differences over the whole run, not from the smoothed `fps` field. An unmeasured
quantity is null, never zero. Exit 1 if a criterion (docs/testler.md) fails or cannot be evaluated.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean


def column(rows, name):
    return [(float(r["t_s"]), float(r[name])) for r in rows if r.get(name) not in ("", None)]


def rate(points):
    if len(points) < 2 or points[-1][0] <= points[0][0]:
        return None
    return (points[-1][1] - points[0][1]) / (points[-1][0] - points[0][0])


def delta(points):
    return points[-1][1] - points[0][1] if len(points) >= 2 else None


def summarize(rows, test: str) -> dict:
    done, skipped = column(rows, "islenen_kare"), column(rows, "atlanan_kare")
    boxed, rss, cpu = column(rows, "kutulu_kare"), column(rows, "rss_kib"), column(rows, "cpu_pct")
    d_done, d_skip, d_box = delta(done), delta(skipped), delta(boxed)
    temps = [int(z.rsplit(":", 1)[1]) / 1000 for r in rows for z in (r.get("temps_mC") or "").split(";") if z]
    t_end = float(rows[-1]["t_s"]) if rows else 0.0
    first = [v for t, v in rss if t <= 60]
    last = [v for t, v in rss if t > t_end - 60]
    rss_pct = 100 * (mean(last) - mean(first)) / mean(first) if first and last else None
    out = {"test": test, "sure_s": t_end, "ornek": len(rows), "hatali_ornek": sum(bool(r.get("error")) for r in rows),
           "islenen_fps": rate(done), "kamera_fps": rate(column(rows, "seq")),
           "atlanma_orani": d_skip / (d_done + d_skip) if d_done is not None and d_skip is not None
           and d_done + d_skip > 0 else None,
           "kutulu_kare_orani": d_box / d_done if d_box is not None and d_done else None,
           "cpu_pct_ort": mean(v for _, v in cpu) if cpu else None,
           "rss_fark_pct": rss_pct, "sicaklik_maks_c": max(temps) if temps else None}
    checks = {"hata_yok": bool(rows) and out["hatali_ornek"] == 0}
    if test == "B02":
        checks["islenen_fps>=15"] = out["islenen_fps"] is not None and out["islenen_fps"] >= 15
    elif test == "B05":
        checks["sure>=590"] = t_end >= 590
        checks["abs(rss_fark)<=5%"] = rss_pct is not None and abs(rss_pct) <= 5
    elif test == "H04":
        checks["kutulu_kare<=5%"] = out["kutulu_kare_orani"] is not None and out["kutulu_kare_orani"] <= 0.05
    return {**out, "kontroller": checks, "pass": all(checks.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--test", choices=("B02", "B05", "H04"), required=True)
    a = ap.parse_args(argv)
    with open(a.csv, newline="", encoding="utf-8") as f:
        result = summarize(list(csv.DictReader(f)), a.test)
    a.csv.with_suffix(".ozet.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
