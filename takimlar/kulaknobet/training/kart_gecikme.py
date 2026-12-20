#!/usr/bin/env python3
"""Per-window latency ON THE BOARD (T3-GEM-O1): TIDL (C7x/MMA) vs CPU-only, feature extraction separately.

  sudo su; source /opt/t3-edgeai-env; cd <repo>/takimlar/kulaknobet
  python3 training/kart_gecikme.py --n 1000 --rapor /root/kn_gecikme.json

Windows: test-seti/ornekler/*/*.wav, cycled up to --n, first --isinma calls excluded. Measures per window
  ozellik = 16 kHz window -> normalised log-mel (NumPy, Cortex-A53)
  model   = one InferenceSession.run (TIDL, or CPU in a separate process: one TIDL session per process rule)
  uc_uca  = ozellik + model + softmax + alarm update (what the live app does every 0.25 s hop)
Reports mean / p50 / p95 / p99 / max, the TIDL speed-up over CPU, and the real-time margin (hop / p99).
Refuses to call a CPU fallback "TIDL": exit 3 if TIDL was requested but not active.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
import ozellik  # noqa: E402
from metrikler import softmax  # noqa: E402
from yumusatma import Alarm, esik_yukle  # noqa: E402

HOP_MS = 250.0


def istatistik(v: list[float]) -> dict:
    a = np.asarray(v, dtype=np.float64)
    return {"n": int(a.size), "ort": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def olc(tidl: bool, n: int, isinma: int) -> dict:
    from cikarim import Cikarici, ortam_bilgisi
    norm = ozellik.normalizasyon_yukle(KOK / "src" / "normalizasyon.json")
    ayar = esik_yukle(KOK / "src" / "esik.json")
    dosyalar = sorted((KOK / "test-seti" / "ornekler").glob("*/*.wav"))
    if not dosyalar:
        raise SystemExit("no test-seti/ornekler/*/*.wav")
    pencereler = []
    for p in dosyalar:
        x, sr = ozellik.wav_oku(p)
        x = ozellik.yeniden_ornekle(x, sr) if sr != ozellik.SR else x
        if len(x) >= ozellik.PENCERE:
            pencereler.append(np.ascontiguousarray(x[:ozellik.PENCERE], dtype=np.float32))
    art = KOK / "model" / "tidl_artifacts"
    cik = Cikarici(KOK / "model" / "model.onnx", art if (tidl and art.is_dir()) else None, tidl=tidl, cekirdek=1,
                   log=lambda *a: print(*a, file=sys.stderr))
    alarm = Alarm.ayarlardan(ayar)
    oz, mo, uu = [], [], []
    try:
        for i in range(n + isinma):
            w = pencereler[i % len(pencereler)]
            t0 = time.perf_counter()
            g = ozellik.ozellik(w, norm)
            t1 = time.perf_counter()
            L = cik(g)
            t2 = time.perf_counter()
            alarm.guncelle(float(softmax(L)[1]))
            t3 = time.perf_counter()
            if i >= isinma:
                oz.append((t1 - t0) * 1e3)
                mo.append((t2 - t1) * 1e3)
                uu.append((t3 - t0) * 1e3)
        return {"saglayici": cik.saglayici, "tidl_aktif": cik.tidl_aktif, "ortam": ortam_bilgisi(),
                "ozellik_ms": istatistik(oz), "model_ms": istatistik(mo), "uc_uca_ms": istatistik(uu)}
    finally:
        cik.kapat()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--isinma", type=int, default=10)
    ap.add_argument("--rapor", type=Path, default=Path("kart_gecikme.json"))
    ap.add_argument("--cpu-n", type=int, default=200, help="windows for the CPU-only comparison (0 = skip)")
    ap.add_argument("--yalniz", choices=("tidl", "cpu"), help=argparse.SUPPRESS)   # child mode
    a = ap.parse_args()
    if a.yalniz:
        print("SONUC " + json.dumps(olc(a.yalniz == "tidl", a.n, a.isinma)))
        return 0

    def alt(mod: str, n: int) -> dict:
        r = subprocess.run([sys.executable, __file__, "--yalniz", mod, "--n", str(n), "--isinma", str(a.isinma)],
                           capture_output=True, text=True, timeout=1800)
        satir = next((s for s in r.stdout.splitlines() if s.startswith("SONUC ")), None)
        if not satir:
            raise SystemExit(f"{mod} run failed (rc {r.returncode}):\n{r.stderr[-2000:]}")
        return json.loads(satir[6:])

    rapor = {"zaman": time.strftime("%Y-%m-%dT%H:%M:%S"), "platform": platform.machine(), "dugum": platform.node(),
             "python": platform.python_version(), "model_kimligi": esik_yukle(KOK / "src" / "esik.json").get("model_kimligi"),
             "tidl": alt("tidl", a.n)}
    if a.cpu_n:
        rapor["cpu"] = alt("cpu", a.cpu_n)
        rapor["tidl_hizlanma_x_model"] = rapor["cpu"]["model_ms"]["ort"] / rapor["tidl"]["model_ms"]["ort"]
        rapor["tidl_hizlanma_x_uc_uca"] = rapor["cpu"]["uc_uca_ms"]["ort"] / rapor["tidl"]["uc_uca_ms"]["ort"]
    rapor["gercek_zaman_payi_p99"] = HOP_MS / rapor["tidl"]["uc_uca_ms"]["p99"]
    a.rapor.write_text(json.dumps(rapor, indent=1) + "\n", encoding="utf-8")
    t = rapor["tidl"]
    tahta = "O1 BOARD" if rapor["platform"] == "aarch64" else f"NOT THE BOARD ({rapor['platform']})"
    print(f"[gecikme] {tahta}, provider {t['saglayici']}, model {rapor['model_kimligi']}")
    for ad in ("ozellik_ms", "model_ms", "uc_uca_ms"):
        s = t[ad]
        print(f"  {ad:10s} mean {s['ort']:7.2f}  p50 {s['p50']:7.2f}  p95 {s['p95']:7.2f}  p99 {s['p99']:7.2f}  "
              f"max {s['max']:7.2f} ms  (n={s['n']})")
    if "cpu" in rapor:
        print(f"  CPU-only model mean {rapor['cpu']['model_ms']['ort']:.2f} ms -> TIDL speed-up model "
              f"{rapor['tidl_hizlanma_x_model']:.1f}x, end-to-end {rapor['tidl_hizlanma_x_uc_uca']:.1f}x")
    print(f"  real-time margin: hop {HOP_MS:.0f} ms / end-to-end p99 = {rapor['gercek_zaman_payi_p99']:.1f}x  -> {a.rapor}")
    if not t["tidl_aktif"]:
        print("!! TIDL NOT ACTIVE: these are CPU numbers (root + source /opt/t3-edgeai-env? artifacts?)")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
