"""Canlı demo: video dosyası, kamera ya da görüntü klasöründen kare kare segmentasyon + geçiş kararı.

Örnekler (kartta, root):
  python3 src/demo.py --girdi demo/maket.mp4 --cikti demo_cikti.mp4
  python3 src/demo.py --girdi /dev/video2            # kamera
  python3 src/demo.py --girdi test-seti/goruntuler  # klasör
Ekran varsa (--goster) pencerede, yoksa terminale karar ve FPS yazar.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cekirdek import Segmentor, bindir, karar_ver  # noqa: E402


def kareler(girdi: str):
    p = Path(girdi)
    if p.is_dir():
        for y in sorted(p.iterdir()):
            g = cv2.imread(str(y))
            if g is not None:
                yield g
        return
    kaynak = int(girdi) if girdi.isdigit() else girdi
    cap = cv2.VideoCapture(kaynak)
    if not cap.isOpened():
        raise SystemExit(f"Girdi açılamadı: {girdi}")
    while True:
        ok, g = cap.read()
        if not ok:
            break
        yield g


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--girdi", required=True)
    ap.add_argument("--cikti", help="bindirmeli video dosyası (mp4)")
    ap.add_argument("--goster", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    seg = Segmentor(cpu_zorla=a.cpu)
    print(f"Çalışma birimi: {seg.saglayici}")
    yazici, fps_ort = None, None
    for n, bgr in enumerate(kareler(a.girdi)):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        harita = seg.tahmin(rgb)
        ms = (time.perf_counter() - t0) * 1000
        karar, maliyet = karar_ver(harita)
        fps_ort = 1000 / ms if fps_ort is None else 0.9 * fps_ort + 0.1 * (1000 / ms)
        cizim = cv2.cvtColor(bindir(rgb, harita, karar, maliyet, f"{seg.saglayici} {fps_ort:.1f} FPS"), cv2.COLOR_RGB2BGR)
        print(f"kare {n:05d}  karar={karar:4s}  maliyet={[round(m, 2) for m in maliyet]}  {ms:.1f} ms", flush=True)
        if a.cikti:
            if yazici is None:
                h, w = cizim.shape[:2]
                yazici = cv2.VideoWriter(a.cikti, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
            yazici.write(cizim)
        if a.goster:
            cv2.imshow("tasia", cizim)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if yazici:
        yazici.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
