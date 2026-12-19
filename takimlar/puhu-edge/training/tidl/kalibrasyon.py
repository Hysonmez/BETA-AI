#!/usr/bin/env python3
"""Birleşik model veya iki ayrı ağ için kalibrasyon girdisi üret."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ortak import goruntuler, letterbox, oku


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--goruntuler", type=Path, required=True)
    kip = p.add_mutually_exclusive_group(required=True)
    kip.add_argument("--gecegor", action="store_true", help="Birleşik model için uint8 image üret")
    kip.add_argument("--kazanc", type=Path, help="gain_net.onnx")
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--adet", type=int, default=64)
    a = p.parse_args()
    if a.adet < 1:
        p.error("Örnek sayısı pozitif olmalı.")
    if a.kazanc:
        ag = ort.InferenceSession(str(a.kazanc), providers=["CPUExecutionProvider"])
    for ad in (("gecegor",) if a.gecegor else ("gain_net", "detector")):
        (a.cikti / ad).mkdir(parents=True)
    for i, yol in enumerate(goruntuler(a.goruntuler)[:a.adet]):
        rgb, boyut = letterbox(oku(yol))
        image = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        if a.gecegor:
            np.save(a.cikti / f"gecegor/{i:03}.npy", image)
            continue
        ham = image.astype(np.float32) / 255
        kucuk = np.stack([cv2.resize(c, (160, 160), interpolation=cv2.INTER_AREA)
                          for c in ham[0]])[None]
        g, = ag.run(["gain"], {"lowres": kucuk})
        np.save(a.cikti / f"gain_net/{i:03}.npy", kucuk)
        x, y = boyut
        iyi = np.clip(ham * g, 0, 1)
        iyi[:, :, y:, :] = iyi[:, :, :, x:] = 114/255
        np.save(a.cikti / f"detector/{i:03}.npy", iyi)
    print(f"{i+1} kare yazıldı")


if __name__ == "__main__":
    main()
