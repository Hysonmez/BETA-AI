"""Tek bir görüntüde V19 YOLO tespiti. Kurulumdan sonra internet gerekmez."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main() -> None:
    ayristirici = argparse.ArgumentParser()
    ayristirici.add_argument("--goruntu", required=True, type=Path)
    ayristirici.add_argument("--model", type=Path, default=KOK / "model" / "v19_best.onnx")
    ayristirici.add_argument("--esik", type=float, default=0.5)
    argumanlar = ayristirici.parse_args()
    import cv2 as cv
    from vision.runtime import oturum_al, tespit

    goruntu = cv.imread(str(argumanlar.goruntu))
    if goruntu is None:
        raise SystemExit(f"görüntü okunamadı: {argumanlar.goruntu}")
    tahminler = tespit(oturum_al(str(argumanlar.model), "cpu"), goruntu, argumanlar.esik)
    print(json.dumps(tahminler, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
