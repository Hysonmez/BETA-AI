"""YALNIZCA BORU HATTI TESTİ: sentetik "kumaş benzeri" doku görüntüleri üretir.

Gerçek kumaş çekimleri gelmeden önce eğitim → ONNX → TIDL derleme → değerlendirme zincirini uçtan
uca denemek içindir. Bu veriler TESLİMDE KULLANILMAZ ve takım klasörüne yazılmaz (--cikti-kok
takım klasörünün dışında olmalıdır).

    python training/duman_verisi.py --cikti-kok /tmp/duman
    → /tmp/duman/egitim, /tmp/duman/dogrulama, /tmp/duman/test-seti/{siniflar.txt, goruntuler/...}
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import Image  # noqa: E402
from sentetik import sentetik_kusur  # noqa: E402


def doku(rng: np.random.Generator, boyut: int = 256) -> np.ndarray:
    """Dokuma benzeri desen: iki yönlü sinüs ızgarası + iplik gürültüsü + hafif ışık eğimi."""
    yy, xx = np.mgrid[0:boyut, 0:boyut].astype(np.float32)
    periyot = rng.uniform(5.5, 6.5)
    faz = rng.uniform(0, 2 * np.pi, 2)
    desen = 0.5 * np.sin(2 * np.pi * xx / periyot + faz[0]) * np.sin(2 * np.pi * yy / periyot + faz[1])
    desen += 0.15 * rng.standard_normal((boyut, boyut))
    egim = 0.1 * (xx / boyut - 0.5) * rng.uniform(-1, 1)
    temel = np.array([150, 120, 95], np.float32)  # sabit kumaş rengi
    rgb = temel[None, None, :] * (1 + 0.25 * (desen + egim))[..., None]
    return np.clip(rgb, 0, 255).astype(np.uint8)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cikti-kok", type=Path, required=True)
    p.add_argument("--egitim", type=int, default=60)
    p.add_argument("--dogrulama", type=int, default=20)
    p.add_argument("--test-saglam", type=int, default=30)
    p.add_argument("--test-kusurlu", type=int, default=30)
    p.add_argument("--tohum", type=int, default=7)
    a = p.parse_args()
    if a.cikti_kok.resolve().is_relative_to(TAKIM_DIZINI):
        raise SystemExit("Duman verisi takım klasörünün içine yazılamaz")

    rng = np.random.default_rng(a.tohum)
    plan = [("egitim", a.egitim, False), ("dogrulama", a.dogrulama, False),
            ("test-seti/goruntuler/saglam", a.test_saglam, False),
            ("test-seti/goruntuler/kusurlu", a.test_kusurlu, True)]
    for klasor, sayi, kusurlu in plan:
        hedef = a.cikti_kok / klasor
        hedef.mkdir(parents=True, exist_ok=True)
        for i in range(sayi):
            rgb = doku(rng)
            if kusurlu:
                rgb = sentetik_kusur(rgb, rng)
            Image.fromarray(rgb).save(hedef / f"duman_{i:04d}.jpg", quality=95)
    (a.cikti_kok / "test-seti" / "siniflar.txt").write_text("saglam\nkusurlu\n", encoding="utf-8")
    print(f"Duman verisi yazıldı: {a.cikti_kok}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
