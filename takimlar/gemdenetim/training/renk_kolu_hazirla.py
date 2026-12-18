"""Küresel ışıktan bağımsız CIE-Lab renk sapması kolu parametrelerini sızıntısız hesaplar.

Yalnızca eğitim (250 sağlam) görüntülerinden görüntüye göreli 3B CIE-Lab (Lab − ort(Lab))
kovaryans tersini, yalnızca doğrulama (30 sağlam) görüntülerinden ise q90 / q99,5 kantillerini
çıkarıp `model/normalizasyon.json` içine yazar. Test seti hiç kullanılmaz.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

from model import goruntu_oku, hazirla, renk_ozellik_56  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp"}


def _yukle(klasor: Path) -> list[np.ndarray]:
    yollar = sorted(p for p in klasor.rglob("*") if p.suffix.lower() in UZANTILAR)
    if not yollar:
        raise SystemExit(f"{klasor} içinde görüntü yok")
    return [hazirla(goruntu_oku(p)) for p in yollar]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--egitim", type=Path, default=TAKIM_DIZINI / "veri" / "egitim")
    p.add_argument("--dogrulama", type=Path, default=TAKIM_DIZINI / "veri" / "dogrulama")
    p.add_argument("--model-dizini", type=Path, default=TAKIM_DIZINI / "model")
    p.add_argument("--ksize-64", type=int, default=7)
    p.add_argument("--w", type=float, default=0.5, help="Sentetik doğrulamadan seçilen birleştirme ağırlığı")
    a = p.parse_args()

    egitim = _yukle(a.egitim)
    dogrulama = _yukle(a.dogrulama)
    oz = np.stack([renk_ozellik_56(g, a.ksize_64) for g in egitim]).reshape(-1, 3)
    cov = np.cov(oz.T) + np.eye(3, dtype=np.float32) * 1e-4
    inv_cov = np.linalg.inv(cov).astype(np.float32)

    val_m2 = []
    for g in dogrulama:
        r = renk_ozellik_56(g, a.ksize_64)
        val_m2.append(np.einsum("hwc,cd,hwd->hw", r, inv_cov, r))
    val_m2 = np.stack(val_m2)
    q_bas = float(np.quantile(val_m2, 0.90))
    q_son = float(np.quantile(val_m2, 0.995))

    norm_yolu = a.model_dizini / "normalizasyon.json"
    norm = json.loads(norm_yolu.read_text(encoding="utf-8"))
    norm["renk_kolu"] = {
        "yontem": "goruntuye_goreli_cie_lab_mahalanobis",
        "ksize_64": a.ksize_64,
        "inv_cov": inv_cov.tolist(),
        "q_bas": q_bas,
        "q_son": q_son,
        "w": a.w,
        "secim_notu": f"{len(egitim)} egitim + {len(dogrulama)} dogrulama saglam goruntuden sizintisiz hesaplandi",
    }
    norm_yolu.write_text(json.dumps(norm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Yazıldı: {norm_yolu} | q_bas={q_bas:.4f}, q_son={q_son:.4f}, w={a.w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
