"""Karar eşiğini TÜM sağlam eğitim + doğrulama görüntülerinden yeniden belirler (test setine bakılmaz).

Neden: egitim.py eşiği yalnızca doğrulama görüntülerinden (ör. 30 adet) seçer. Doğal desen çeşitliliği
yüksek yüzeylerde (MVTec carpet) bu kadar az görüntü "normal"in üst sınırını kapsamaz ve sağlam
görüntüler yanlış alarm verir. Bu betik, eğitimde kullanılan tüm sağlam görüntülerin skorlarını
hesaplar ve eşiği bunlardan seçer:

    --kural max        en yüksek sağlam skor × --pay  (varsayılan; hiçbir sağlam eğitim görüntüsü alarm vermez)
    --kural yuzdelik   sağlam skorların --yuzdelik'inci yüzdeliği × --pay

Kantiller (q_bas, q_son) ve model DEĞİŞMEZ; yalnızca model/normalizasyon.json'daki "esik" güncellenir.
Skorlar, ONNX grafiğiyle sayısal olarak eşdeğer olan PyTorch modelinden GPU'da hesaplanır
(onnx_disa_aktar.py bu eşdeğerliği doğrular).

Colab:
    python training/esik_belirle.py --egitim-cikti $CIKTI --model-dizini model
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from egitim import UZANTILAR, haritalar, tensore  # noqa: E402
from model import goruntu_oku, harita_skoru, hazirla  # noqa: E402
from pdn import PDNKucuk, hazir_ogretmen, mimari_algila  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--egitim-cikti", type=Path, required=True, help="egitim.py çıktı klasörü (ogrenci.pth, istatistikler)")
    p.add_argument("--klasorler", type=Path, nargs="+",
                   default=[TAKIM_DIZINI / "veri" / "egitim", TAKIM_DIZINI / "veri" / "dogrulama"])
    p.add_argument("--model-dizini", type=Path, default=TAKIM_DIZINI / "model")
    p.add_argument("--kural", choices=("max", "yuzdelik"), default="max")
    p.add_argument("--yuzdelik", type=float, default=99.5)
    p.add_argument("--pay", type=float, default=1.0, help="eşik çarpanı (1.0 = pay yok)")
    p.add_argument("--skor-havuz", type=int, help="yerel k×k komşuluk ortalaması (varsayılan: normalizasyon.json)")
    p.add_argument("--ogretmen-onbellek", type=Path, default=TAKIM_DIZINI / "training" / "onbellek")
    p.add_argument("--skor-csv", type=Path, default=TAKIM_DIZINI / "docs" / "esik_skorlari.csv")
    a = p.parse_args()

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm_yolu = a.model_dizini / "normalizasyon.json"
    norm = json.loads(norm_yolu.read_text(encoding="utf-8"))
    q_bas, q_son = norm["q_bas"], norm["q_son"]
    skor_havuz = a.skor_havuz if a.skor_havuz is not None else int(norm.get("skor_havuz", 1))

    ogretmen = hazir_ogretmen(a.ogretmen_onbellek).to(cihaz).eval()
    durum = torch.load(a.egitim_cikti / "ogrenci.pth", map_location=cihaz)
    ogrenci = PDNKucuk(genislik=mimari_algila(durum)).to(cihaz)
    ogrenci.load_state_dict(durum)
    ogrenci.eval()
    ist = torch.load(a.egitim_cikti / "ogretmen_istatistikleri.pt", map_location=cihaz)
    ort, std = ist["ort"].to(cihaz), ist["std"].to(cihaz)

    satirlar = []
    for klasor in a.klasorler:
        yollar = sorted(y for y in klasor.rglob("*") if y.suffix.lower() in UZANTILAR)
        if not yollar:
            raise SystemExit(f"{klasor} içinde görüntü yok")
        x = tensore(np.stack([hazirla(goruntu_oku(y)) for y in yollar]), cihaz)
        h = haritalar(ogretmen, ogrenci, x, ort, std).cpu().numpy()
        norm_h = 0.1 * (h - q_bas) / (q_son - q_bas)
        skorlar = np.array([harita_skoru(m, skor_havuz) for m in norm_h], dtype=np.float64)
        satirlar += [{"klasor": klasor.name, "dosya": y.name, "skor": float(s)} for y, s in zip(yollar, skorlar)]
        print(f"{klasor.name}: {len(yollar)} görüntü | skor min {skorlar.min():.3f} medyan {np.median(skorlar):.3f} "
              f"max {skorlar.max():.3f}")

    tum = np.array([s["skor"] for s in satirlar])
    taban = float(tum.max()) if a.kural == "max" else float(np.percentile(tum, a.yuzdelik))
    yeni_esik = taban * a.pay
    eski_esik = norm.get("esik_ilk", norm["esik"])

    norm.update({
        "esik": yeni_esik,
        "esik_ilk": eski_esik,
        "skor_havuz": skor_havuz,
        "esik_kurali": (f"{len(tum)} sağlam eğitim+doğrulama görüntüsünün "
                        + ("en yüksek skoru" if a.kural == "max" else f"%{a.yuzdelik:g} yüzdeliği")
                        + (f" × {a.pay:g}" if a.pay != 1.0 else "")),
    })
    norm_yolu.write_text(json.dumps(norm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    a.skor_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(a.skor_csv, "w", newline="", encoding="utf-8") as dosya:
        yazici = csv.DictWriter(dosya, fieldnames=["klasor", "dosya", "skor"])
        yazici.writeheader()
        yazici.writerows(satirlar)

    print(f"Sağlam skor yüzdelikleri: %95 {np.percentile(tum, 95):.3f} | %99 {np.percentile(tum, 99):.3f} | "
          f"max {tum.max():.3f}")
    print(f"Eşik: {eski_esik:.4f} → {yeni_esik:.4f}  ({norm['esik_kurali']})")
    print(f"Yazıldı: {norm_yolu}, {a.skor_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
