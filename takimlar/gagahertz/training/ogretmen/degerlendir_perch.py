"""Perch (öğretmen) ile etiketli seslerde pencere başına ilk tahmin doğruluğu: PC referansı.

Eski src/degerlendir.py. Karttaki değerlendirme src/degerlendir.py (öğrenci) ile yapılır.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from perch import Perch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--test-seti", type=Path, required=True)
    parser.add_argument("--cikti", type=Path, required=True)
    secenekler = parser.parse_args()

    with (secenekler.test_seti / "etiketler.csv").open(newline="", encoding="utf-8") as dosya:
        etiketler = list(csv.DictReader(dosya))
    model = Perch(secenekler.model)
    siniflar = set(model.siniflar)
    dogru = toplam = 0
    gecikmeler = []
    tahminler = []
    for kayit in etiketler:
        dosya, beklenen = kayit["dosya"], kayit["sinif"]
        if not dosya or dosya in (".", "..") or Path(dosya).name != dosya or beklenen not in siniflar:
            raise ValueError(f"Geçersiz test kaydı: {kayit}")
        for pencere in model.ses_dosyasini_isle(secenekler.test_seti / "girdi" / dosya):
            birinci = pencere.tahminler[0][0] if pencere.tahminler else None
            toplam += 1
            dogru += birinci == beklenen
            if pencere.tahminler:
                gecikmeler.append(pencere.gecikme_ms)
            tahminler.append({
                "dosya": dosya,
                "baslangic_sn": pencere.baslangic_sn,
                "bitis_sn": pencere.bitis_sn,
                "beklenen": beklenen,
                "tahminler": pencere.tahminler,
            })
    if not toplam:
        raise ValueError("Değerlendirilecek etiketli ses penceresi yok")
    sonuc = {"metrik_adi": "Top-1 doğruluk", "metrik_degeri": dogru / toplam, "ornek_sayisi": toplam}
    if gecikmeler:
        sonuc.update({
            "gecikme_ort_ms": round(float(np.mean(gecikmeler)), 2),
            "gecikme_p95_ms": round(float(np.percentile(gecikmeler, 95)), 2),
        })
    secenekler.cikti.mkdir(parents=True, exist_ok=True)
    for dosya, veri in (("sonuc.json", sonuc), ("tahminler.json", tahminler)):
        (secenekler.cikti / dosya).write_text(json.dumps(veri, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
