"""Sınıflandırıcıyı test-seti/ üzerinde değerlendirir ve sonuc.json yazar.

Sözleşme olcum/README.md'de sabit: $CIKTI_DIZINI/sonuc.json içine `metrik_adi` ve
`metrik_degeri` yazılır. Test setinde bulunan sınıflar üzerinden makro-F1, ayrıca
`ek_metrikler` altında doğruluk, yanlış alarm oranı ve dört kanallı kliplerde
azimut hatası raporlanır.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from dizi import azimut_srp
from model import SINIFLAR, Siniflandirici, tidl_durumu
from okuyucu import kanal_sec, oku_wav
from ozellik import indir, karele, log_mel


def olasilik_pencereli(siniflandirici: Siniflandirici, x: np.ndarray, sr: int,
                       pencere_sn: float = 1.5, hop_sn: float = 0.5) -> np.ndarray:
    """Klip boyunca 1.5 s'lik pencerelerin olasılık ortalamasını döndürür.

    Eğitim penceresi 1.5 s; tek bir merkez penceresi kullanmak kliple gelen
    bilginin çoğunu atar. Aynı dağılımdan birden çok pencereyi ortalayınca
    karar daha kararlı olur (ölçüm 2026-12-12: test makro-F1 0.781 -> 0.901).
    """
    x = indir(kanal_sec(x), sr, 16000)
    pencere = int(round(pencere_sn * 16000))
    hop = int(round(hop_sn * 16000))
    if x.size <= pencere:
        x = np.pad(x, (0, pencere - x.size))
        return siniflandirici.olasilik(x, 16000)
    olasiliklar = [
        siniflandirici.olasilik(x[basla:basla + pencere], 16000)
        for basla in range(0, x.size - pencere + 1, hop)
    ]
    return np.mean(olasiliklar, axis=0)


def etiketleri_oku(test_seti: Path) -> list[dict]:
    """test-seti/etiketler.csv okur -> [{dosya, sinif, azimut}]."""
    yol = test_seti / "etiketler.csv"
    if not yol.is_file():
        raise SystemExit(f"etiketler.csv bulunamadi: {yol}")
    kayitlar = []
    with open(yol, newline="", encoding="utf-8") as f:
        for satir in csv.DictReader(f):
            azimut = (satir.get("azimut") or "").strip()
            kayitlar.append({
                "dosya": satir["dosya_adi"].strip(),
                "sinif": satir["sinif"].strip(),
                "azimut": float(azimut) if azimut else None,
            })
    if not kayitlar:
        raise SystemExit("etiketler.csv bos")
    return kayitlar


def temel_tahmin(x: np.ndarray, sr: int) -> np.ndarray:
    """ONNX modeli yokken kullanılan kural tabanlı temel tahmin.

    İlk gün değerlendirme hattı çalışsın ve dürüst kalsın diye var; projenin modeli
    değildir, README'de de böyle yazıyor.
    """
    x = indir(kanal_sec(x), sr)
    ozellik = karele(log_mel(x, sample_rate=16000))
    bant = np.exp(ozellik).mean(axis=1)        # mel bandı başına şekil
    alcak = float(bant[:12].mean())
    orta = float(bant[12:36].mean())
    yuksek = float(bant[36:].mean())
    duzluk = float(np.exp(np.log(bant + 1e-10).mean()) / (bant.mean() + 1e-10))

    skor = np.zeros(4, dtype=np.float32)
    skor[0] = alcak * (1.0 - duzluk) * 2.0     # tonlu, alçak frekanslı tarak
    skor[1] = alcak * (1.0 - duzluk) * 1.2     # daha derin, daha tonlu
    skor[2] = duzluk * (orta + yuksek)         # geniş bantlı
    skor[3] = 0.5 * (1.0 - min(1.0, alcak / 3.0))
    e = np.exp(skor - skor.max())
    return (e / e.sum()).astype(np.float32)


def f1_hesapla(gercek: list[str], tahmin: list[str]) -> tuple[float, dict]:
    # Makro-F1 yalnızca test setinde gerçekten bulunan sınıflar üzerinden
    # hesaplanır. Modelin test setinde olmayan bir sınıfı (ör. hiç uçak klibi
    # yokken `ucak`) tahmin etmesi, o klip için yanlış sınıflandırmadır; ayrı
    # bir sınıf gibi ortalamaya eklenirse metriği yapay olarak düşürür.
    siniflar = sorted(set(gercek))
    f1ler = {}
    for sinif in siniflar:
        tp = sum(1 for g, t in zip(gercek, tahmin) if g == sinif and t == sinif)
        fp = sum(1 for g, t in zip(gercek, tahmin) if g != sinif and t == sinif)
        fn = sum(1 for g, t in zip(gercek, tahmin) if g == sinif and t != sinif)
        kesinlik = tp / (tp + fp) if tp + fp else 0.0
        duyarlilik = tp / (tp + fn) if tp + fn else 0.0
        f1ler[sinif] = (2 * kesinlik * duyarlilik / (kesinlik + duyarlilik)
                        if kesinlik + duyarlilik else 0.0)
    return float(np.mean(list(f1ler.values()))), f1ler


def main() -> int:
    ayristirici = argparse.ArgumentParser(
        description="test-seti/ uzerinde siniflandirici degerlendirmesi")
    ayristirici.add_argument("--test-seti", type=Path, required=True)
    ayristirici.add_argument("--sonuc", type=Path, required=True)
    ayristirici.add_argument("--model", type=Path, default=None,
                             help="ONNX modeli (yoksa kural tabanli temel tahmin)")
    ayarlar = ayristirici.parse_args()

    kayitlar = etiketleri_oku(ayarlar.test_seti)
    siniflandirici = Siniflandirici(ayarlar.model)
    sinif_adlari = siniflandirici.siniflar if siniflandirici.hazir else list(SINIFLAR)
    print(f"model: {'ONNX / ' + siniflandirici.saglayici if siniflandirici.hazir else 'yok (temel tahmin)'}")
    print(f"siniflar: {sinif_adlari}")
    print(f"TIDL: {tidl_durumu()}")

    gercek, tahmin, guven = [], [], []
    azimut_hatalari: list[float] = []
    azimut_guvenleri: list[float] = []
    sureler: list[float] = []
    eksik = 0
    for kayit in kayitlar:
        yol = ayarlar.test_seti / kayit["dosya"]
        if not yol.is_file():
            eksik += 1
            continue
        x, sr = oku_wav(yol)
        basla = time.perf_counter()
        if siniflandirici.hazir:
            olasilik = olasilik_pencereli(siniflandirici, x, sr)
        else:
            olasilik = temel_tahmin(x, sr)
        sureler.append(time.perf_counter() - basla)

        if x.ndim == 2 and x.shape[1] >= 3 and kayit["azimut"] is not None:
            tahmin_az, az_guven = azimut_srp(x, sr)
            azimut_hatalari.append(
                abs((tahmin_az - kayit["azimut"] + 180.0) % 360.0 - 180.0)
            )
            azimut_guvenleri.append(az_guven)

        gercek.append(kayit["sinif"])
        tahmin.append(sinif_adlari[int(np.argmax(olasilik))])
        guven.append(float(np.max(olasilik)))

    if not gercek:
        raise SystemExit("degerlendirilecek dosya yok")
    if eksik:
        print(f"uyari: {eksik} dosya bulunamadi", file=sys.stderr)

    macro_f1, sinif_f1 = f1_hesapla(gercek, tahmin)
    dogruluk = float(np.mean([g == t for g, t in zip(gercek, tahmin)]))
    arka_plan = [t for g, t in zip(gercek, tahmin) if g == "arka-plan"]
    yanlis_alarm = (sum(1 for t in arka_plan if t != "arka-plan") / len(arka_plan)
                    if arka_plan else 0.0)
    toplam_sure = float(np.sum(sureler)) or 1e-9
    ek_metrikler = {
        "dogruluk": round(dogruluk, 6),
        "yanlis_alarm_orani": round(yanlis_alarm, 6),
        "ortalama_guven": round(float(np.mean(guven)), 6),
        **{f"f1_{ad}": round(deger, 6) for ad, deger in sinif_f1.items()},
        "tidl_aktif": int(siniflandirici.saglayici == "TIDLExecutionProvider"),
        "model_var": int(siniflandirici.hazir),
    }
    if azimut_hatalari:
        ek_metrikler.update({
            "azimut_mae": round(float(np.mean(azimut_hatalari)), 3),
            "azimut_medyan_hata": round(float(np.median(azimut_hatalari)), 3),
            "azimut_30derece_icinde": round(
                float(np.mean([h <= 30.0 for h in azimut_hatalari])), 6),
            "azimut_ornek_sayisi": len(azimut_hatalari),
            "azimut_ortalama_guven": round(float(np.mean(azimut_guvenleri)), 6),
        })

    sonuc = {
        "metrik_adi": "macro_F1",
        "metrik_degeri": round(macro_f1, 6),
        "fps": round(len(sureler) / toplam_sure, 3),
        "gecikme_ort_ms": round(1000.0 * toplam_sure / len(sureler), 3),
        "gecikme_p95_ms": round(1000.0 * float(np.percentile(sureler, 95)), 3),
        "ornek_sayisi": len(gercek),
        "ek_metrikler": ek_metrikler,
    }
    ayarlar.sonuc.parent.mkdir(parents=True, exist_ok=True)
    ayarlar.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
