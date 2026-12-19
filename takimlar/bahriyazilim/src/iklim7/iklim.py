"""Bahrirota | HDC2010 yakın çevre tahmini. Sadece Python standart kütüphanesi."""
import csv
from pathlib import Path
import statistics as st

KOK = Path(__file__).resolve().parents[2]
PENCERE = 10
KANALLAR = ("sicaklik", "nem")


def kontrol(t, h):
    if not (-40 <= t <= 125 and 0 <= h <= 100):
        raise ValueError(f"Ölçüm aralık dışı veya geçersiz ({t}, {h})")
    return t, h


def sensor():
    aygitlar = [p.parent for p in Path("/sys/bus/iio/devices").glob("iio:device*/name")
                if p.read_text().strip() == "hdc2010"]
    if len(aygitlar) != 1:
        raise RuntimeError(f"Tek bir HDC2010 bekleniyor. Bulunan {len(aygitlar)}")

    def oku(ad):
        return float((aygitlar[0] / ("in_" + ad)).read_text())

    ts, of, hs = oku("temp_scale"), oku("temp_offset"), oku("humidityrelative_scale")
    if not (ts > 0 and hs > 0):
        raise ValueError("Sensör ölçeği geçersiz.")

    def ornek():
        return kontrol((oku("temp_raw") + of) * ts / 1000,
                       oku("humidityrelative_raw") * hs / 1000)
    return ornek


def csv_oku(yol):
    with yol.open(encoding="utf-8-sig", newline="") as dosya:
        veri = csv.DictReader(dosya)
        satirlar = []
        for i, r in enumerate(veri):
            if int(r["s"]) != i:
                raise ValueError("Kayıtta eksik veya sırasız örnek var.")
            satirlar.append(kontrol(float(r["temp_c"]), float(r["rh_pct"])))
    if len(satirlar) <= PENCERE:
        raise ValueError("Kayıt çok kısa.")
    return satirlar


def ozellikler(gecmis):
    # Mutlak ortam değerleri yerine her kanalı son ölçüme göre merkezle.
    if len(gecmis) != PENCERE:
        raise ValueError("Pencere uzunluğu geçersiz.")
    x = []
    for seri in zip(*gecmis):
        son = seri[-1]
        x.extend((seri[-2] - son, st.fmean(seri[-4:]) - son,
                  st.fmean(seri) - son, st.median(seri) - son))
    return x


def tahmin(model, gecmis):
    x = ozellikler(gecmis)
    sonuc = []
    for son, agirlik in zip(gecmis[-1], model["agirlik"]):
        delta = sum(w * (v - m) / s for w, v, m, s in
                    zip(agirlik[1:], x, model["ortalama"], model["olcek"]))
        sonuc.append(son + agirlik[0] + delta)
    return tuple(sonuc)


def sapma(model, gercek, beklenen):
    oran = [abs(y - p) / e for y, p, e in zip(gercek, beklenen, model["esik"])]
    return max(oran), KANALLAR[oran.index(max(oran))]
