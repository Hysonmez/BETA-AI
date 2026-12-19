"""rtl_power CSV -> 3 öznitelik. Yalnızca numpy (kartta onnxruntime + numpy yeterli).

Öznitelikler (dB):
  0 genel_seviye   : 300-450 MHz ortalaması
  1 cizgi_hp       : 424,5-425,1 MHz'de en büyük kutu, ±35 kutu yerel medyandan fark (yüksek-geçiren)
  2 cizgi_medyan   : aynı kutu eksi 300-450 MHz medyanı
Sabit 424,78 MHz çizgisi, 14 ve 18 Aralık 2026 keşif oturumlarındaki kamera (arka) kayıtlarından seçilmiştir.
"""
import csv
import numpy as np

BANT = (300.0, 450.0)
CIZGI = (424.5, 425.1)
OZNITELIKLER = ["genel_seviye", "cizgi_hp", "cizgi_medyan"]


def kayit_oku(yol):
    """Bir rtl_power CSV'sini tarama ortalamasına çevirir: (frekans MHz, ortalama dB, tarama sayısı)."""
    taramalar = {}
    with open(yol, newline="") as f:
        for r in csv.reader(f):
            if len(r) < 8:
                continue
            taramalar.setdefault(r[0].strip() + r[1].strip(), []).append(
                (float(r[2]), float(r[4]), np.array(r[6:], float)))
    P = []
    for parcalar in taramalar.values():
        parcalar.sort(key=lambda x: x[0])
        fr = np.concatenate([lo + st * np.arange(len(v)) for lo, st, v in parcalar])
        P.append((fr, np.concatenate([v for _, _, v in parcalar])))
    n = min(len(p) for _, p in P)
    return P[0][0][:n] / 1e6, np.mean([p[:n] for _, p in P], axis=0), len(P)


def _medyan_filtre(x, boyut=71):
    y = np.pad(x, boyut // 2, mode="edge")
    return np.array([np.median(y[i:i + boyut]) for i in range(len(x))])


def ozellik(fr, db):
    w = (fr >= BANT[0]) & (fr <= BANT[1])
    m = (fr >= CIZGI[0]) & (fr <= CIZGI[1])
    if not m.any() or not w.any():
        raise ValueError("kayıt 300-450 MHz ve 424,5-425,1 MHz'i kapsamıyor")
    hp = db - _medyan_filtre(db)
    return np.array([db[w].mean(), hp[m].max(), db[m].max() - np.median(db[w])], dtype=np.float32)


def csv_ozellik(yol):
    fr, db, _ = kayit_oku(yol)
    return ozellik(fr, db)
