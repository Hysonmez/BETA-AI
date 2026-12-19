"""Zaman sırasını koruyarak iki çıkışlı ridge regresyonu eğit."""
import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from iklim7.iklim import PENCERE, csv_oku, ozellikler, tahmin


def coz(a, b):
    # Küçük ve düzenlileştirilmiş normal denklemler, kısmi pivotlama.
    m = [satir + [v] for satir, v in zip(a, b)]
    for i in range(len(m)):
        k = max(range(i, len(m)), key=lambda j: abs(m[j][i]))
        m[i], m[k] = m[k], m[i]
        m[i] = [v / m[i][i] for v in m[i]]
        for j in range(len(m)):
            if j != i:
                m[j] = [v - m[j][i]*w for v, w in zip(m[j], m[i])]
    return [satir[-1] for satir in m]


def egit(seri):
    if len(seri) < 150:
        raise ValueError("En az 150 eğitim ve kalibrasyon ölçümü gerekli.")
    kes = len(seri) * 3 // 4
    ham = [ozellikler(seri[i-PENCERE:i]) for i in range(PENCERE, kes)]
    ort = [st.fmean(c) for c in zip(*ham)]
    std = [max(1e-6, st.pstdev(c)) for c in zip(*ham)]
    x = [[1.0] + [(v-o)/s for v, o, s in zip(row, ort, std)] for row in ham]
    sutun = list(zip(*x))

    def carp(a, b):
        return math.fsum(v*w for v, w in zip(a, b))

    ceza = 5.0
    a = [[carp(u, v) + (ceza if i == j and i else 0)
          for j, v in enumerate(sutun)] for i, u in enumerate(sutun)]
    agirlik = []
    for kanal in range(2):
        delta = [seri[i][kanal] - seri[i-1][kanal] for i in range(PENCERE, kes)]
        agirlik.append(coz(a, [carp(u, delta) for u in sutun]))
    model = dict(ortalama=ort, olcek=std, agirlik=agirlik, pencere=PENCERE,
                 egitim=kes, kalibrasyon=len(seri)-kes, ceza=ceza)
    hata = [[], []]
    for i in range(kes, len(seri)):
        y = tahmin(model, seri[i-PENCERE:i])
        for j in range(2):
            hata[j].append(abs(seri[i][j] - y[j]))
    # Kanal başına mutlak kalibrasyon hatasının 97,5. yüzdeliği.
    model["esik"] = [max(alt, sorted(v)[math.ceil(0.975*len(v))-1])
                     for v, alt in zip(hata, (0.01, 0.02))]
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("veri", type=Path)
    p.add_argument("hedef", type=Path)
    args = p.parse_args()
    model = egit(csv_oku(args.veri))
    args.hedef.parent.mkdir(exist_ok=True, parents=True)
    with args.hedef.open("x", encoding="utf-8") as f:
        json.dump(model, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Öğrenme ve kalibrasyon", model["egitim"], model["kalibrasyon"])
    print("Sapma eşikleri", model["esik"])
