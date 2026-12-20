"""Sentetik kuş ve İHA izleriyle takip + hareket ayrımı sınaması."""
import math
import sys
from pathlib import Path

import numpy as np

T = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(T / "src" / "skyguard"))
from takip import Takipci  # noqa
from tespit import Tespit  # noqa

FPS = 25
rng = np.random.default_rng(0)


def kus(t, x0=100, y0=300, govde=30, flap=7.0, kayit=None):
    cx = x0 + 3 * govde * t
    cy = y0 - 40 * math.sin(0.8 * t)
    ar = math.exp(0.30 * math.sin(2 * math.pi * flap * t))  # kanat açılıp kapanınca en/boy değişir
    w, h = govde * math.sqrt(ar), govde / math.sqrt(ar)
    return cx, cy, w, h


def iha(t, x0=900, y0=400, govde=26):
    if t < 1.2:
        cx, cy = x0, y0                         # havada asılı
    elif t < 2.0:
        cx, cy = x0, y0 - 2.5 * govde * (t - 1.2)   # dikey yükselme
    else:  # sağa-sola kayıp geri dönme
        cx, cy = x0 + 2.5 * govde * (0.4 - abs(((t - 2.0) % 0.8) - 0.4)), y0 - 2.5 * govde * 0.8
    return cx, cy, govde * 1.6, govde * 0.7


def tes(cx, cy, w, h, p_drone, gurultu):
    n = rng.normal(0, gurultu, 4)
    cx, cy, w, h = cx + n[0], cy + n[1], w * (1 + n[2] / 30), h * (1 + n[3] / 30)
    return Tespit(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, max(p_drone, 1 - p_drone),
                  0 if p_drone >= .5 else 1, (p_drone, 1 - p_drone))


def calistir(fps, gurultu, kacirma, sure=3.2):
    tk = Takipci()
    for n in range(int(sure * fps)):
        t = n / fps
        d = []
        if rng.random() > kacirma:
            d.append(tes(*kus(t), p_drone=0.55, gurultu=gurultu))      # dedektör kararsız, hafif yanlış
        if rng.random() > kacirma:
            d.append(tes(*iha(t), p_drone=0.45, gurultu=gurultu))      # dedektör kararsız, hafif yanlış
        tk.guncelle(d, t)
    izler = tk.izler
    return tk, izler


for fps, gur, kac in [(25, 0.5, 0.0), (25, 1.0, 0.1), (15, 1.0, 0.1), (30, 1.5, 0.2)]:
    tk, izler = calistir(fps, gur, kac)
    assert tk.sonraki - 1 == 2, f"izler bölündü: {tk.sonraki - 1} kimlik"
    kus_iz = min(izler, key=lambda z: z.kutu[0]); iha_iz = max(izler, key=lambda z: z.kutu[0])
    print(f"fps={fps} gürültü={gur} kaçırma={kac}")
    for ad, z in (("kuş", kus_iz), ("İHA", iha_iz)):
        o = z.ozellik
        print(f"   {ad}: p_dedektör {z.p_dedektor:.2f} -> son {z.p_son:.2f} | {', '.join(z.nedenler)} | "
              f"asılı {o['asili_oran']:.2f} kanat_std {o['kanat_std']:.3f} f {o['kanat_frekans_hz']} "
              f"periyot {o['kanat_periyot']:.2f} dönüş/sn {o['donus_sn']:.2f} dikey {o['dikey_oran']:.2f}")
    assert kus_iz.sinif == 1, "kuş İHA sanıldı"
    assert iha_iz.sinif == 0, "İHA kuş sanıldı"

# Dedektör eminse hareket kanıtı onu tersine çevirmemeli (sınır ±3 logit)
tk = Takipci()
for n in range(80):
    t = n / 25
    tk.guncelle([tes(*kus(t), p_drone=0.999, gurultu=0.5)], t)
z = tk.izler[0]
print("emin dedektör + kuş hareketi:", round(z.p_son, 3))
assert z.p_son > 0.5
print("Takip sınamaları geçti.")
