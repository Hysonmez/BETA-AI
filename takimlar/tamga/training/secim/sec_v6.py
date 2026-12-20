"""v6 değiştirme kuralı (Ahmet + Aracı B, test açılmadan): v6 turu, KENDİ eşiğinde (onaylı eşik kuralı) şu dördünü birlikte sağlarsa v5n_epoch3_ema'nın yerine geçer:
 1) 8 bit ortak2 mAP50 ≥ 0,45   2) Halmstad doğ. mAP50 ≥ v5 − 0,05   3) yakın plan alarm ≤ v5'in yarısı (49/2 = 24,5)   4) ortak2 yakalama ≥ v5'in (0,30'da) − 0,05
Birden çok tur sağlarsa Halmstad'ı yüksek olan. Yuvarlanmamış değerler."""
import sys, pickle, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "paket/src")); import degerlendir as d
V = Path.home() / "ek_projeler/t3_gemstone"
ADAY = {"v5n_epoch3_ema": V/"colab/v5/sonuc_tidl/s_v5e3ema"} | {f"v6n_epoch{t}_{w}": V/f"colab/v6/sonuc_tidl/s_v6epoch{t}{w}" for t in (1, 2) for w in ("ema", "ham")}
ESIK = [round(0.20 + 0.05 * i, 2) for i in range(7)]
def oku(D, s):
    r = [x for p in sorted(glob.glob(str(D / f"{s}_t[0-9]*.pkl"))) for x in pickle.load(open(p, "rb"))]; return [x[1] for x in r], [x[2] for x in r]
def alarm(v, e): return sum(1 for t, g in zip(*v) if len(g) == 0 and len(t) and (t[:, 4] >= e).any())
R = {}
for ad, D in ADAY.items():
    v = {s: oku(D, s) for s in ("ortak2", "halmstad_dog", "aot_dog", "yakin_dog")}
    if not all(len(v[s][0]) for s in v): print("EKSİK/YOK", ad); continue
    m = lambda s, e: d.metrikler(*v[s], e)
    e_sec, isaret = None, ""
    for e in ESIK:
        if m("aot_dog", e)["dronsuz_karede_yanlis_alarm_orani"] <= 0.10 and m("ortak2", e)["dronsuz_karede_yanlis_alarm_orani"] <= 0.05: e_sec = e; break
    if e_sec is None: e_sec, isaret = 0.50, " (alarm sınırı yok)"
    R[ad] = dict(o=m("ortak2", 0.5)["AP@0.5"], h=m("halmstad_dog", 0.5)["AP@0.5"], e=e_sec, i=isaret, R=m("ortak2", e_sec)["recall"],
                 yk=alarm(v["yakin_dog"], e_sec), yk30=alarm(v["yakin_dog"], 0.30), aot=m("aot_dog", e_sec)["dronsuz_karede_yanlis_alarm_orani"], oya=m("ortak2", e_sec)["dronsuz_karede_yanlis_alarm_orani"])
b = R.get("v5n_epoch3_ema"); assert b, "v5 sonucu yok"
print("| model | ortak2 mAP50 | Halmstad doğ. | eşik | ortak2 R | yakın plan alarm (kendi eşiği / 0,30) | AOT YA | ortak2 YA | 1 | 2 | 3 | 4 |\n|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|")
gec = []
for ad, x in R.items():
    s = [x["o"] >= 0.45, x["h"] >= b["h"] - 0.05, x["yk"] <= b["yk"] / 2, x["R"] >= b["R"] - 0.05] if ad != "v5n_epoch3_ema" else [None] * 4
    if ad != "v5n_epoch3_ema" and all(s): gec.append(ad)
    f = lambda z: "—" if z is None else ("✓" if z else "✗")
    print(f"| {ad} | {x['o']:.4f} | {x['h']:.4f} | {x['e']:.2f}{x['i']} | {x['R']:.4f} | {x['yk']} / {x['yk30']} | {x['aot']*100:.1f}% | {x['oya']*100:.1f}% | " + " | ".join(f(z) for z in s) + " |")
print(f"\nSınırlar: Halmstad ≥ {b['h'] - 0.05:.4f}; yakın plan ≤ {b['yk'] / 2}; ortak2 R ≥ {b['R'] - 0.05:.4f}")
print("SONUÇ:", (max(gec, key=lambda a: R[a]["h"]) + " v5'in yerine geçer") if gec else "dört şartı sağlayan v6 turu yok → v5n_epoch3_ema kalır")
