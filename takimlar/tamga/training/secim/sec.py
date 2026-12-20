"""Onaylı kural (8 bit): ortak2 mAP50 < 0,45 elenir → Halmstad doğ. mAP50 en yüksek → fark < 0,02 ise kendi eşiğinde AOT YA düşük olan.
Eşik: 0,20–0,50 (0,05) arasında AOT YA ≤ 0,10 VE ortak2 YA ≤ 0,05 sağlayan en düşük; yoksa 0,50 + işaret. Yuvarlanmamış oranlar."""
import sys, pickle, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "paket/src")); import degerlendir as d
V = Path.home() / "ek_projeler/t3_gemstone"
ADAY = {"eski nano": V/"colab_tidl/k07/sonuc/sonucE", "karisim_0.6": V/"colab_tidl/k07/sonuc/sonuc0.6", "karisim_0.65": V/"colab_tidl/k07/sonuc/sonuc0.65",
        "karisim_0.7": V/"colab_tidl/k07/sonuc/sonucK", "v5n_epoch2_ema": V/"colab/v5/sonuc_tidl/s_v5e2ema", "v5n_epoch3_ema": V/"colab/v5/sonuc_tidl/s_v5e3ema", "v5n_epoch3_ham": V/"colab/v5/sonuc_tidl/s_v5e3ham"}
ESIK = [round(0.20 + 0.05 * i, 2) for i in range(7)]
def oku(D, s):
    r = [x for p in sorted(glob.glob(str(D / f"{s}_t[0-9]*.pkl"))) for x in pickle.load(open(p, "rb"))]
    return [x[1] for x in r], [x[2] for x in r]
sat = []
for ad, D in ADAY.items():
    if not D.exists(): print("YOK", ad); continue
    v = {s: oku(D, s) for s in ("ortak2", "halmstad_dog", "aot_dog")}
    if not all(len(v[s][0]) for s in v): print("EKSİK", ad); continue
    m = lambda s, e: d.metrikler(*v[s], e)
    o50, h50 = m("ortak2", 0.5)["AP@0.5"], m("halmstad_dog", 0.5)["AP@0.5"]
    e_sec, isaret = None, ""
    for e in ESIK:
        if m("aot_dog", e)["dronsuz_karede_yanlis_alarm_orani"] <= 0.10 and m("ortak2", e)["dronsuz_karede_yanlis_alarm_orani"] <= 0.05: e_sec = e; break
    if e_sec is None: e_sec, isaret = 0.50, " (alarm sınırını sağlamıyor)"
    mo, ma, mh = m("ortak2", e_sec), m("aot_dog", e_sec), m("halmstad_dog", e_sec)
    sat.append(dict(ad=ad, o=o50, h=h50, e=e_sec, i=isaret, aot=ma["dronsuz_karede_yanlis_alarm_orani"], oya=mo["dronsuz_karede_yanlis_alarm_orani"], oR=mo["recall"], oP=mo["precision"], hR=mh["recall"], hya=mh["dronsuz_karede_yanlis_alarm_orani"]))
print("| model | ortak2 mAP50 | Halmstad doğ. mAP50 | eşik | AOT YA | ortak2 YA | ortak2 P / R | Halmstad R / YA | durum |\n|---|---:|---:|---:|---:|---:|---|---|---|")
gec = [x for x in sat if x["o"] >= 0.45]
for x in sorted(sat, key=lambda x: -x["h"]):
    print(f"| {x['ad']} | {x['o']:.4f} | {x['h']:.4f} | {x['e']:.2f}{x['i']} | {x['aot']*100:.1f}% | {x['oya']*100:.1f}% | {x['oP']:.2f} / {x['oR']:.2f} | {x['hR']:.2f} / {x['hya']*100:.0f}% | {'geçer' if x['o'] >= 0.45 else 'ELENİR'} |")
en = max(gec, key=lambda x: x["h"]); ber = [x for x in gec if en["h"] - x["h"] < 0.02]
sec = min(ber, key=lambda x: x["aot"])
print(f"\nEn yüksek Halmstad: {en['ad']} ({en['h']:.4f}); 0,02 içindekiler: {[x['ad'] for x in ber]}")
print(f"SEÇİLEN: {sec['ad']}, eşik {sec['e']:.2f}{sec['i']}")
