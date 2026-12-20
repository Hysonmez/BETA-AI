"""Tüm kaynakların kayıtlarını birleştirir; liste dosyaları, istatistik,
sınıf ağırlıkları, classes.json ve İSTATİSTİK.md üretir."""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from siniflar import N, SINIFLAR, RENKLER  # noqa: E402

CIKTI = sys.argv[1]
K = []
for f in sorted(glob.glob(f"{CIKTI}/meta/kayitlar_*.jsonl")):
    for line in open(f):
        k = json.loads(line)
        if len(k["hist"]) != N + 1:
            raise SystemExit(f"{k['ad']}: histogram uzunluğu {len(k['hist'])}, beklenen {N + 1}")
        if os.path.exists(f"{CIKTI}/masks/{k['bolum']}/{k['ad']}.png"):
            K.append(k)
# tekrar eden kayıtları ele
K = list({(k["bolum"], k["ad"]): k for k in K}.values())
K.sort(key=lambda k: (k["bolum"], k["ad"]))

os.makedirs(f"{CIKTI}/lists", exist_ok=True)
for b in ("train", "val"):
    with open(f"{CIKTI}/lists/{b}.txt", "w") as f:
        for k in K:
            if k["bolum"] == b:
                d = f"depth/{b}/{k['ad']}.png" if k["derinlik_var"] else "-"
                f.write(f"images/{b}/{k['ad']}.jpg masks/{b}/{k['ad']}.png {d}\n")

with open(f"{CIKTI}/meta/metadata.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["ad", "bolum", "kaynak", "lisans", "genislik", "yukseklik", "derinlik_var", "keskinlik"]
               + [f"px_{i}_{s}" for i, s in enumerate(SINIFLAR)] + ["px_255_belirsiz"])
    for k in K:
        w.writerow([k["ad"], k["bolum"], k["kaynak"], k["lisans"], k["genislik"], k["yukseklik"],
                    int(k["derinlik_var"]), k.get("keskinlik", "")] + k["hist"])

json.dump({"siniflar": [{"id": i, "ad": s, "renk_rgb": list(RENKLER[i])} for i, s in enumerate(SINIFLAR)]
           + [{"id": 255, "ad": "belirsiz", "not": "kayıpta ve metrikte yok sayılır (ignore_index=255)"}]},
          open(f"{CIKTI}/classes.json", "w"), ensure_ascii=False, indent=2)

# --- istatistik ---
H = np.array([k["hist"] for k in K], float)
tr = np.array([k["bolum"] == "train" for k in K])


def tablo(maske_satir, baslik):
    Hs = H[maske_satir]
    pay = Hs[:, :N].sum(0) / max(Hs[:, :N].sum(), 1) * 100
    var = (Hs[:, :N] / np.maximum(Hs.sum(1, keepdims=True), 1) > 0.001).sum(0)
    s = f"\n### {baslik} ({int(maske_satir.sum())} görüntü)\n\n| No | Sınıf | Piksel payı (%) | Sınıfı içeren görüntü |\n|---|---|---|---|\n"
    for i, ad in enumerate(SINIFLAR):
        s += f"| {i} | {ad} | {pay[i]:.2f} | {int(var[i])} |\n"
    bel = Hs[:, N].sum() / max(Hs.sum(), 1) * 100
    s += f"| 255 | belirsiz | {bel:.2f} (toplam piksele göre) | – |\n"
    return s, pay


md = "# Veri seti istatistikleri\n\n## Kaynaklara göre görüntü sayısı\n\n| Kaynak | Lisans | train | val | Derinlik |\n|---|---|---|---|---|\n"
say = defaultdict(lambda: [0, 0, 0, ""])
for k in K:
    s = say[k["kaynak"]]
    s[0 if k["bolum"] == "train" else 1] += 1
    s[2] += int(k["derinlik_var"])
    s[3] = k["lisans"]
for ad, (a, b, d, lis) in sorted(say.items()):
    md += f"| {ad} | {lis} | {a} | {b} | {'var' if d else 'yok'} |\n"
md += f"| **Toplam** | | **{int(tr.sum())}** | **{int((~tr).sum())}** | |\n"
s1, pay_tr = tablo(tr, "Eğitim (train)")
s2, _ = tablo(~tr, "Doğrulama (val)")
md += "\n## Sınıf dağılımı\n" + s1 + s2
for kaynak in sorted(say):
    s3, _ = tablo(np.array([k["kaynak"] == kaynak for k in K]), f"Kaynak: {kaynak}")
    md += s3

# Önerilen sınıf ağırlıkları: medyan frekans dengeleme, [0.5, 10] aralığına kırpılmış
frek = np.maximum(pay_tr / 100, 1e-6)
agirlik = np.clip(np.median(frek) / frek, 0.5, 10.0)
md += "\n## Önerilen sınıf ağırlıkları (CrossEntropy için, medyan frekans dengeleme, 0.5–10 arası)\n\n"
md += "```python\nclass_weights = [" + ", ".join(f"{x:.2f}" for x in agirlik) + "]  # 0.." + str(N - 1) + "\n```\n"
json.dump({"class_weights": [round(float(x), 3) for x in agirlik]}, open(f"{CIKTI}/meta/class_weights.json", "w"), indent=2)
open(f"{CIKTI}/ISTATISTIK.md", "w").write(md)
print(md)
