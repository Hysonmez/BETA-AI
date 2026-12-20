"""Kayıtlı kareleri yeni bölünmeye göre train/val klasörleri arasında taşır, kayıtları günceller.

Kullanım: python yeniden_bol.py <cikti> <bolunme.json>
bolunme.json: {"plan": {ad: "train"|"val"}, ...}
DNIT kayıtlarında yol_kesiti alanı da gerçek yol kesitine (ad parçaları 1-3) güncellenir.
"""
import glob
import json
import os
import sys

CIKTI, PLAN = sys.argv[1], sys.argv[2]
plan = json.load(open(PLAN))["plan"]
tasinan = 0
for f in glob.glob(f"{CIKTI}/meta/kayitlar_*.jsonl"):
    yeni = []
    for line in open(f):
        k = json.loads(line)
        if k["kaynak"] == "DNIT_CracksPotholes":
            k["yol_kesiti"] = "_".join(k["ad"][5:].split("_")[1:4])
        hedef = plan.get(k["ad"], k["bolum"])
        if hedef != k["bolum"]:
            for d, uz in (("images", "jpg"), ("masks", "png"), ("masks_kaynak", "png"), ("depth", "png")):
                eski = f"{CIKTI}/{d}/{k['bolum']}/{k['ad']}.{uz}"
                if os.path.exists(eski):
                    os.makedirs(f"{CIKTI}/{d}/{hedef}", exist_ok=True)
                    os.replace(eski, f"{CIKTI}/{d}/{hedef}/{k['ad']}.{uz}")
            k["bolum"] = hedef
            tasinan += 1
        yeni.append(json.dumps(k, ensure_ascii=False) + "\n")
    open(f + ".tmp", "w").writelines(yeni)
    os.replace(f + ".tmp", f)
print("taşınan kare:", tasinan)
