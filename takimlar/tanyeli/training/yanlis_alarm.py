"""Icinde IHA olmayan resimlerde yanlis alarm sayar (bilgisayarda, 32 bit, islemci).

    python training/yanlis_alarm.py --resimler <klasor> --model model/model.onnx --sonuc docs/yanlis_alarm.json
"""
import argparse
import glob
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from model_calistir import Model  # noqa: E402

ESIKLER = (0.35, 0.5, 0.7)  # 0.35: uygulamada kullanilan esik


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--resimler", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--sonuc", required=True)
    a = a.parse_args()
    yollar = sorted(glob.glob(os.path.join(a.resimler, "*.jpg")))
    if not yollar:
        raise SystemExit("resim yok: " + a.resimler)
    model = Model(a.model)
    skorlar = {}
    for yol in yollar:
        kare = cv2.imread(yol)
        if kare is None:
            raise SystemExit("okunamadi: " + yol)
        skorlar[os.path.basename(yol)] = [t[4] for t in model.bul(kare, min(ESIKLER))]
    sonuc = {"resim_sayisi": len(yollar), "donanim": model.donanim, "esikler": {}}
    for e in ESIKLER:
        sayi = [sum(s >= e for s in v) for v in skorlar.values()]
        sonuc["esikler"][str(e)] = {"yanlis_alarmli_resim": sum(n > 0 for n in sayi), "yanlis_kutu": sum(sayi)}
    sonuc["skorlar"] = skorlar
    with open(a.sonuc, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in sonuc.items() if k != "skorlar"}))


if __name__ == "__main__":
    main()
