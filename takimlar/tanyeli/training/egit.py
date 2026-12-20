"""Eski modeli RELU ile ve IHA'siz orneklerle yeniden egitir. SiLU ve GELU karttaki hizlandiriciyi donduruyor, RELU dondurmuyor.
  python egit.py ESKI.pt SET/data.yaml CIKTI_KLASORU AD TUR [--oran 1.0] [--yigin 16] [--isci 2]
Yarida kalirsa: python egit.py --devam CIKTI_KLASORU/AD/weights/last.pt"""
import argparse

import torch
from ultralytics import YOLO
from ultralytics.nn.modules import Conv


def main():
    a = argparse.ArgumentParser(); a.add_argument("ds", nargs="*"); a.add_argument("--devam")
    a.add_argument("--oran", type=float, default=1.0); a.add_argument("--yigin", type=int, default=16); a.add_argument("--isci", type=int, default=2)
    a.add_argument("--ince", action="store_true", help="kisa bitirme: dusuk ogrenme hizi, mozaik yok")
    a.add_argument("--hiz", type=float, default=0.005, help="baslangic ogrenme hizi"); a.add_argument("--kapat", type=int, default=8, help="son kac turda mozaik kapali")
    a = a.parse_args()
    if a.devam:
        Conv.default_act = torch.nn.ReLU()
        YOLO(a.devam).train(resume=True); return
    eski, veri, cikti, ad, tur = a.ds
    m = YOLO(eski)
    m.model.yaml["activation"] = "torch.nn.ReLU()"      # egitici modeli bu tariften kurar, agirliklari eskiden alir

    def denetle(t):
        adlar = [type(x).__name__ for x in t.model.modules()]
        print("AKTIVASYON relu", adlar.count("ReLU"), "silu", adlar.count("SiLU"), flush=True)
        assert "ReLU" in adlar and "SiLU" not in adlar
    m.add_callback("on_train_start", denetle)
    m.train(data=veri, project=cikti, name=ad, exist_ok=True, epochs=int(tur), imgsz=640, batch=a.yigin, workers=a.isci, device=0,
            fraction=a.oran, optimizer="SGD", lr0=0.002 if a.ince else a.hiz, lrf=0.02, cos_lr=True, warmup_epochs=0 if a.ince else 1, close_mosaic=int(tur) if a.ince else a.kapat, degrees=10,
            patience=0, save_period=5, cache=False, amp=True, plots=False, seed=0)


if __name__ == "__main__":
    main()
