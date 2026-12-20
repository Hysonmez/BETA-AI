"""Kaydedilmiş modeli doğrulama kümesinde değerlendirir.

Kullanım: python degerlendir.py [--model kosular/tam_v1/en_iyi.pt]
Çıktı: genel mIoU, sınıf IoU, kaynak bazında sınıf IoU (yalnız etiketli sınıflar), derinlik, hız.
Sonuç modelin klasörüne degerlendirme.json olarak da yazılır.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from egit import NORM, SINIFLAR, derinlik_olcutleri, iou_hesapla  # noqa: E402
from model import ZeminGozuNet  # noqa: E402
from veri import KAYNAKLAR, ZeminVeri  # noqa: E402


def model_yukle(yol, cihaz):
    kayit = torch.load(yol, map_location=cihaz, weights_only=False)
    a = kayit["ayarlar"]
    ag = ZeminGozuNet(a["sinif_sayisi"], a["fpn_kanal"], on_egitimli=False).to(cihaz)
    ag.load_state_dict(kayit["model"])
    return ag.eval(), a, kayit


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path(__file__).resolve().parent / "kosular/tam_v1/en_iyi.pt"))
    ap.add_argument("--veri", default=None, help="başka bir veri seti kökünde ölç (varsayılan: modelin kendi veri seti)")
    ap.add_argument("--cikti", default="degerlendirme.json", help="modelin klasörüne yazılacak sonuç dosyası adı")
    arg = ap.parse_args()
    cihaz = torch.device("cuda")
    ag, a, kayit = model_yukle(arg.model, cihaz)
    ort, std = NORM[a["normalizasyon"]]
    veri = ZeminVeri(arg.veri or a["veri_koku"], "lists/val.txt", egitim=False, boyut=tuple(a["boyut"]),
                     ortalama=ort, std=std)
    yuk = DataLoader(veri, batch_size=32, num_workers=8)
    C = a["sinif_sayisi"]
    kar = np.zeros((len(KAYNAKLAR), C, C), np.int64)
    ar_t = d1_t = 0.0
    n_d = 0
    for x, y, d, _, kaynak in yuk:
        x, y, d = x.to(cihaz), y.to(cihaz), d.to(cihaz)
        seg, der = ag(x)
        t = seg.argmax(1)
        g = y != 255
        for k in range(len(KAYNAKLAR)):
            s = (kaynak == k).to(cihaz).view(-1, 1, 1) & g
            if s.any():
                kar[k] += torch.bincount(y[s] * C + t[s], minlength=C * C).view(C, C).cpu().numpy()
        ar, d1, n = derinlik_olcutleri(der, d)
        ar_t, d1_t, n_d = ar_t + ar, d1_t + d1, n_d + n

    # Hız: tek görüntü, FP32, GPU
    x1 = torch.randn(1, 3, *a["boyut"], device=cihaz)
    for _ in range(20):
        ag(x1)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(200):
        ag(x1)
    torch.cuda.synchronize()
    ms = (time.time() - t0) / 200 * 1000

    genel = iou_hesapla(kar.sum(0))
    sonuc = {"model": arg.model, "epoch": kayit["epoch"], "miou": float(np.nanmean(genel)),
             "sinif_iou": {s: float(v) for s, v in zip(SINIFLAR, genel)},
             "piksel_dogruluk": float(np.trace(kar.sum(0)) / kar.sum()),
             "derinlik_absrel": ar_t / n_d, "derinlik_delta1": d1_t / n_d,
             "gpu_fp32_ms_tek_goruntu": ms, "kaynak": {}}
    print(f"Model: {arg.model} (epoch {kayit['epoch']})")
    print(f"Genel mIoU {sonuc['miou']:.4f} | piksel doğruluğu {sonuc['piksel_dogruluk']:.4f} | "
          f"derinlik AbsRel {sonuc['derinlik_absrel']:.3f} δ1 {sonuc['derinlik_delta1']:.3f} | "
          f"GPU {ms:.1f} ms/görüntü")
    print("Sınıf IoU: " + ", ".join(f"{s} {v:.3f}" for s, v in sonuc["sinif_iou"].items()))
    for k, ad in enumerate(KAYNAKLAR):
        iou = iou_hesapla(kar[k])
        etiketli = kar[k].sum(1) > 0
        sinif = {SINIFLAR[c]: float(iou[c]) for c in range(C) if etiketli[c]}
        sonuc["kaynak"][ad] = {"miou": float(np.mean(list(sinif.values()))), "sinif_iou": sinif}
        print(f"  {ad:6s} mIoU {sonuc['kaynak'][ad]['miou']:.3f}: "
              + ", ".join(f"{s} {v:.3f}" for s, v in sinif.items()))
    json.dump(sonuc, open(Path(arg.model).parent / arg.cikti, "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
