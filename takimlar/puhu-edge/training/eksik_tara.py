"""Eksik doğrulanmış eğitim karelerinde etiketsiz kalmış olabilecek kişi ve araçları bulur.

Sonuç etiket olarak kullanılmaz. Bulunan bölgeler yalnız arka plan kaybından çıkarılır.
Torchvision Faster R-CNN (BSD-3) COCO ağırlığı kullanılır.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights,
                                          fasterrcnn_resnet50_fpn_v2)

from ortak import koseler
from veri_hazirla import oku, yaz, yollar

SINIF = {1: 0, 2: 1, 3: 1, 4: 1, 6: 1, 8: 1}  # COCO -> Insan, Arac


class Kareler(Dataset):
    def __init__(self, kok):
        self.yol = [(r["ad"], *yollar(kok, "train", r["ad"]))
                    for r in oku(kok / "manifest.json") if r["split"] == "train" and not r["tam"]]

    def __len__(self):
        return len(self.yol)

    def __getitem__(self, i):
        ad, jpg, txt = self.yol[i]
        x = torch.from_numpy(cv2.imread(str(jpg))[:, :, ::-1].copy()).permute(2, 0, 1).float()/255
        # Karanlıkta kaçırmamak için ortalamayı 0,4'e yaklaştır.
        x = x.pow(float(np.clip(np.log(.4)/np.log(x.mean().clamp(.01, .9).item()), .35, 1)))
        return ad, x, np.array(txt.read_text().split(), np.float32).reshape(-1, 5)


@torch.inference_mode()
def tara(kok):
    ag = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                                    min_size=600, max_size=960, box_score_thresh=.3).cuda().eval()
    sonuc = {}
    yukle = DataLoader(Kareler(kok), batch_size=8, num_workers=2, collate_fn=lambda g: g)
    for i, grup in enumerate(yukle):
        with torch.autocast("cuda"):
            cikti = ag([x.cuda() for _, x, _ in grup])
        for (ad, x, y), c in zip(grup, cikti):
            h, w = x.shape[1:]
            bolge = []
            for k, s in zip(c["boxes"].float().cpu().numpy()/[w, h, w, h], c["labels"].tolist()):
                if s not in SINIF:
                    continue
                g = koseler(y[y[:, 0] == SINIF[s], 1:])
                kesisim = (np.minimum(g[:, 2:], k[2:])-np.maximum(g[:, :2], k[:2])).clip(0).prod(1)
                birlesim = (g[:, 2:]-g[:, :2]).prod(1)+(k[2:]-k[:2]).prod()-kesisim
                if not (kesisim > .45*birlesim).any():
                    bolge.append([float(v) for v in (*(k[:2]+k[2:])/2, *(k[2:]-k[:2]))])
            if bolge:
                sonuc[ad] = bolge
        if i % 100 == 0:
            print(f"{(i+1)*8}/{len(yukle.dataset)} kare, {len(sonuc)} karede bölge", flush=True)
    yaz(kok / "yoksay.json", sonuc)
    print("Bitti", len(sonuc), sum(map(len, sonuc.values())))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    tara(Path(sys.argv[1]))
