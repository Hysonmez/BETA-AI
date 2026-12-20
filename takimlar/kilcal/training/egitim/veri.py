"""VisA veri okuyucuları (Amazon VisA, CC BY 4.0).

Beklenen yapı (resmî tar açıldığında): <kok>/split_csv/1cls.csv ve <kok>/<kategori>/Data/...
1cls.csv sütunları: object, split, label, image, mask (yollar köke göre).
Ayrım kuralı: eğitim ve öğretmen damıtması YALNIZ split=train satırlarını görür; test satırları yalnız
değerlendirmede ve test-seti/ seçiminde kullanılır.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from modeller import GIRIS, IMAGENET_ORT, IMAGENET_STD

PCB = ("pcb1", "pcb2", "pcb3", "pcb4")
TUM_KATEGORILER = ("candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
                   "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum")


def satirlar(kok: Path, kategoriler=None, bolum=None, etiket=None) -> list[dict]:
    with open(Path(kok) / "split_csv" / "1cls.csv", newline="") as f:
        sonuc = list(csv.DictReader(f))
    if kategoriler is not None:
        sonuc = [r for r in sonuc if r["object"] in kategoriler]
    if bolum is not None:
        sonuc = [r for r in sonuc if r["split"] == bolum]
    if etiket is not None:
        sonuc = [r for r in sonuc if r["label"] == etiket]
    return sonuc


def egitim_dogrulama_ayir(normal: list[dict], oran: float = 0.1, tohum: int = 0):
    """Eğitim normallerinin %10'u quantile normalizasyonu için doğrulamaya ayrılır (EfficientAD makalesi)."""
    r = list(normal)
    random.Random(tohum).shuffle(r)
    n = max(1, int(len(r) * oran))
    return r[n:], r[:n]


NORMALIZE = T.Normalize(IMAGENET_ORT, IMAGENET_STD)
TENSOR = T.Compose([T.Resize((GIRIS, GIRIS)), T.ToTensor(), NORMALIZE])
AE_RENK = [T.ColorJitter(brightness=(0.8, 1.2)), T.ColorJitter(contrast=(0.8, 1.2)),
           T.ColorJitter(saturation=(0.8, 1.2))]


class NormalGoruntu(Dataset):
    """Öğrenci+AE eğitimi: (görüntü, AE için renk artırımlı görüntü)."""

    def __init__(self, kok: Path, satir_listesi: list[dict], sentetik=None):
        self.kok, self.s, self.sentetik = Path(kok), satir_listesi, sentetik

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        img = Image.open(self.kok / self.s[i]["image"]).convert("RGB").resize((GIRIS, GIRIS), Image.BILINEAR)
        ae_img = random.choice(AE_RENK)(img)
        cikti = {"x": NORMALIZE(T.functional.to_tensor(img)), "x_ae": NORMALIZE(T.functional.to_tensor(ae_img))}
        if self.sentetik is not None:
            bozuk, maske = self.sentetik(np.asarray(img))
            cikti["x_syn"] = NORMALIZE(T.functional.to_tensor(Image.fromarray(bozuk)))
            cikti["m_syn"] = torch.from_numpy(maske[None].astype(np.float32))
        return cikti


class CezaGoruntu(Dataset):
    """Öğrenci ceza kaybı için dağılım dışı görüntüler.

    Özgün yöntem ImageNet kullanır. Burada PCB dışındaki 8 VisA kategorisinin eğitim normalleri kullanılır
    (lisans temiz, zaten indirilmiş). Artırım özgün koddaki gibi: 2x büyütüp rastgele gri, merkezden kırp.
    """

    def __init__(self, kok: Path, satir_listesi: list[dict]):
        self.kok, self.s = Path(kok), satir_listesi
        self.t = T.Compose([T.Resize(2 * GIRIS), T.RandomGrayscale(0.3), T.CenterCrop(GIRIS), T.ToTensor(), NORMALIZE])

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        return self.t(Image.open(self.kok / self.s[i]["image"]).convert("RGB"))


class TestGoruntu(Dataset):
    """VisA test satırları: (görüntü, maske 0/1 256x256, etiket)."""

    def __init__(self, kok: Path, satir_listesi: list[dict]):
        self.kok, self.s = Path(kok), satir_listesi

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        r = self.s[i]
        x = TENSOR(Image.open(self.kok / r["image"]).convert("RGB"))
        if r["mask"]:
            m = Image.open(self.kok / r["mask"]).convert("L").resize((GIRIS, GIRIS), Image.NEAREST)
            m = (np.asarray(m) > 0).astype(np.uint8)
        else:
            m = np.zeros((GIRIS, GIRIS), np.uint8)
        return x, torch.from_numpy(m), int(r["label"] == "anomaly")


def sonsuz(yukleyici):
    while True:
        yield from yukleyici
