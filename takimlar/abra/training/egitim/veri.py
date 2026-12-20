"""Engelsiz Rota veri yükleyicisi.

Liste satırı: <görüntü> <maske> <derinlik ya da ->  (yollar veri seti köküne göre)
Maske: 0-7 sınıf, 255 belirsiz. Derinlik: uint16 PNG, metre = değer / 256, 0 = geçersiz.

Eğitim: rastgele kırpma (512:320 en-boy oranına yakın) + yeniden boyutlandırma, yatay çevirme,
renk oynatma. Doğrulama: tüm görüntü doğrudan hedef boyuta getirilir (kartta da böyle olacak).
Derinlik ve maske en yakın komşu ile küçültülür, geçersiz pikseller yayılmaz.
"""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter

KAYNAKLAR = ["sanpo", "goose", "rtk", "dnit", "kampus"]  # sıra korunmalı: yeni kaynak sona eklenir
DERINLIK_OLCEK = 256.0


def kaynak_no(dosya_adi):
    return KAYNAKLAR.index(Path(dosya_adi).name.split("_")[0])


class ZeminVeri(Dataset):
    def __init__(self, kok, liste, egitim, boyut=(320, 512), ortalama=(0.485, 0.456, 0.406),
                 std=(0.229, 0.224, 0.225), kirpma_alan=(0.35, 1.0), oran_oynama=0.1,
                 tam_goruntu_olasilik=0.3, renk=(0.3, 0.3, 0.3, 0.02), sinir=None):
        self.kok = Path(kok)
        self.egitim = egitim
        self.H, self.W = boyut
        self.ortalama = torch.tensor(ortalama).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.kirpma_alan = kirpma_alan
        self.oran_oynama = oran_oynama
        self.tam_goruntu_olasilik = tam_goruntu_olasilik
        self.renk = ColorJitter(*renk) if egitim else None

        self.ornekler = []
        for satir in open(self.kok / liste):
            p = satir.split()
            if not p:
                continue
            self.ornekler.append((p[0], p[1], None if p[2] == "-" else p[2]))
        if sinir:
            rnd = random.Random(0)
            rnd.shuffle(self.ornekler)
            self.ornekler = self.ornekler[:sinir]

    def __len__(self):
        return len(self.ornekler)

    def _kirpma_kutusu(self, w, h):
        if not self.egitim or random.random() < self.tam_goruntu_olasilik:
            return 0, 0, w, h
        oran = (self.W / self.H) * random.uniform(1 - self.oran_oynama, 1 + self.oran_oynama)
        if w / h > oran:
            kh, kw = h, h * oran
        else:
            kw, kh = w, w / oran
        k = random.uniform(self.kirpma_alan[0] ** 0.5, self.kirpma_alan[1] ** 0.5)
        kw, kh = max(16, int(kw * k)), max(16, int(kh * k))
        x0 = random.randint(0, w - kw)
        y0 = random.randint(0, h - kh)
        return x0, y0, x0 + kw, y0 + kh

    def __getitem__(self, i):
        g_yol, m_yol, d_yol = self.ornekler[i]
        goruntu = Image.open(self.kok / g_yol).convert("RGB")
        maske = Image.open(self.kok / m_yol)
        if d_yol:
            der = np.asarray(Image.open(self.kok / d_yol), dtype=np.float32) / DERINLIK_OLCEK
        else:
            der = np.zeros((goruntu.height, goruntu.width), np.float32)
        derinlik = Image.fromarray(der, mode="F")

        kutu = self._kirpma_kutusu(*goruntu.size)
        hedef = (self.W, self.H)
        goruntu = goruntu.resize(hedef, Image.BILINEAR, box=kutu)
        maske = maske.resize(hedef, Image.NEAREST, box=kutu)
        derinlik = derinlik.resize(hedef, Image.NEAREST, box=kutu)

        if self.egitim:
            if random.random() < 0.5:
                goruntu = goruntu.transpose(Image.FLIP_LEFT_RIGHT)
                maske = maske.transpose(Image.FLIP_LEFT_RIGHT)
                derinlik = derinlik.transpose(Image.FLIP_LEFT_RIGHT)
            goruntu = self.renk(goruntu)

        x = torch.from_numpy(np.asarray(goruntu, dtype=np.float32) / 255.0).permute(2, 0, 1)
        x = (x - self.ortalama) / self.std
        y = torch.from_numpy(np.array(maske, dtype=np.int64))
        d = torch.from_numpy(np.array(derinlik, dtype=np.float32)).unsqueeze(0)
        return x, y, d, d_yol is not None, kaynak_no(g_yol)
