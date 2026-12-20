"""YOLOX-x ile eksik doğrulanmış eğitim karelerine etiket ve yoksay bölgesi ekler. Megvii YOLOX deposunu (Apache-2.0, https://github.com/Megvii-BaseDetection/YOLOX) PYTHONPATH'e ekleyin."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from ince_ayar import doldur, etiket, isci_baslat
from ortak import koseler
from ti_modeli import ARAC
from veri_hazirla import oku, yaz, yollar

BOY = 800


def yukle(ad, yol, cihaz):
    from yolox.exp import get_exp

    ag = get_exp(None, ad).get_model()
    ag.load_state_dict(torch.load(yol, map_location="cpu", weights_only=True)["model"])
    return ag.to(cihaz).eval()


def son(cikti, esik=.001):
    # COCO araç sınıflarını NMS öncesinde birleştir.
    sinif = cikti[:, 5:]
    skor = cikti[:, 4:5]*torch.stack((sinif[:, 0], sinif[:, ARAC].amax(1)), 1)
    i, c = torch.where(skor > esik)
    aday = torch.cat((c[:, None], skor[i, c, None], cikti[i, :4]), 1).cpu().numpy()
    aday[:, 2:4] -= aday[:, 4:]/2
    secim = []
    for sinif in (0, 1):
        indis = np.flatnonzero(aday[:, 0] == sinif)
        if len(indis):
            kutu = aday[indis]
            sec = cv2.dnn.NMSBoxes(kutu[:, 2:].tolist(), kutu[:, 1].tolist(), esik, .55)
            secim.extend(indis[np.asarray(sec, dtype=int).ravel()])
    aday = aday[secim]
    aday[:, 4:] += aday[:, 2:4]
    return aday[np.argsort(-aday[:, 1])[:200]]


class Kareler(Dataset):
    def __init__(self, kok):
        self.kok = kok
        self.kayit = [r for r in oku(kok/"manifest.json") if r["split"] == "train" and not r["tam"]]

    def __len__(self):
        return len(self.kayit)

    def __getitem__(self, i):
        r = self.kayit[i]
        jpg, txt = yollar(self.kok, "train", r["ad"])
        x, hw = doldur(jpg, BOY)
        return torch.from_numpy(x).permute(2, 0, 1), hw, etiket(txt), r


def kesisim(kutu, diger):
    fark = np.minimum(kutu[2:], diger[:, 2:])-np.maximum(kutu[:2], diger[:, :2])
    return fark.clip(0).prod(1)


def ayikla(tahmin, hw, y, grup):
    h, w = hw
    gercek = koseler(y[:, 1:])
    bolge = koseler(np.asarray(grup, np.float32).reshape(-1, 5)[:, 1:])
    etiketler, yoksay = [], []
    for c, skor, *k in tahmin:
        kutu = np.clip(np.asarray(k)/[w, h, w, h], 0, 1)
        boy = kutu[2:]-kutu[:2]
        if (boy <= .003).any():
            continue
        ayni = gercek[y[:, 0] == c]
        ortak = kesisim(kutu, ayni)
        birlesim = boy.prod() + (ayni[:, 2:]-ayni[:, :2]).prod(1) - ortak
        if (ortak > .45*birlesim).any() or (kesisim(kutu, bolge) > .6*boy.prod()).any():
            continue
        xywh = [*(kutu[:2]+boy/2), *boy]
        if skor >= .6:
            etiketler.append([int(c), *xywh, float(skor)])
        else:
            yoksay.append(xywh)
    return dict(etiket=etiketler, yoksay=yoksay)


def topla(grup):
    x, *bilgi = zip(*grup)
    return torch.stack(x), list(zip(*bilgi))


@torch.inference_mode()
def tara(kok, agirlik, parti, isci):
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    ag = yukle("yolox-x", agirlik, cihaz)
    if cihaz == "cuda":
        ag.half()
    veri = Kareler(kok)
    sonuc = {}
    for x, bilgi in DataLoader(veri, batch_size=parti, num_workers=isci, collate_fn=topla,
                               worker_init_fn=isci_baslat):
        x = x.to(cihaz, dtype=next(ag.parameters()).dtype)
        ham = ag(x).float()
        ters = ag(x.flip(3)).float()
        ters[..., 0] = BOY-ters[..., 0]
        for t, (hw, y, r) in zip(torch.cat((ham, ters), 1), bilgi):
            ek = ayikla(son(t, .15), hw, y, r["grup"])
            if ek["etiket"] or ek["yoksay"]:
                sonuc[r["ad"]] = ek
    yaz(kok/"yalanci.json", sonuc)
    print(f"{len(veri)} karenin {len(sonuc)} tanesine etiket veya yoksay bölgesi eklendi")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kok", type=Path)
    p.add_argument("agirlik", type=Path, help="yolox_x.pth")
    p.add_argument("--parti", type=int, default=24)
    p.add_argument("--isci", type=int, default=10)
    tara(**vars(p.parse_args()))
