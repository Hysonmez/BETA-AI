"""Eğitim ve ölçüm için aynı piksel geometrisi."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from veri_hazirla import bulanik, oku, yollar, ozet

ADIM = (8, 16, 32)


def kirp(im, y):
    """Rastgele pencere. Yarıdan çoğu dışarıda kalan nesne yalnız kayıptan çıkarılır."""
    h, w = im.shape[:2]
    cw, ch = (max(32, round(n*np.random.uniform(.5, 1))) for n in (w, h))
    cw, ch = min(cw, w), min(ch, h)
    l, t = np.random.randint(w-cw+1), np.random.randint(h-ch+1)
    k = koseler(y[:, 1:]*[w, h, w, h])
    yeni = k.clip([l, t, l, t], [l+cw, t+ch, l+cw, t+ch])
    alan, kalan = ((a[:, 2:]-a[:, :2]).prod(1) for a in (k, yeni))
    y = y.copy()
    y[kalan < .5*alan, 0] = -1
    yeni -= [l, t, l, t]
    y[:, 1:] = np.concatenate(((yeni[:, :2]+yeni[:, 2:])/2, yeni[:, 2:]-yeni[:, :2]), 1)/[cw, ch, cw, ch]
    return im[t:t+ch, l:l+cw], y[(yeni[:, 2:]-yeni[:, :2] > 2).all(1)]


def bulanik_ornek(im, y):
    """Bulanık bölge insan ipucu olmasın: bazen baş, bazen ilgisiz yerler bulanıklaşır."""
    h, w = im.shape[:2]
    if np.random.rand() < .3:
        for c, a, b, bw, bh in y:
            if c == 0 and np.random.rand() < .8:
                bulanik(im[max(0, int((b-bh/2-.05*bh)*h)):int((b-bh/2+.32*bh)*h)+1,
                           max(0, int((a-.68*bw)*w)):int((a+.68*bw)*w)+1])
    if np.random.rand() < .3:
        for _ in range(np.random.randint(1, 5)):
            bw, bh = (np.random.uniform(.03, .35, 2)*[w, h]).astype(int)+2
            l, t = np.random.randint(max(1, w-bw)), np.random.randint(max(1, h-bh))
            bulanik(im[t:t+bh, l:l+bw])


class Veri(Dataset):
    def __init__(self, kok, bolum, egitim=False):
        self.egitim = egitim
        self.satir = []
        # Eksik doğrulanmış karelerde etiketsiz nesne olabilecek bölgeler (eksik_tara.py).
        yol = kok / "yoksay.json"
        bolge = oku(yol) if egitim and yol.exists() else {}
        for r in oku(kok / "manifest.json"):
            if r["split"] != bolum:
                continue
            jpg, txt = yollar(kok, "test-seti" if bolum == "test" else bolum, r["ad"])
            if ozet(jpg) != r["sha256"] or ozet(txt) != r["etiket_sha256"]:
                raise ValueError(f"Dosya değişmiş {r['ad']}")
            etiket = np.array(txt.read_text().split(), np.float32).reshape(-1, 5)
            if egitim:
                # Eksi sınıflar yalnız kayıp maskesidir, YOLO dosyasına yazılmaz.
                yok_say = [[-1, *k[1:]] for k in r["grup"]]
                yok_say += [[-1, *k] for k in bolge.get(r["ad"], ())]
                if yok_say:
                    etiket = np.vstack((etiket, np.asarray(yok_say, np.float32)))
            self.satir.append((jpg, etiket))
        if not self.satir:
            raise ValueError(f"Boş bölüm {bolum}")

    def __len__(self):
        return len(self.satir)

    def __getitem__(self, i):
        jpg, etiket = self.satir[i]
        im = cv2.imread(str(jpg))
        y = etiket.copy()
        boy = 640
        if self.egitim:
            bulanik_ornek(im, y)
        if self.egitim and np.random.rand() < .7:
            im, y = kirp(im, y)
            boy = round(640*np.random.uniform(.6, 1))
        h, w = im.shape[:2]
        s = boy/max(w, h)
        w, h = max(1, round(w*s)), max(1, round(h*s))
        im = cv2.resize(im, (w, h))
        if self.egitim and np.random.rand() < .5:
            im = im[:, ::-1]
            y[:, 1] = 1-y[:, 1]
        y[:, 1:] *= [w, h, w, h]
        x = np.full((640, 640, 3), 114, np.uint8)
        x[:h, :w] = im[:, :, ::-1]
        return torch.from_numpy(x).permute(2, 0, 1), torch.tensor([h, w]), y


def topla(grup):
    x, hw, y = zip(*grup)
    return torch.stack(x), torch.stack(hw), y


def sinir(hw):
    d = torch.arange(640, device=hw.device)
    return ((d[None, :, None] < hw[:, 0, None, None]) &
            (d[None, None, :] < hw[:, 1, None, None]))[:, None]


def iyilestir(ag, x, maske):
    g = ag(F.avg_pool2d(x, 4)).float()
    return torch.where(maske, (x*g).clamp(0, 1), x), g


def koseler(y):
    return np.concatenate((y[..., :2]-y[..., 2:]/2, y[..., :2]+y[..., 2:]/2), -1)
