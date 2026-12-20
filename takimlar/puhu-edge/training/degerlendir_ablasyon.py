"""Görüntü bazlı eşlenik yeniden örnekleme ile AP50."""
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from modeller import Algilayici, Kazanc
from ortak import ADIM, Veri, topla, iyilestir, sinir, koseler
from veri_hazirla import oku, yaz


def coz(ciktilar):
    tum = []
    for p, s in zip(ciktilar, ADIM):
        n = p.shape[-1]
        y, x = torch.meshgrid(*[torch.arange(n, device=p.device)]*2, indexing="ij")
        v = p.float().permute(0, 2, 3, 1)
        xy = (v[..., :2]+torch.stack((x, y), -1))*s
        wh = v[..., 2:4].exp()*s
        skor = v[..., 4:5].sigmoid()*v[..., 5:].sigmoid()
        tum.append(torch.cat((xy, wh, skor), -1).flatten(1, 2))
    return torch.cat(tum, 1).cpu().numpy()


def bastir(tahmin, hw, esik=.001):
    h, w = hw
    kutu = koseler(tahmin[:, :4]).clip(0, [w, h, w, h])
    xywh = kutu.copy()
    xywh[:, 2:] -= kutu[:, :2]
    sonuc = []
    for c in range(2):
        skor = tahmin[:, 4+c]
        i = np.flatnonzero((skor > esik) & (xywh[:, 2:] > 0).all(1))
        if len(i):
            secim = cv2.dnn.NMSBoxes(xywh[i].tolist(), skor[i].tolist(), esik, .55)
            for j in i[np.asarray(secim, dtype=int).ravel()[:100]]:
                sonuc.append((c, skor[j], *kutu[j]))
    return np.asarray(sonuc).reshape(-1, 6)


def eslestir(gercek, tahmin, c):
    kalan = koseler(gercek[gercek[:, 0] == c, 1:])
    n = len(kalan)
    sonuc = []
    for _, skor, *k in sorted(tahmin[tahmin[:, 0] == c], key=lambda r: -r[1]):
        dogru = False
        if len(kalan):
            ortak = (np.minimum(kalan[:, 2:], k[2:]) -
                     np.maximum(kalan[:, :2], k[:2])).clip(0).prod(1)
            alan = (kalan[:, 2:]-kalan[:, :2]).prod(1) + (k[2]-k[0])*(k[3]-k[1])
            iou = ortak / np.maximum(alan-ortak, 1e-9)
            j = iou.argmax()
            if iou[j] >= .5:
                dogru = True
                kalan = np.delete(kalan, j, axis=0)
        sonuc.append((skor, dogru))
    return n, sonuc


def hazir(sonuclar, c):
    sayi, kayit = [], []
    for i, (y, t) in enumerate(sonuclar):
        n, satir = eslestir(y, t, c)
        sayi.append(n)
        kayit.extend((skor, i, d) for skor, d in satir)
    kayit.sort(key=lambda x: -x[0])
    _, i, d = np.array(kayit).reshape(-1, 3).T
    return np.asarray(sayi), i.astype(int), d


def ap50(veri, agirlik):
    n, i, d = veri
    toplam = n @ agirlik
    if not toplam:
        return np.nan
    w = agirlik[i]
    tp = np.cumsum(w*d)
    p = tp / np.maximum(1, np.cumsum(w))
    p = np.maximum.accumulate(p[::-1])[::-1]
    noktalar = np.searchsorted(tp*100, np.arange(101)*toplam)
    return float(np.r_[p, 0][noktalar].mean())


def rapor(sonuclar, tekrar=0):
    n = len(sonuclar)
    veriler = [hazir(sonuclar, c) for c in range(2)]
    def olc(w):
        a, b = (ap50(v, w) for v in veriler)
        return [a, b, (a+b)/2]
    deger = olc(np.ones(n, int))
    if not np.isfinite(deger).all():
        raise ValueError("Ölçüm için her iki sınıf da gerekli")
    rng = np.random.default_rng(67)
    ornek = [olc(np.bincount(rng.integers(n, size=n), minlength=n)) for _ in range(tekrar)]
    sonuc = {}
    for i, ad in enumerate(("Insan", "Arac", "mAP50")):
        sonuc[ad] = {"AP50": deger[i]}
        if tekrar:
            d = np.array(ornek)[:, i]
            d = d[np.isfinite(d)]
            sonuc[ad].update(gecerli=len(d), GA95=np.percentile(d, [2.5, 97.5]).tolist() if len(d) else None)
    return sonuc


@torch.inference_mode()
def olcum(ag, kazanc, yukleyici, cihaz, tekrar=0):
    ag.eval()
    if kazanc is not None:
        kazanc.eval()
    sonuc = []
    for x, hw, y in yukleyici:
        x = x.to(cihaz).float()/255
        if kazanc is not None:
            x, _ = iyilestir(kazanc, x, sinir(hw.to(cihaz)))
        for t, boy, et in zip(coz(ag(x)), hw.numpy(), y):
            sonuc.append((et, bastir(t, boy)))
    return rapor(sonuc, tekrar)


def aglar(kok, cihaz):
    """Ad: (algılayıcı, kazanç). Harfler eğitim aşamasıdır, A ve C ham görüntüyle çalışır."""
    ag, g = {}, {None: None}
    for ad in "abc":
        durum = torch.load(kok / f"{ad}.pt", map_location="cpu", weights_only=True)
        if ad != "b":
            ag[ad] = Algilayici()
            ag[ad].load_state_dict(durum["algilayici"])
            ag[ad].to(cihaz).eval()
        if ad != "a":
            g[ad] = Kazanc()
            g[ad].load_state_dict(durum["kazanc"])
            g[ad].to(cihaz).eval()
    return {"A": (ag["a"], None), "B": (ag["a"], g["b"]), "C": (ag["c"], None), "D": (ag["c"], g["c"])}


def sec(kok):
    """Karta giden iki ağlı çift yalnız doğrulama kümesiyle seçilir."""
    val = oku(kok / "ablasyon_val.json")
    return max("DB", key=lambda k: val[k]["mAP50"]["AP50"])


def ablasyon(kok, bolum, cihaz, tekrar=1000):
    yol = kok / f"ablasyon_{bolum}.json"
    if yol.exists():
        return
    yukle = DataLoader(Veri(kok, bolum), batch_size=8, collate_fn=topla)
    if bolum == "test":
        (kok / "test.basladi").touch(exist_ok=False)
    sonuc = {}
    for ad, (ag, k) in aglar(kok, cihaz).items():
        sonuc[ad] = olcum(ag, k, yukle, cihaz, tekrar)
        print(bolum, ad, sonuc[ad]["mAP50"])
    yaz(yol, sonuc)
