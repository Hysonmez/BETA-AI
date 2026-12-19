"""TI YOLOX-S Lite modelini öğretmen etiketleriyle eğitir, en iyi EMA ağırlıklarını en_iyi.pt dosyasına yazar."""
import argparse
from copy import deepcopy
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from ti_modeli import DOSYA, kur
from modeller import Kazanc
from ortak import ADIM, bulanik_ornek, iyilestir, sinir, topla
from degerlendir_ablasyon import olcum
from egit import kaydet, tohumla
from veri_hazirla import oku

B = 640
cv2.setNumThreads(1)


def jpeg(yol, boy):
    # JPEG başlığından uzun kenarı oku, küçük hedefte yarım çözünürlükte aç.
    veri = yol.read_bytes()
    i, kip = 2, cv2.IMREAD_COLOR
    while i+9 < len(veri) and veri[i] == 255:
        if veri[i+1] in (192, 193, 194):
            if max(np.frombuffer(veri, ">u2", 2, i+5)) > 2*boy:
                kip = cv2.IMREAD_REDUCED_COLOR_2
            break
        i += 2 + int.from_bytes(veri[i+2:i+4], "big")
    im = cv2.imdecode(np.frombuffer(veri, np.uint8), kip)
    h, w = im.shape[:2]
    s = boy/max(h, w)
    return cv2.resize(im, (max(1, round(w*s)), max(1, round(h*s))))


def renk(im, karanlik):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    d = np.arange(256, dtype=np.float32)
    for i in (1, 2):
        hsv[..., i] = cv2.LUT(hsv[..., i], (d*np.random.uniform(.9, 1.1)).clip(0, 255).astype('uint8'))
    im = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if np.random.rand() < (.2 if karanlik else .6):
        g = np.random.uniform(.3, .9) if karanlik else np.random.uniform(.08, .6)
        x = cv2.LUT(im, (d/255)**2.2*g)
        gurultu = np.empty_like(x)
        cv2.randn(gurultu, (0,)*3, (1,)*3)
        x += gurultu*np.sqrt(.002**2 + .012**2*x)
        im = (255*np.clip(x, 0, 1)**(1/2.2)).round().astype('uint8')
    return im


def yerlestir(tuval, im, y, x, t, cevir, isik=None):
    # Etiketler sınıf, xywh, ağırlık. Eksi sınıf yalnız kayıp maskesi.
    h, w = im.shape[:2]
    y = y.copy()
    if cevir:
        im = im[:, ::-1]
        y[:, 1] = 1-y[:, 1]
    l, u, r, b = max(0, x), max(0, t), min(B, x+w), min(B, t+h)
    parca = im[u-t:b-t, l-x:r-x]
    y[:, 1:5] *= [w, h, w, h]
    merkez = y[:, 1:3] + [x, t]
    boy = y[:, 3:5]
    a = np.maximum(merkez-boy/2, [l, u])
    z = np.minimum(merkez+boy/2, [r, b])
    kalan = z-a
    y[(kalan < 2).any(1) | (kalan.prod(1) < .25*boy.prod(1)), 0] = -1
    y[:, 1:3], y[:, 3:5] = (a+z)/2, kalan
    y = y[(kalan > 0).all(1)]
    if isik is not None:
        parca = renk(parca, isik)
        if np.random.rand() < .5:
            e = y[:, :5].copy()
            e[:, 1:3] -= [l, u]
            e[:, 1:] /= [r-l, b-u, r-l, b-u]
            bulanik_ornek(parca, e)
    tuval[u:b, l:r] = parca
    return y, (b-u, r-l)


def etiket(yol):
    return np.array(yol.read_text().split(), np.float32).reshape(-1, 5)


class Ornekleyici(WeightedRandomSampler):
    # Önceden yüklenen partiler de kendi adımının ayarını alır.
    def __iter__(self):
        for j, i in enumerate(super().__iter__()):
            yield i, self.tohum+j, j >= self.sinir, self.bitis


class Veri(Dataset):
    def __init__(self, kok, mozaik=.3, yalanci=.7, titret=.8):
        self.mozaik, self.titret = mozaik, titret
        self.satir, self.agirlik = [], []
        p = kok / "yalanci.json"
        ek = oku(p) if p.exists() else {}
        for r in oku(kok / "manifest.json"):
            if r["split"] != "train":
                continue
            ad, isik = r["ad"], r["isik"]
            y = etiket(kok / f"train/etiketler/{ad}.txt")
            q = ek.get(ad, {})
            e = [[*k, 1] for k in y]
            if yalanci:
                e += [[*k[:5], yalanci] for k in q.get("etiket", [])]
            e += [[-1, *k[1:], 0] for k in r["grup"]]
            e += [[-1, *k, 0] for k in q.get("yoksay", [])]
            e = np.asarray(e, np.float32).reshape(-1, 6)
            self.satir.append((kok / f"train/goruntuler/{ad}.jpg", e, isik))
            self.agirlik.append((1.5 if isik else 1)*(2 if (e[:, 0] == 1).any() else 1))

    def __len__(self):
        return len(self.satir)

    def __getitem__(self, i):
        son = False
        if isinstance(i, tuple):
            i, tohum, son, bitis = i
            np.random.seed(tohum % 2**32)
            cv2.setRNGSeed(tohum % 2**31)
            son = son or time.monotonic() >= bitis
        mozaik = not son and np.random.rand() < self.mozaik
        indis = [i]
        if mozaik:
            indis.extend(np.random.randint(len(self), size=3))
            cx, cy = np.random.randint(B//4, 3*B//4, 2)
        tuval = np.full((B, B, 3), 114, np.uint8)
        tum = []
        for j, n in enumerate(indis):
            yol, y, isik = self.satir[n]
            s = np.random.uniform(.5, 1.5) if mozaik else (
                np.random.uniform(.6, 1.4) if np.random.rand() < self.titret else 1)
            im = jpeg(yol, round(B*s))
            h, w = im.shape[:2]
            if mozaik:
                x, t = (cx-w if j%2 == 0 else cx), (cy-h if j < 2 else cy)
            else:
                x, t = (-np.random.randint(max(1, a-B+1)) for a in (w, h))
            e, hw = yerlestir(tuval, im, y, x, t, np.random.rand() < .5, isik)
            tum.append(e)
        return goruntu(tuval, (B, B) if mozaik else hw, np.concatenate(tum))


def goruntu(im, hw, y):
    x = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
    return x, torch.tensor(hw), y


def doldur(yol, boy):
    im = cv2.imread(str(yol))
    h, w = im.shape[:2]
    s = boy/max(w, h)
    w, h = max(1, round(w*s)), max(1, round(h*s))
    x = np.full((boy, boy, 3), 114, np.uint8)
    x[:h, :w] = cv2.resize(im, (w, h))
    return x, (h, w)


class Dogrulama(Dataset):
    def __init__(self, kok):
        self.yollar = sorted((kok / "goruntuler").glob("*"))

    def __len__(self):
        return len(self.yollar)

    def __getitem__(self, i):
        yol = self.yollar[i]
        x, (h, w) = doldur(yol, B)
        y = etiket(yol.parent.parent / "etiketler" / (yol.stem+".txt"))
        y[:, 1:] *= [w, h, w, h]
        return goruntu(x, (h, w), y)


def ac(ciktilar):
    grid, ham = [], []
    for p, s in zip(ciktilar, ADIM):
        h, w = p.shape[-2:]
        y, x = torch.meshgrid(torch.arange(h, device=p.device), torch.arange(w, device=p.device), indexing="ij")
        grid.append(torch.stack((x, y, torch.full_like(x, s)), -1).reshape(-1, 3))
        ham.append(p.float().flatten(2).transpose(1, 2))
    v, g = torch.cat(ham, 1), torch.cat(grid).float()
    kutu = torch.cat((v[..., :2]+g[:, :2], v[..., 2:4].exp()), -1)*g[:, 2:]
    return v, kutu, g


def iou(a, b):
    x, w = a.split(2, -1)
    y, h = b.split(2, -1)
    ortak = (torch.minimum(x+w/2, y+h/2)-torch.maximum(x-w/2, y-h/2)).clamp_min(0).prod(-1)
    return ortak/(w.prod(-1)+h.prod(-1)-ortak).clamp_min(1e-8)


@torch.no_grad()
def simota(v, kutu, g, y):
    hedef = y[:, None, 1:5]
    s = g[:, 2:]
    fark = ((g[:, :2]+.5)*s-hedef[..., :2]).abs()
    ic = (fark < hedef[..., 2:]/2).all(-1)
    yakin = (fark < 2.5*s).all(-1)
    aday, = torch.where((ic | yakin).any(0))
    if len(aday) < len(y):
        aday = torch.arange(len(g), device=v.device)
    benzer = iou(hedef, kutu[aday])
    p = v[aday, 4:].sigmoid()
    p = (p[:, :1]*p[:, 1:]).sqrt()
    # İki sınıf için BCE maliyetini her adayda bir kez hesapla.
    maliyet = F.binary_cross_entropy(p, torch.ones_like(p), reduction="none")
    maliyet += F.binary_cross_entropy(p, torch.zeros_like(p), reduction="none").flip(1)
    maliyet = maliyet.T[y[:, 0].long()] - 3*(benzer+1e-8).log()
    maliyet += 1e5*(~(ic & yakin)[:, aday])
    n = min(10, len(aday))
    k = benzer.topk(n).values.sum(1).long().clamp_min(1)
    sec = maliyet.topk(n, largest=False).indices
    es = torch.zeros_like(maliyet, dtype=torch.bool)
    es.scatter_(1, sec, torch.arange(n, device=v.device) < k[:, None])
    deger, sahip = maliyet.masked_fill(~es, torch.inf).min(0)
    dolu = deger.isfinite()
    # Çakışmada açıkta kalan nesneye en ucuz boş hücreyi ver.
    es &= sahip == torch.arange(len(y), device=v.device)[:, None]
    eksik, = torch.where(~es.any(1))
    if len(eksik):
        # Boş hücre kalmazsa çoklu eşleşmelerden birini al, sonuncuyu koru.
        koru = (es & (es.int().cumsum(1) == 1)).any(0)
        for j in eksik.unbind():
            a = (maliyet[j]+dolu*1e6).masked_fill(koru, torch.inf).argmin()
            sahip[a], dolu[a], koru[a] = j, True, True
    secili, = torch.where(dolu)
    return aday[secili], sahip[secili]


def kayip(ciktilar, etiketler, l1=False):
    v, kutu, g = ac(ciktilar)
    obj = torch.zeros_like(v[..., 4])
    agirlik = torch.ones_like(obj)
    eslesen = []
    for i, e in enumerate(etiketler):
        gercek = e[:, 0] >= 0
        if not gercek.all():
            z = torch.as_tensor(e[~gercek, 1:5], device=v.device)[:, None]
            a = kutu[i].detach()
            ic = ((a[:, :2]-z[..., :2]).abs() <= z[..., 2:]/2).all(-1)
            agirlik[i].masked_fill_((ic | (iou(z, a) > .5)).any(0), 0)
        if not gercek.any():
            continue
        y = torch.as_tensor(e[gercek], device=v.device)
        a, j = simota(v[i], kutu[i], g, y)
        eslesen.append((torch.full_like(a, i), a, y[j]))
    # Tüm pozitifler için tek geri yayılım grafiği.
    toplam, adet = 0, 0
    if eslesen:
        i, a, y = (torch.cat(q) for q in zip(*eslesen))
        adet = len(a)
        c, hedef, w = y[:, 0], y[:, 1:5], y[:, 5]
        obj[i, a], agirlik[i, a] = 1., w
        benzer = iou(kutu[i, a], hedef)
        t = (c[:, None] == torch.arange(2, device=v.device))*benzer.detach()[:, None]
        cls = F.binary_cross_entropy_with_logits(v[i, a, 5:], t, reduction="none").sum(1)
        hata = cls + 5*(1-benzer.square())
        if l1:
            q = hedef/g[a, 2:]
            t = torch.cat((q[:, :2]-g[a, :2], q[:, 2:].log()), 1)
            hata = hata + (v[i, a, :4]-t).abs().sum(1)
        toplam = (hata*w).sum()
    nesne = F.binary_cross_entropy_with_logits(v[..., 4], obj, reduction="none")
    return (toplam+(nesne*agirlik).sum())/max(1, adet)


def ayarla(ag, isinma):
    ag.train(not isinma).requires_grad_(not isinma)
    ag.head.cls_preds.requires_grad_(True)


def eniyileyici(ag, a):
    gruplar = {}
    for ad, p in ag.named_parameters():
        i = 0 if ad.startswith("backbone.backbone.") else 2 if ad.startswith("head.cls_preds.") else 1
        gruplar.setdefault((i, p.ndim == 4), []).append(p)
    hiz = a.lr or ((.00005, .00025, .001) if a.opt == "sgd" else (.000005, .000025, .0001))
    g = [dict(params=p, lr=hiz[i], temel=hiz[i], weight_decay=.0005 if wd else 0.)
         for (i, wd), p in gruplar.items()]
    if a.opt == "sgd":
        return torch.optim.SGD(g, momentum=.9, nesterov=True)
    return torch.optim.AdamW(g)


@torch.no_grad()
def guncelle(ema, ag, adim, bozunma=.9998):
    agirlik = 1-bozunma*(1-math.exp(-adim/2000))
    a, b = [], []
    for x, y in zip(ema.state_dict().values(), ag.state_dict().values()):
        if x.is_floating_point():
            a.append(x)
            b.append(y)
        else:
            x.copy_(y)
    torch._foreach_lerp_(a, b, agirlik)


def isci_baslat(i):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(torch.initial_seed() % 2**31)


def yukleyiciler(a, amp):
    veri = Veri(a.kok, a.mozaik, a.yalanci)
    ornek = Ornekleyici(veri.agirlik, a.ornek or len(veri), generator=torch.Generator())
    ayar = dict(batch_size=a.parti, collate_fn=topla, num_workers=a.isci,
                persistent_workers=a.isci > 0, worker_init_fn=isci_baslat, pin_memory=amp)
    yukle = DataLoader(veri, sampler=ornek, **ayar)
    val = DataLoader(Dogrulama(a.val or a.kok/"val"), **ayar)
    return ornek, yukle, val


def donem_baslat(a, d, ornek, parti_sayisi, basla, sure):
    tohumla(a.tohum+d)
    ornek.generator.manual_seed(a.tohum+d)
    ornek.tohum = a.tohum+d*len(ornek)
    ornek.sinir = math.ceil(((1-a.son)*a.donem-d)*parti_sayisi)*a.parti
    ornek.bitis = basla+sure*(1-a.son) if a.dakika else math.inf


def egit(a):
    tohumla(a.tohum)
    cv2.setRNGSeed(a.tohum)
    amp = torch.cuda.is_available()
    cihaz = "cuda" if amp else "cpu"
    ornek, yukle, val = yukleyiciler(a, amp)
    ag = kur(a.ti).to(cihaz)
    ema = deepcopy(ag).eval().requires_grad_(False)
    kazanc = None
    if a.kazanc:
        kazanc = Kazanc()
        kazanc.load_state_dict(torch.load(a.kazanc, map_location="cpu", weights_only=True)["kazanc"])
        kazanc.to(cihaz).eval().requires_grad_(False)
    opt = eniyileyici(ag, a)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ilk, adim, gecen, en = 0, 0, 0., -math.inf
    if a.devam:
        d = torch.load("son.pt", map_location="cpu", weights_only=True)
        if d["yontem"] != a.opt or d["kazanc"] != str(a.kazanc):
            raise ValueError("Devam için aynı --opt ve --kazanc gerekli")
        for k, m in zip(("model", "ema", "opt", "scaler"), (ag, ema, opt, scaler)):
            m.load_state_dict(d[k])
        ilk, adim, gecen, en = d["epoch"], d["adim"], d["gecen"], d["best"]
        del d

    def olc(donem, hata):
        nonlocal en
        ham = olcum(ema, None, val, cihaz)
        iyi = olcum(ema, kazanc, val, cihaz) if kazanc else None
        def yaz(r):
            return "/".join(f"{r[k]['AP50']:.4f}" for k in ("Insan", "Arac", "mAP50"))
        print(f"Dönem {donem} kayıp {hata} Insan/Arac/mAP50 ham {yaz(ham)} "
              f"iyileştirilmiş {yaz(iyi) if iyi else '-'}", flush=True)
        puan = (iyi or ham)["mAP50"]["AP50"]
        if puan > en:
            en = puan
            kaydet(Path("en_iyi.pt"), dict(ema=ema.state_dict(), epoch=donem, best=en))

    basla = time.monotonic()-gecen
    olc(ilk, "-")
    sure = a.dakika*60 if a.dakika else math.inf
    def ilerle(f):
        return min(1., max(f/a.donem, (time.monotonic()-basla)/sure))

    ayarla(ag, adim < a.isinma)
    for d in range(ilk, a.donem):
        if ilerle(d) >= 1:
            break
        donem_baslat(a, d, ornek, len(yukle), basla, sure)
        toplam = torch.zeros((), device=cihaz)
        adet = 0
        for i, (x, hw, y) in enumerate(yukle):
            f = ilerle(d+i/len(yukle))
            if f >= 1:
                break
            son = f >= 1-a.son
            if adim == a.isinma:
                ayarla(ag, False)
            carpan = .05+.95*math.cos(math.pi*f/2)**2
            for grup in opt.param_groups:
                grup["lr"] = grup["temel"]*carpan
            x = x.to(cihaz, non_blocking=True).float()/255
            opt.zero_grad(set_to_none=True)
            with torch.autocast(cihaz, enabled=amp):
                if kazanc:
                    with torch.no_grad():
                        sec = torch.rand(len(x)) < .5
                        if sec.any():
                            x[sec] = iyilestir(kazanc, x[sec], sinir(hw[sec].to(cihaz)))[0]
                p = ag(x)
            hata = kayip(p, y, son and a.l1)
            scaler.scale(hata).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(ag.parameters(), 10.)
            once = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= once:
                adim += 1
                guncelle(ema, ag, adim)
            toplam += hata.detach()
            adet += 1
        if not adet:
            break
        ort = toplam.item()/adet
        if not math.isfinite(ort):
            raise ValueError("Sonlu olmayan kayıp")
        olc(d+1, f"{ort:.4f}")
        kaydet(Path("son.pt"), dict(model=ag.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
               scaler=scaler.state_dict(), epoch=d+1, best=en, adim=adim, gecen=time.monotonic()-basla,
               yontem=a.opt, kazanc=str(a.kazanc)))


def secenekler(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kok", type=Path)
    p.add_argument("--val", type=Path)
    p.add_argument("--ti", type=Path, default=Path(DOSYA))
    p.add_argument("--kazanc", type=Path)
    p.add_argument("--opt", choices=("sgd", "adamw"), default="sgd")
    p.add_argument("--lr", nargs=3, type=float, metavar=("OMURGA", "BOYUN_BASLIK", "SINIF"))
    p.add_argument("--devam", action="store_true")
    p.add_argument("--l1", action="store_true")
    for ad, v in dict(parti=32, isci=12, donem=15, ornek=0, isinma=300, tohum=67,
                      dakika=0., son=.3, mozaik=.3, yalanci=.7).items():
        p.add_argument("--"+ad, type=type(v), default=v)
    a = p.parse_args(argv)
    if min(a.parti, a.donem) < 1 or min(a.dakika, a.isci, a.isinma, a.ornek) < 0:
        p.error("Parti ve dönem pozitif, diğer sayılar negatif olmayan değerler olmalı")
    if not all(0 <= q <= 1 for q in (a.son, a.mozaik, a.yalanci)):
        p.error("Oranlar 0 ile 1 arasında olmalı")
    return a


if __name__ == "__main__":
    egit(secenekler())
