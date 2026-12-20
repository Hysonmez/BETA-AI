"""Ham algılama, gözetimsiz kazanç ve ortak ince ayar."""
from copy import deepcopy
import math
import random
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from modeller import Algilayici, Kazanc, aktar
from ortak import ADIM, Veri, sinir, iyilestir, topla
from degerlendir_ablasyon import olcum
from veri_hazirla import yaz


def tohumla(n):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def karart(x, maske):
    boy = (len(x), 1, 1, 1)
    poz = torch.rand(boy, device=x.device)*.8+.16
    isik = x.pow(2.2)*poz
    gurultu = torch.randn_like(x)*(.001+.012*isik.sqrt())
    y = (isik+gurultu).clamp(0, 1).pow(1/2.2)
    return torch.where(maske & (torch.rand(boy, device=x.device) < .4), y, x)


def isik_kaybi(x, y, g, maske):
    m = maske.float()
    def ort(z, agirlik):
        return (z*agirlik).sum()/agirlik.expand_as(z).sum().clamp_min(1)

    def yerel(z):
        return F.avg_pool2d(z.mean(1, True)*m, 16)/alan.clamp_min(.001)

    alan = F.avg_pool2d(m, 16)
    a, b = yerel(x), yerel(y)
    poz = ort((b-a.clamp(min=.42)).square(), alan)
    renk = ort((g-g.mean(1, True)).abs(), m)
    duz = yapisal = 0
    for d in (2, 3):
        duz += ort(g.diff(dim=d).abs(), m.narrow(d, 1, 639))
        yapisal += ort((b-a).diff(dim=d).abs(), alan.narrow(d, 1, 39))
    return 8*poz + .1*renk + .5*duz + yapisal + ort(F.relu(x*g-1), m)


def hedefler(etiket):
    # Ölçeğe göre tek seviye, merkez ve en yakın iki komşu hücre.
    hedef = [np.zeros((len(etiket), 640//s, 640//s, 7), np.float32) for s in ADIM]
    for i, satir in enumerate(etiket):
        for c, x, y, w, h in satir:
            if c >= 0:
                continue
            for s, kat in zip(ADIM, hedef):
                l, t = max(0, math.floor((x-w/2)/s)), max(0, math.floor((y-h/2)/s))
                r, b = math.ceil((x+w/2)/s), math.ceil((y+h/2)/s)
                kat[i, t:b, l:r, 4] = -1
        for c, x, y, w, h in sorted(satir, key=lambda r: -r[3]*r[4]):
            if c < 0:
                continue
            boy = math.sqrt(w*h)
            j = 0 if boy < 64 else 1 if boy < 160 else 2
            s = ADIM[j]
            a, b = x/s, y/s
            u, v = int(a), int(b)
            for l, t in ((u, v), (u+(1 if a-u > .5 else -1), v),
                         (u, v+(1 if b-v > .5 else -1))):
                if 0 <= l < 640//s and 0 <= t < 640//s:
                    hedef[j][i, t, l] = [a-l, b-t, w/s, h/s, 1,
                                         c == 0, c == 1]
    return [torch.from_numpy(a) for a in hedef]


def egitim_grubu(grup):
    x, hw, y = topla(grup)
    return x, hw, hedefler(y)


def algi_kaybi(cikti, hedef):
    p = torch.cat([z.flatten(2) for z in cikti], 2).transpose(1, 2).float()
    y = torch.cat([z.flatten(1, 2) for z in hedef], 1)
    gecerli = y[..., 4] >= 0
    o = y[..., 4].clamp_min(0)
    nesne = F.binary_cross_entropy_with_logits(p[..., 4], o, reduction="none")
    nesne = (nesne * gecerli * (o + (1-o)*p[..., 4].sigmoid().square())).sum()
    sec = o.bool()
    p, y = p[sec], y[sec]
    wh = p[:, 2:4].clamp(-8, 8).exp()
    gercek = y[:, 2:4]
    sol = torch.maximum(p[:, :2]-wh/2, y[:, :2]-gercek/2)
    sag = torch.minimum(p[:, :2]+wh/2, y[:, :2]+gercek/2)
    ortak = (sag-sol).relu().prod(1)
    iou = ortak/(wh.prod(1)+gercek.prod(1)-ortak+1e-6)
    konum = F.smooth_l1_loss(p[:, :4], torch.cat((y[:, :2], gercek.log()), 1), reduction="sum")
    tur = F.binary_cross_entropy_with_logits(p[:, 5:], y[:, 5:], reduction="sum")
    return (nesne + 5*(1-iou.square()).sum() + konum + tur)/o.sum().clamp_min(len(o))


@torch.no_grad()
def guncelle(ema, ag, adim):
    katsayi = min(.999, 1-1/(adim+1))
    for a, b in zip(ema.state_dict().values(), ag.state_dict().values()):
        if a.is_floating_point():
            a.lerp_(b, 1-katsayi)
        else:
            a.copy_(b)


def kaydet(yol, durum):
    tmp = yol.with_suffix(".yeni")
    torch.save(durum, tmp)
    tmp.replace(yol)


@torch.inference_mode()
def isik_olc(g, yukle, cihaz):
    toplam = 0
    for x, hw, _ in yukle:
        x = x.to(cihaz).float()/255
        m = sinir(hw.to(cihaz))
        y, k = iyilestir(g, x, m)
        toplam += len(x)*isik_kaybi(x, y, k, m).item()
    return -toplam/len(yukle.dataset)


def egit(kok, cihaz, dakika, duman, parti, isci, tohum):
    tohumla(tohum)
    train = Veri(kok, "train", True)
    # Doğrulamada karelerin dörtte üçü, eğitimde dörtte biri araçlı.
    agirlik = [3. if (y[:, 0] == 1).any() else 1. for _, y in train.satir]
    val = DataLoader(Veri(kok, "val"), batch_size=parti, collate_fn=topla, num_workers=isci)
    amp = cihaz == "cuda"
    son = kok / "son.pt"
    devam = torch.load(son, map_location="cpu", weights_only=True) if son.exists() else {}
    metrik = devam.get("metrik", {"donemler": []})
    ag, g = Algilayici(), Kazanc()
    ilk_agirlik = kok / "baslangic.pt"
    if not devam and ilk_agirlik.exists():
        ag.load_state_dict(torch.load(ilk_agirlik, map_location="cpu", weights_only=True)["algilayici"])
        metrik["baslangic"] = True
    elif not devam and (not duman or (kok / f"{ag.boyut}.pth").exists()):
        metrik["aktarim"] = aktar(ag, kok / f"{ag.boyut}.pth")
    ag.to(cihaz)
    g.to(cihaz)
    for j, asama in enumerate("abc"):
        if j < devam.get("sira", 0):
            continue
        if j == 1 and devam.get("sira") != 1 and (kok / "b.pt").exists():
            continue  # Kazanç ağı önceki koşudan hazır
        basla = time.monotonic()
        sure = dakika*60*(.52, .16, .32)[j]
        azami = 1 if duman else (40, 15, 24)[j]
        if j:
            ag.load_state_dict(torch.load(kok / "a.pt", map_location="cpu", weights_only=True)["algilayici"])
        if j == 2:
            g.load_state_dict(torch.load(kok / "b.pt", map_location="cpu", weights_only=True)["kazanc"])
        ag.requires_grad_(j != 1)
        g.requires_grad_(j != 0)
        ea, eg = deepcopy(ag).eval().requires_grad_(False), deepcopy(g).eval().requires_grad_(False)
        opt = torch.optim.AdamW([{"params": ag.parameters()}, {"params": g.parameters()}],
                                weight_decay=.0005)
        olcek = torch.amp.GradScaler("cuda", enabled=amp)
        ilk, adim, en = 0, 0, -math.inf
        if devam.get("sira") == j:
            for k, model in zip(("ag", "g", "ea", "eg", "opt", "olcek"), (ag, g, ea, eg, opt, olcek)):
                model.load_state_dict(devam[k])
            ilk, adim, en = devam["donem"], devam["adim"], devam["en"]
            if devam["bitti"]:
                continue
            sure = max(0, sure-devam["gecen"])
        onceki_sure = devam["gecen"] if devam.get("sira") == j else 0
        for donem in range(ilk, azami):
            tohumla(tohum+j*1000+donem)
            yukle = DataLoader(train, batch_size=parti, collate_fn=egitim_grubu,
                               sampler=WeightedRandomSampler(agirlik, len(train)),
                               num_workers=isci, pin_memory=amp)
            ag.train(j != 1)
            g.train(j != 0)
            toplam = torch.zeros((), device=cihaz)
            for i, (x, hw, hedef) in enumerate(yukle):
                adim += 1
                # Süre dönem sınırından önce dolarsa da öğrenme hızı sonuna kadar azalsın.
                ilerleme = min(1., max(donem/azami, (time.monotonic()-basla+onceki_sure)/max(sure+onceki_sure, 1)))
                carpan = min(1., .1+adim/150) * (.05+.95*math.cos(ilerleme*math.pi/2)**2)
                for grup, hiz in zip(opt.param_groups, (.0001 if j == 2 else .0003 if "baslangic" in metrik else .0008, .001 if j == 1 else .00008)):
                    grup["lr"] = hiz*carpan
                x = x.to(cihaz).float()/255
                m = sinir(hw.to(cihaz))
                x = karart(x, m)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=amp):
                    y, k = iyilestir(g, x, m) if j else (x, None)
                    p = ag(y) if j != 1 else None
                kayip = isik_kaybi(x, y, k, m) * (1 if j == 1 else .3) if j else 0
                if j != 1:
                    kayip = kayip + algi_kaybi(p, [z.to(cihaz) for z in hedef])
                olcek.scale(kayip).backward()
                olcek.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([*ag.parameters(), *g.parameters()], 10.)
                olcek.step(opt)
                olcek.update()
                if j != 1:
                    guncelle(ea, ag, adim)
                if j:
                    guncelle(eg, g, adim)
                toplam += kayip.detach()
                if i % 100 == 0 or i+1 == len(yukle):
                    print(f"Aşama {asama}, dönem {donem+1}, parti {i+1}/{len(yukle)}, "
                          f"kayıp {toplam.item()/(i+1):.4f}, {time.monotonic()-basla:.0f} sn", flush=True)
                if time.monotonic()-basla >= sure:
                    break
            ap = {} if j == 1 else {k: v["AP50"] for k, v in
                                    olcum(ea, eg if j else None, val, cihaz).items()}
            puan = isik_olc(eg, val, cihaz) if j == 1 else ap["mAP50"]
            kayit = dict(asama=asama, donem=donem+1, adim=adim,
                         kayip=toplam.item()/(i+1), val_puani=puan, **ap)
            print(kayit, flush=True)
            if not math.isfinite(kayit["kayip"]+puan):
                raise ValueError("Sonlu olmayan ölçüm")
            metrik["donemler"].append(kayit)
            if puan > en:
                en = puan
                kaydet(kok / (asama+".pt"), dict(algilayici=ea.state_dict(), kazanc=eg.state_dict()))
            iyi = max((k["val_puani"], k["donem"]) for k in metrik["donemler"] if k["asama"] == asama)[1]
            bitti = donem+1 == azami or donem+1-iyi >= 6 or time.monotonic()-basla >= sure
            kaydet(son, dict(sira=j, donem=donem+1, adim=adim, en=en, bitti=bitti, metrik=metrik,
                             gecen=onceki_sure+time.monotonic()-basla,
                             ag=ag.state_dict(), g=g.state_dict(), ea=ea.state_dict(), eg=eg.state_dict(),
                             opt=opt.state_dict(), olcek=olcek.state_dict()))
            yaz(kok / "metrik.json", metrik)
            if bitti:
                break
