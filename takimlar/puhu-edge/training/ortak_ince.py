"""egit.py ile önceden eğitilen kazanç ağını (--kazanc b.pt) ve en_iyi.pt algılayıcısını birlikte günceller."""
import argparse
from copy import deepcopy
import math
from pathlib import Path
import time

import torch
from torch import nn

import ince_ayar as I
from ti_modeli import Algilayici
from degerlendir_ablasyon import bastir, coz, rapor
from egit import isik_kaybi


def karart(x, maske, isik=None, uretec=None):
    egitim = isik is None
    if egitim:
        isik = x.new_empty(len(x), 1, 1, 1).uniform_(math.log(.04), math.log(.5)).exp_()
    l = x.pow(2.2)*isik
    # Ölçümde sabit ve sinyale bağlı gürültü genliklerini topla.
    std = (.002**2 + .012**2*l).sqrt() if egitim else .002 + .012*l.sqrt()
    z = torch.randn(l.shape, device=x.device, generator=uretec)
    y = (l + z*std).clamp_(0, 1).pow_(1/2.2).mul_(255).round_()/255
    return torch.where(maske, y, x)


def ortak_kayip(ag, g, x, m, y, sec, a, l1=False):
    ek = 0.
    if len(sec):
        ham, s = x[sec], m[sec]
        iyi, k = I.iyilestir(g, ham, s)
        if a.alfa:
            ek = a.alfa*isik_kaybi(ham, iyi, k, s)
        if a.ceza:
            ek = ek + a.ceza*((k-a.tavan).relu()*s).sum()/(3*s.sum().clamp_min(1))
        x = x.index_copy(0, sec, iyi)
    with torch.autocast("cuda", enabled=x.is_cuda):
        p = ag(x)
    return I.kayip(p, y, l1) + ek


@torch.inference_mode()
def dogrula(ag, g, val, cihaz):
    scores = {}
    for isik in (1., .25, .0625):
        uretec = torch.Generator(device=cihaz).manual_seed(1)
        sonuc = {"ham": [], "iyi": []}
        toplam = torch.zeros(3, device=cihaz, dtype=torch.float64)
        for x, hw, y in val:
            x = x.to(cihaz).float()/255
            m = I.sinir(hw.to(cihaz))
            if isik < 1:
                x = karart(x, m, isik, uretec)
            iyi, _ = I.iyilestir(g, x, m)
            toplam += torch.stack(((x*m).sum(), (iyi*m).sum(), 3*m.sum()))
            for ad, z in (("ham", x), ("iyi", iyi)):
                sonuc[ad].extend((e, bastir(t, b)) for t, b, e in zip(coz(ag(z)), hw.numpy(), y))
        satir = scores[isik] = {}
        for ad, parlaklik in zip(sonuc, (toplam[:2]/toplam[2]).tolist()):
            ap = {k: v["AP50"] for k, v in rapor(sonuc[ad]).items()}
            satir[ad] = dict(ap, parlaklik=parlaklik)
            print(f"Işık {isik:g} {ad} Insan/Arac/mAP50 "
                  f"{ap['Insan']:.4f}/{ap['Arac']:.4f}/{ap['mAP50']:.4f} parlaklık {parlaklik:.4f}", flush=True)
    return scores


def oku(yol):
    return torch.load(yol, map_location="cpu", weights_only=True)


def egit(a):
    I.tohumla(a.tohum)
    amp = torch.cuda.is_available()
    cihaz = "cuda" if amp else "cpu"
    ornek, yukle, val = I.yukleyiciler(a, amp)
    ag, g = Algilayici().to(cihaz), I.Kazanc().to(cihaz)
    if not a.devam:
        ag.load_state_dict(oku(a.algilayici)["ema"])
        g.load_state_dict(oku(a.kazanc)["kazanc"])
    ag.train(not a.dondur).requires_grad_(not a.dondur)
    ema, eg = (deepcopy(m).eval().requires_grad_(False) for m in (ag, g))
    opt = I.eniyileyici(ag, a)
    og = torch.optim.AdamW([dict(params=g.parameters(), temel=a.lr_kazanc)], lr=a.lr_kazanc)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    durum = dict(model=ag, g=g, ema=ema, kazanc=eg, opt=opt, og=og, scaler=scaler)
    ilk, adim, gecen, en = 0, 0, 0., -math.inf
    son = Path("son_ortak.pt")
    if a.devam:
        kayit = oku(son)
        if kayit["dondur"] != a.dondur:
            raise ValueError("Devam için aynı --dondur ayarı gerekli")
        for k, m in durum.items():
            m.load_state_dict(kayit[k])
        ilk, adim, gecen, en = (kayit[k] for k in ("epoch", "adim", "gecen", "best"))
        del kayit

    def olc(donem, hata):
        nonlocal en
        print(f"Dönem {donem} kayıp {hata}", flush=True)
        scores = dogrula(ema, eg, val, cihaz)
        puan = sum(r["iyi"]["mAP50"] for r in scores.values())/len(scores)
        if puan > en:
            en = puan
            I.kaydet(Path("en_iyi_ortak.pt"), dict(ema=ema.state_dict(), kazanc=eg.state_dict(),
                                                  epoch=donem, best=en, scores=scores))
        return scores

    basla = time.monotonic()-gecen
    sure = a.dakika*60 if a.dakika else math.inf
    olc(ilk, "-")
    for d in range(ilk, a.donem):
        if time.monotonic()-basla >= sure:
            break
        I.donem_baslat(a, d, ornek, len(yukle), basla, sure)
        toplam, adet = torch.zeros((), device=cihaz), 0
        for i, (x, hw, y) in enumerate(yukle):
            f = max((d+i/len(yukle))/a.donem, (time.monotonic()-basla)/sure)
            if f >= 1:
                break
            sec, = torch.where(torch.rand(len(x)) < a.iyilestir)
            etkin = []
            if not a.dondur:
                etkin.append((opt, ema, ag))
            if len(sec):
                etkin.append((og, eg, g))
            carpan = .05+.95*math.cos(math.pi*f/2)**2
            for o, _, _ in etkin:
                o.zero_grad(set_to_none=True)
                for grup in o.param_groups:
                    grup["lr"] = grup["temel"]*carpan
            x = x.to(cihaz, non_blocking=True).float()/255
            m = I.sinir(hw.to(cihaz))
            karanlik, = torch.where(torch.rand(len(x)) < a.karanlik)
            if len(karanlik):
                x[karanlik] = karart(x[karanlik], m[karanlik])
            hata = ortak_kayip(ag, g, x, m, y, sec.to(cihaz), a, a.l1 and f >= 1-a.son)
            toplam += hata.detach()
            adet += 1
            if not etkin:
                continue
            scaler.scale(hata).backward()
            for o, _, model in etkin:
                scaler.unscale_(o)
                nn.utils.clip_grad_norm_(model.parameters(), 10.)
                scaler.step(o)
            once = scaler.get_scale()
            scaler.update()
            if scaler.get_scale() >= once:
                adim += 1
                for _, ort, model in etkin:
                    I.guncelle(ort, model, adim)
        if not adet:
            break
        ort = toplam.item()/adet
        if not math.isfinite(ort):
            raise ValueError("Sonlu olmayan kayıp")
        scores = olc(d+1, f"{ort:.4f}")
        I.kaydet(son, dict(epoch=d+1, best=en, adim=adim, gecen=time.monotonic()-basla,
                           dondur=a.dondur, scores=scores, **{k: m.state_dict() for k, m in durum.items()}))


def secenekler(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kok", type=Path)
    p.add_argument("--val", type=Path)
    p.add_argument("--algilayici", type=Path, default=Path("en_iyi.pt"))
    p.add_argument("--kazanc", type=Path)
    p.add_argument("--lr", nargs=3, type=float, metavar=("OMURGA", "BOYUN_BASLIK", "SINIF"))
    p.set_defaults(opt="sgd")
    for ad in ("devam", "dondur", "l1"):
        p.add_argument("--"+ad, action="store_true")
    for ad, v in dict(parti=32, isci=12, donem=15, ornek=0, tohum=67, dakika=0., son=.3,
                      mozaik=.3, yalanci=.7, karanlik=.35, iyilestir=.75, alfa=.2,
                      tavan=3.5, ceza=.05, lr_kazanc=1e-4).items():
        p.add_argument("--"+ad.replace("_", "-"), type=type(v), default=v)
    a = p.parse_args(argv)
    if not a.devam and not a.kazanc:
        p.error("Başlangıç için --kazanc gerekli")
    if min(a.parti, a.donem) < 1 or min(a.dakika, a.isci, a.ornek, a.alfa, a.ceza,
                                       a.tavan, a.lr_kazanc, *(a.lr or [])) < 0:
        p.error("Parti ve dönem pozitif, diğer değerler negatif olmayan sayılar olmalı")
    if not all(0 <= q <= 1 for q in (a.son, a.mozaik, a.yalanci, a.karanlik, a.iyilestir)):
        p.error("Oranlar 0 ile 1 arasında olmalı")
    if a.dondur and not a.iyilestir:
        p.error("Donmuş algılayıcı ile iyileştirme oranı sıfır olamaz")
    return a


if __name__ == "__main__":
    egit(secenekler())
