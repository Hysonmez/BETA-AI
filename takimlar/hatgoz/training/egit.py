#!/usr/bin/env python3
"""
HATGOZ egitim dongusu.

Ablasyon icin --augment-yok bayragi var: ayni tohum, ayni bolme,
tek fark augmentasyon.  Iki kosunun IoU'su README'deki tabloyu olusturur.

Ornek:
    python3 egit.py --veri ~/Downloads/SubPipeMini/SubPipeMini/DATA/Segmentation
    python3 egit.py --veri ... --augment-yok --cikti calismalar/augsuz
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from veri import SubPipe, ciftleri_bul, zamansal_bol, toplu_iou, GIRDI, BORU
from augment import SualtiAugment
from model import model_kur


def cihaz_sec():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def dice_kaybi(logit, hedef, sinif=BORU, eps=1.0):
    p = F.softmax(logit, dim=1)[:, sinif]
    h = (hedef == sinif).float()
    kesisim = (p * h).sum(dim=(1, 2))
    toplam = p.sum(dim=(1, 2)) + h.sum(dim=(1, 2))
    return (1.0 - (2.0 * kesisim + eps) / (toplam + eps)).mean()


@torch.no_grad()
def degerlendir(model, yukleyici, cihaz):
    """Yarismanin istedigi gibi TOPLU IoU: toplam kesisim / toplam birlesim."""
    model.eval()
    kesisim = birlesim = 0
    for g, m in yukleyici:
        g, m = g.to(cihaz), m.to(cihaz)
        tahmin = model(g).argmax(dim=1)
        k = ((tahmin == BORU) & (m == BORU)).sum().item()
        b = ((tahmin == BORU) | (m == BORU)).sum().item()
        kesisim += k
        birlesim += b
    return toplu_iou(kesisim, birlesim), kesisim, birlesim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True, help="Segmentation klasoru")
    ap.add_argument("--cikti", default="calismalar/augmentasyonlu")
    ap.add_argument("--epok", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--cikti-adimi", type=int, default=16, choices=(16, 32))
    ap.add_argument("--augment-yok", action="store_true")
    ap.add_argument("--tampon", type=int, default=20)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--isci", type=int, default=4)
    ap.add_argument("--on-egitimsiz", action="store_true",
                    help="ImageNet agirliklarini indirme (cevrimdisi sinama)")
    a = ap.parse_args()

    try:                      # macOS varsayilani 256, cok dusuk
        import resource
        yumusak, sert = resource.getrlimit(resource.RLIMIT_NOFILE)
        if yumusak < 4096:
            resource.setrlimit(resource.RLIMIT_NOFILE, (min(4096, sert), sert))
    except Exception:
        pass

    torch.manual_seed(a.tohum)
    np.random.seed(a.tohum)
    os.makedirs(a.cikti, exist_ok=True)
    cihaz = cihaz_sec()

    ciftler = ciftleri_bul(a.veri)
    if not ciftler:
        raise SystemExit(f"veri bulunamadi: {a.veri}")
    b = zamansal_bol(ciftler, tampon=a.tampon)
    print(f"cihaz: {cihaz}   toplam kare: {len(ciftler)}")
    print(f"egitim {len(b['egitim'])}   dogrulama {len(b['dogrulama'])}   "
          f"test {len(b['test'])}   tampona atilan {b['atilan']}")
    print(f"augmentasyon: {'KAPALI' if a.augment_yok else 'acik'}\n")

    aug = None if a.augment_yok else SualtiAugment(tohum=a.tohum)
    # persistent_workers: isciler her epokta yeniden kurulmasin.  Yoksa
    # macOS'te acik dosya tanimlayicilari birikiyor ve 20-30 epok sonra
    # "Too many open files" ile cokuyor.
    kalici = a.isci > 0
    tr = DataLoader(SubPipe(b["egitim"], aug), batch_size=a.batch, shuffle=True,
                    num_workers=a.isci, drop_last=True,
                    persistent_workers=kalici)
    va = DataLoader(SubPipe(b["dogrulama"], None), batch_size=a.batch,
                    shuffle=False, num_workers=a.isci,
                    persistent_workers=kalici)

    model = model_kur(2, a.cikti_adimi,
                      on_egitimli=not a.on_egitimsiz).to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epok)
    ce = nn.CrossEntropyLoss()

    en_iyi, gecmis = -1.0, []
    for epok in range(1, a.epok + 1):
        model.train()
        t0, toplam, adim = time.time(), 0.0, 0
        for g, m in tr:
            g, m = g.to(cihaz), m.to(cihaz)
            logit = model(g)
            kayip = ce(logit, m) + dice_kaybi(logit, m)
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            toplam += kayip.item()
            adim += 1
        plan.step()

        iou, _, _ = degerlendir(model, va, cihaz) if len(va) else (float("nan"), 0, 0)
        gecmis.append({"epok": epok, "kayip": toplam / max(adim, 1), "val_iou": iou})
        print(f"epok {epok:3d}/{a.epok}  kayip {toplam / max(adim,1):.4f}  "
              f"val IoU {iou:.4f}  {time.time() - t0:.1f} sn")

        if iou > en_iyi:
            en_iyi = iou
            torch.save({"model": model.state_dict(),
                        "cikti_adimi": a.cikti_adimi,
                        "val_iou": iou, "epok": epok},
                       os.path.join(a.cikti, "en_iyi.pt"))

    with open(os.path.join(a.cikti, "gecmis.json"), "w") as f:
        json.dump({"en_iyi_val_iou": en_iyi,
                   "augmentasyon": not a.augment_yok,
                   "bolme": {k: len(v) for k, v in b.items() if k != "atilan"},
                   "gecmis": gecmis}, f, indent=2)
    print(f"\nen iyi dogrulama IoU: {en_iyi:.4f}")
    print(f"agirliklar: {a.cikti}/en_iyi.pt")


if __name__ == "__main__":
    main()
