"""Modeli eğitir. En iyi model: cikti/en_iyi.pt
Yarıda kalırsa: python 3_egit.py --devam"""
import argparse, random, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from model import UNet
from ortak import BOS, GENISLIK as W, SINIFLAR, YUKSEKLIK as H, karisiklik, metrikler, oku, on_isle


class Veri(Dataset):
    def __init__(self, kok, egitim, tekrar=1):
        self.g = sorted((Path(kok) / "goruntuler").glob("*.png")) * tekrar
        self.egitim = egitim
        if not self.g:
            sys.exit(f"{kok} boş. Önce 2_hazirla.py çalıştırın.")

    def __len__(self):
        return len(self.g)

    def __getitem__(self, i):
        yol = self.g[i]
        g = oku(yol)
        m = oku(yol.parent.parent / "maskeler" / yol.name, cv2.IMREAD_UNCHANGED)
        if self.egitim:
            o = random.uniform(0.5, 1.0)  # 1.0 = tüm kare, küçükse yakınlaştırma
            h, w = int(g.shape[0] * o), int(g.shape[1] * o)
            y, x = random.randint(0, g.shape[0] - h), random.randint(0, g.shape[1] - w)
            g, m = g[y:y+h, x:x+w], m[y:y+h, x:x+w]
            if random.random() < 0.5:
                g, m = g[:, ::-1], m[:, ::-1]
            g = cv2.convertScaleAbs(np.ascontiguousarray(g), alpha=random.uniform(0.7, 1.3), beta=random.uniform(-25, 25))
            if random.random() < 0.2:
                g = cv2.GaussianBlur(g, (5, 5), 0)
        m = cv2.resize(np.ascontiguousarray(m), (W, H), interpolation=cv2.INTER_NEAREST)
        return torch.from_numpy(on_isle(g)[0]), torch.from_numpy(m.astype(np.int64))


def kayip(c, m, agirlik):
    ce = F.cross_entropy(c, m, weight=agirlik, ignore_index=BOS)
    gecerli = (m != BOS).unsqueeze(1)
    p = c.float().softmax(1) * gecerli
    t = F.one_hot(m.clamp(max=len(SINIFLAR) - 1), len(SINIFLAR)).permute(0, 3, 1, 2) * gecerli
    dice = 1 - (2 * (p * t).sum((0, 2, 3)) + 1) / ((p + t).sum((0, 2, 3)) + 1)
    return ce + dice.mean()


@torch.no_grad()
def olc(model, yukleyici, cihaz):
    model.eval()
    k = 0
    for x, m in yukleyici:
        k = k + karisiklik(m.numpy(), model(x.to(cihaz)).argmax(1).cpu().numpy())
    return metrikler(k)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--veri", default="veri/hazir")
    a.add_argument("--cikti", default="cikti")
    a.add_argument("--epok", type=int, default=60)
    a.add_argument("--yigin", type=int, default=8, help="bellek yetmezse 4 yapın")
    a.add_argument("--isci", type=int, default=4)
    a.add_argument("--tekrar", type=int, default=4, help="bir epokta her görüntü kaç kez kullanılır")
    a.add_argument("--devam", action="store_true")
    a.add_argument("--sifirdan", action="store_true", help="ImageNet ağırlıklarını kullanma")
    a.add_argument("--cpu", action="store_true")
    a = a.parse_args()
    if not a.cpu and not torch.cuda.is_available():
        sys.exit("Ekran kartı görünmüyor. Önce 0_kontrol.py çalıştırın.")
    cihaz = "cpu" if a.cpu else "cuda"
    cikti = Path(a.cikti); cikti.mkdir(exist_ok=True, parents=True)
    ey = DataLoader(Veri(Path(a.veri) / "egitim", True, a.tekrar), a.yigin, shuffle=True, num_workers=a.isci,
                    drop_last=True, pin_memory=not a.cpu, persistent_workers=a.isci > 0)
    dy = DataLoader(Veri(Path(a.veri) / "dogrulama", False), 4)

    # Az görülen sınıflara (insan, araç) daha fazla ağırlık
    say = np.zeros(len(SINIFLAR))
    for y in (Path(a.veri) / "egitim" / "maskeler").glob("*.png"):
        say += np.bincount(oku(y, cv2.IMREAD_UNCHANGED).ravel(), minlength=256)[:len(SINIFLAR)]
    ag = 1 / np.sqrt(say / say.sum() + 1e-3)
    ag = torch.tensor(ag / ag.mean(), dtype=torch.float32, device=cihaz)

    model = UNet(on_egitimli=not (a.sifirdan or a.devam)).to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.epok * len(ey), pct_start=0.1)
    olcek = torch.amp.GradScaler(cihaz, enabled=not a.cpu)
    bas, en_iyi = 0, -1.0
    if a.devam:
        d = torch.load(cikti / "son.pt", map_location=cihaz)
        if d["epok_toplam"] != a.epok or d["adim"] != len(ey):
            sys.exit("--devam için --epok, --yigin ve --tekrar ilk çalıştırmayla aynı olmalı.")
        model.load_state_dict(d["model"]); opt.load_state_dict(d["opt"]); plan.load_state_dict(d["plan"])
        olcek.load_state_dict(d["olcek"]); bas, en_iyi = d["epok"], d["en_iyi"]

    for e in range(bas, a.epok):
        model.train(); t0 = time.time(); top = 0.0
        for x, m in ey:
            x, m = x.to(cihaz, non_blocking=True), m.to(cihaz, non_blocking=True)
            with torch.autocast(cihaz, enabled=not a.cpu):
                c = model(x)
            l = kayip(c.float(), m, ag)
            opt.zero_grad(set_to_none=True)
            olcek.scale(l).backward(); olcek.step(opt); olcek.update(); plan.step()
            top += l.item()
        miou, iou, yanlis = olc(model, dy, cihaz)
        isaret = ""
        if miou > en_iyi:
            en_iyi, isaret = miou, "  <- en iyi, kaydedildi"
            torch.save(model.state_dict(), cikti / "en_iyi.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), olcek=olcek.state_dict(),
                        epok=e + 1, en_iyi=en_iyi, epok_toplam=a.epok, adim=len(ey)), cikti / "son.pt")
        print(f"epok {e+1}/{a.epok}  kayıp {top/len(ey):.3f}  mIoU {miou:.3f}  yanlış güvenli %{100*yanlis:.1f}  "
              f"{time.time()-t0:.0f} sn{isaret}", flush=True)
    print(f"Bitti. En iyi doğrulama mIoU: {en_iyi:.3f}")


if __name__ == "__main__":
    main()
