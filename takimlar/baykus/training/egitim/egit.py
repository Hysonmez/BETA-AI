"""YOLOX-nano-lite drone dedektörünü Mac GPU'sunda (MPS) eğitir.

YOLOX'un kendi Trainer'ı CUDA'ya bağlı olduğundan sade bir döngü: YOLOX'un veri artırma
(mosaic, HSV, çevirme) ve kayıp fonksiyonu aynen kullanılır.

Kullanım:
  .venv/bin/python egitim/egit.py --veri veri/fred_coco --cikti egitim/cikti/deneme1 --epoch 40
  (--sinir 2000 ile hızlı deneme, --devam ile kaldığı yerden)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import onnx_disa_aktar, model_agirliktan, yolox_lite, yolox_nano_lite  # noqa: E402

from yolox.data import COCODataset, MosaicDetection, TrainTransform, ValTransform  # noqa: E402
from yolox.data.datasets.datasets_wrapper import ConcatDataset  # noqa: E402
from yolox.utils import postprocess  # noqa: E402

ON_EGITIM_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/{ad}"  # Apache-2.0


def on_egitim_yukle(model: nn.Module, yol: Path) -> tuple[int, int]:
    """COCO'da eğitilmiş yolox_nano ağırlıklarından şekli uyanları yükler (kök ve sınıf katmanı hariç)."""
    if not yol.exists():
        yol.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(ON_EGITIM_URL.format(ad=yol.name), str(yol))
    sd = torch.load(yol, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    hedef = model.state_dict()
    uyan = {k: v for k, v in sd.items() if k in hedef and hedef[k].shape == v.shape}
    model.load_state_dict(uyan, strict=False)
    return len(uyan), len(hedef)


class EMA:
    def __init__(self, model, decay=0.9998, updates=0):
        self.ema = copy.deepcopy(model).eval()
        self.updates = updates
        self.decay = lambda x: decay * (1 - math.exp(-x / 2000))
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay(self.updates)
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)


def optimizer_kur(model, lr, momentum=0.9, wd=5e-4):
    bn, w, b = [], [], []
    for m in model.modules():
        if hasattr(m, "bias") and isinstance(m.bias, nn.Parameter):
            b.append(m.bias)
        if isinstance(m, nn.BatchNorm2d) or "bn" in type(m).__name__.lower():
            bn.append(m.weight)
        elif hasattr(m, "weight") and isinstance(m.weight, nn.Parameter):
            w.append(m.weight)
    opt = torch.optim.SGD(bn, lr=lr, momentum=momentum, nesterov=True)
    opt.add_param_group({"params": w, "weight_decay": wd})
    opt.add_param_group({"params": b})
    return opt


def set_coz(tanim: str) -> tuple[Path, str, str, int]:
    """'kök:json:resim_klasörü[:tekrar]' -> (kök, json, klasör, tekrar)."""
    p = tanim.split(":")
    return Path(p[0]), p[1], p[2], int(p[3]) if len(p) > 3 else 1


@torch.no_grad()
def degerlendir(model, veri: Path, boyut: int, cihaz, sinir: int = 0, json_adi: str = "val.json",
                klasor: str = "images") -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ds = COCODataset(str(veri), json_adi, name=klasor, img_size=(boyut, boyut),
                     preproc=ValTransform(legacy=False))
    idx = range(len(ds)) if not sinir else range(min(sinir, len(ds)))
    model.eval()
    sonuc, sure = [], []
    for i in idx:
        img, _, info, iid = ds[i]
        x = torch.from_numpy(img)[None].float().to(cihaz)
        b = time.perf_counter()
        out = model(x)
        out = postprocess(out.cpu(), 1, conf_thre=0.001, nms_thre=0.65)[0]
        sure.append(time.perf_counter() - b)
        if out is None:
            continue
        r = min(boyut / info[0], boyut / info[1])
        for x1, y1, x2, y2, obj, cls, _ in out.numpy():
            sonuc.append({"image_id": int(iid), "category_id": 1, "score": float(obj * cls),
                          "bbox": [float(x1 / r), float(y1 / r), float((x2 - x1) / r), float((y2 - y1) / r)]})
    gt = COCO(str(veri / "annotations" / json_adi))
    if not sonuc:
        return {"mAP50": 0.0, "mAP50_95": 0.0}
    dt = gt.loadRes(sonuc)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = [int(ds[i][3]) for i in idx] if sinir else ev.params.imgIds
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"mAP50_95": float(ev.stats[0]), "mAP50": float(ev.stats[1]),
            "mAP50_kucuk": float(ev.stats[3]), "ms_goruntu": 1000 * float(np.mean(sure))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--egitim-seti", action="append", default=None,
                    help="kök:json:resim_klasörü[:tekrar], birden çok verilebilir")
    ap.add_argument("--dogrulama-seti", action="append", default=None,
                    help="kök:json:resim_klasörü, birden çok verilebilir; en iyi model ortalama mAP50'ye göre")
    ap.add_argument("--cikti", type=Path, default=Path("egitim/cikti/deneme"))
    ap.add_argument("--epoch", type=int, default=40)
    ap.add_argument("--boyut", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.01, help="64'lük batch için temel öğrenme hızı")
    ap.add_argument("--isci", type=int, default=8)
    ap.add_argument("--sinir", type=int, default=0, help="eğitimde en fazla bu kadar görüntü (deneme için)")
    ap.add_argument("--mozaiksiz-son", type=int, default=5)
    ap.add_argument("--deg-aralik", type=int, default=5)
    ap.add_argument("--deg-sinir", type=int, default=0)
    ap.add_argument("--devam", action="store_true")
    ap.add_argument("--model", choices=["nano", "s", "m"], default="nano", help="model boyu (s: 28.11.2026 adayı)")
    a = ap.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)
    cihaz = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    egitim_setleri = a.egitim_seti or ["veri/fred_coco/train:train.json:images"]
    dogrulama_setleri = a.dogrulama_seti or ["veri/fred_coco/val:val.json:images"]
    parcalar = []
    for tanim in egitim_setleri:
        kok, js, klasor, tekrar = set_coz(tanim)
        d = COCODataset(str(kok), js, name=klasor, img_size=(a.boyut, a.boyut),
                        preproc=TrainTransform(max_labels=50, flip_prob=0.5, hsv_prob=1.0))
        print(f"eğitim seti {kok}: {len(d)} görüntü × {tekrar}", flush=True)
        parcalar += [d] * tekrar
    temel = parcalar[0] if len(parcalar) == 1 else ConcatDataset(parcalar)
    mozaik = MosaicDetection(temel, img_size=(a.boyut, a.boyut), mosaic=True,
                             preproc=TrainTransform(max_labels=120, flip_prob=0.5, hsv_prob=1.0),
                             degrees=10.0, translate=0.1, mosaic_scale=(0.5, 1.5), shear=2.0,
                             enable_mixup=False, mosaic_prob=1.0)
    ds = Subset(mozaik, range(min(a.sinir, len(mozaik)))) if a.sinir else mozaik
    yukleyici = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.isci, drop_last=True,
                           persistent_workers=a.isci > 0, pin_memory=False)

    model = yolox_lite(a.model, 1)
    yuklenen, toplam = on_egitim_yukle(model, Path(f"egitim/agirliklar/yolox_{a.model}.pth"))
    print(f"ön eğitimli ağırlık: {yuklenen}/{toplam} tensör yüklendi", flush=True)
    model.to(cihaz).train()
    lr = a.lr * a.batch / 64
    opt = optimizer_kur(model, lr)
    ema = EMA(model)
    baslangic, en_iyi = 0, -1.0
    son_yol = a.cikti / "son.pth"
    if a.devam and son_yol.exists():
        ck = torch.load(son_yol, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.ema.load_state_dict(ck["ema"])
        ema.updates = ck["ema_updates"]
        opt.load_state_dict(ck["opt"])
        baslangic, en_iyi = ck["epoch"] + 1, ck["en_iyi"]
        print(f"devam: epoch {baslangic}", flush=True)
    ema.ema.to(cihaz)

    adim_sayisi = len(yukleyici)
    isinma = 3 * adim_sayisi
    gunluk = open(a.cikti / "gunluk.jsonl", "a")
    for ep in range(baslangic, a.epoch):
        if ep >= a.epoch - a.mozaiksiz_son and mozaik.enable_mosaic:
            # kalıcı işçiler veri setinin kopyasını tuttuğu için yükleyici yeniden kurulur
            mozaik.enable_mosaic = False
            yukleyici = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.isci, drop_last=True,
                                   persistent_workers=a.isci > 0, pin_memory=False)
            print("son epochlar: mozaik kapatıldı", flush=True)
        model.train()
        t0, kayiplar = time.time(), []
        for i, (img, hedef, _, _) in enumerate(yukleyici):
            it = ep * adim_sayisi + i
            if it < isinma:
                lr_su_an = lr * (it / isinma) ** 2
            else:
                lr_su_an = 0.05 * lr + 0.5 * (lr - 0.05 * lr) * (1 + math.cos(math.pi * (it - isinma) / (a.epoch * adim_sayisi - isinma)))
            for g in opt.param_groups:
                g["lr"] = lr_su_an
            img = img.to(cihaz).float()
            hedef = hedef.to(cihaz).float()
            hedef.requires_grad = False
            cikis = model(img, hedef)
            kayip = cikis["total_loss"]
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            ema.update(model)
            kayiplar.append(float(kayip))
            if i % 50 == 0:
                hiz = (i + 1) * a.batch / (time.time() - t0)
                print(f"epoch {ep + 1}/{a.epoch} adım {i}/{adim_sayisi} kayıp {np.mean(kayiplar[-50:]):.3f} "
                      f"lr {lr_su_an:.5f} {hiz:.0f} görüntü/s", flush=True)
        kayit = {"epoch": ep + 1, "kayip": float(np.mean(kayiplar)), "sure_s": time.time() - t0}
        if (ep + 1) % a.deg_aralik == 0 or ep + 1 == a.epoch:
            olcumler = {}
            for tanim in dogrulama_setleri:
                kok, js, klasor, _ = set_coz(tanim)
                olcumler[str(kok)] = degerlendir(ema.ema, kok, a.boyut, cihaz, a.deg_sinir, js, klasor)
            ort = float(np.mean([m["mAP50"] for m in olcumler.values()]))
            kayit.update({"mAP50_ortalama": ort, "setler": olcumler})
            if ort > en_iyi:
                en_iyi = ort
                torch.save({"model": ema.ema.state_dict(), "epoch": ep, "metrik": olcumler}, a.cikti / "en_iyi.pth")
        print(json.dumps(kayit, ensure_ascii=False), flush=True)
        gunluk.write(json.dumps(kayit, ensure_ascii=False) + "\n")
        gunluk.flush()
        torch.save({"model": model.state_dict(), "ema": ema.ema.state_dict(), "ema_updates": ema.updates,
                    "opt": opt.state_dict(), "epoch": ep, "en_iyi": en_iyi}, son_yol)

    en_iyi_yol = a.cikti / "en_iyi.pth"
    if en_iyi_yol.exists():
        m = model_agirliktan(torch.load(en_iyi_yol, map_location="cpu", weights_only=False)["model"])
        onnx_yol = onnx_disa_aktar(m, a.cikti / "yolox_nano_lite_drone.onnx", a.boyut)
        try:
            import onnx
            from onnxsim import simplify
            s, ok = simplify(onnx.load(str(onnx_yol)))
            if ok:
                onnx.save(s, str(onnx_yol))
        except Exception as e:  # sadeleştirme başarısızsa ham ONNX kalsın
            print("onnxsim atlandı:", e)
        print("ONNX:", onnx_yol, flush=True)


if __name__ == "__main__":
    main()
