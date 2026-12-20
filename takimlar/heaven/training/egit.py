"""MobileNetV2 ile güç kaybı regresyonu: eğitim, test ve ONNX dışa aktarımı.

Model: ImageNet ön eğitimli MobileNetV2 + tek çıktılı regresyon başı.
- Girdi: 1x3x192x192, 0-255 RGB (normalizasyon modelin içinde, 1x1 konvolüsyon olarak;
  TIDL'de hızlandırıcıda çalışır).
- Çıktı: güç kaybı, yüzde (sigmoid x 100).

Kullanım (GPU varsa otomatik kullanılır; CPU'da --adim ile veri seyreltilir):
    python training/egit.py --bolumler ../../../haven-veri/bolumler.csv --cikti ../../../haven-veri/egitim
Ardından model.onnx dosyasını takım klasöründeki model/ altına kopyalayın.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

KLASOR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KLASOR / "src"))
from onisleme import GIRIS_BOYUTU, goruntu_oku  # noqa: E402

ORTALAMA = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class KayipModeli(nn.Module):
    def __init__(self, on_egitimli: bool = True) -> None:
        super().__init__()
        # Normalizasyon: (x/255 - ortalama)/std, sabit ağırlıklı 1x1 derinlemesine konvolüsyon
        self.norm = nn.Conv2d(3, 3, kernel_size=1, groups=3, bias=True)
        with torch.no_grad():
            self.norm.weight.copy_(torch.tensor([1 / (255 * s) for s in STD]).view(3, 1, 1, 1))
            self.norm.bias.copy_(torch.tensor([-m / s for m, s in zip(ORTALAMA, STD)]))
        self.norm.requires_grad_(False)
        agirlik = MobileNet_V2_Weights.IMAGENET1K_V1 if on_egitimli else None
        self.govde = mobilenet_v2(weights=agirlik)
        self.govde.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.govde(self.norm(x))) * 100.0


class Goruntuler(Dataset):
    def __init__(self, ornekler: list[tuple[str, float]], artirma: bool) -> None:
        self.ornekler = ornekler
        self.artirma = transforms.Compose([
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.RandomAffine(degrees=3, translate=(0.02, 0.02)),
        ]) if artirma else None

    def __len__(self) -> int:
        return len(self.ornekler)

    def __getitem__(self, i: int):
        yol, kayip = self.ornekler[i]
        x = torch.from_numpy(goruntu_oku(yol).transpose(2, 0, 1).copy())  # uint8 3xHxW
        if self.artirma is not None:
            x = self.artirma(x)
        return x.float(), torch.tensor([kayip], dtype=torch.float32)


@torch.no_grad()
def degerlendir(model, yukleyici, cihaz) -> tuple[float, float]:
    model.eval()
    hatalar, yuksek = [], []
    for x, y in yukleyici:
        t = model(x.to(cihaz)).cpu()
        hatalar.append((t - y).abs())
        yuksek.append(y >= 10)
    h, yk = torch.cat(hatalar), torch.cat(yuksek)
    return float(h.mean()), float(h[yk].mean()) if yk.any() else float("nan")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bolumler", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--test-seti", type=Path, default=KLASOR / "test-seti")
    p.add_argument("--epok", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--adim", type=int, default=3, help="her gün için her N. kare (art arda kareler benzer)")
    p.add_argument("--isci", type=int, default=2, help="DataLoader işçi sayısı (Windows'ta 0)")
    p.add_argument("--kalibrasyon", type=int, default=100, help="TIDL kalibrasyonu için görüntü sayısı")
    p.add_argument("--tum-veri", action="store_true",
                   help="doğrulama günlerini de eğitime kat; son epoğun modelini kaydet (epok sayısı önceden seçilmiş olmalı)")
    args = p.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {cihaz}")

    with open(args.bolumler, encoding="utf-8", newline="") as f:
        satirlar = list(csv.DictReader(f))
    egitim = [(r["yol"], float(r["kayip_yuzde"])) for r in satirlar if r["bolum"] == "egitim"][:: args.adim]
    val = [(r["yol"], float(r["kayip_yuzde"])) for r in satirlar if r["bolum"] == "val"][:: max(args.adim, 3)]
    with open(args.test_seti / "etiketler.csv", encoding="utf-8", newline="") as f:
        test = [(str(args.test_seti / "ornekler" / r["dosya_adi"]), float(r["deger"]))
                for r in csv.DictReader(f)]
    if args.tum_veri:
        egitim += [(r["yol"], float(r["kayip_yuzde"])) for r in satirlar if r["bolum"] == "val"][:: args.adim]
    print(f"Eğitim: {len(egitim)}, doğrulama: {len(val)}, test: {len(test)}"
          + ("  (doğrulama günleri eğitime katıldı)" if args.tum_veri else ""))

    yuk = lambda o, a, k: DataLoader(Goruntuler(o, a), batch_size=args.batch, shuffle=k,  # noqa: E731
                                     num_workers=args.isci, pin_memory=cihaz == "cuda")
    egitim_y, val_y, test_y = yuk(egitim, True, True), yuk(val, False, False), yuk(test, False, False)

    model = KayipModeli().to(cihaz)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr,
                            weight_decay=1e-4)
    zamanlayici = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epok,
                                                      steps_per_epoch=len(egitim_y))
    kayip_fn = nn.HuberLoss(delta=5.0)

    args.cikti.mkdir(parents=True, exist_ok=True)
    en_iyi, gecmis = float("inf"), []
    for epok in range(1, args.epok + 1):
        model.train()
        t0, toplam = time.time(), 0.0
        for x, y in egitim_y:
            x, y = x.to(cihaz), y.to(cihaz)
            opt.zero_grad()
            kayip = kayip_fn(model(x), y)
            kayip.backward()
            opt.step()
            zamanlayici.step()
            toplam += kayip.item() * len(x)
        val_mae, val_yuksek = degerlendir(model, val_y, cihaz)
        gecmis.append({"epok": epok, "egitim_kaybi": toplam / len(egitim), "val_mae": val_mae,
                       "val_mae_10_ustu": val_yuksek})
        print(f"epok {epok}: eğitim kaybı {toplam / len(egitim):.3f}  val MAE {val_mae:.3f}  "
              f"(kayıp>=10: {val_yuksek:.3f})  {time.time() - t0:.0f} sn")
        if args.tum_veri or val_mae < en_iyi:
            en_iyi = val_mae
            torch.save(model.state_dict(), args.cikti / "en_iyi.pt")

    model.load_state_dict(torch.load(args.cikti / "en_iyi.pt", map_location=cihaz))
    test_mae, test_yuksek = degerlendir(model, test_y, cihaz)
    print(f"TEST MAE: {test_mae:.3f}  (kayıp>=10: {test_yuksek:.3f})")

    # ONNX dışa aktarımı: sabit giriş boyutu, opset 11 (TIDL ile uyumlu)
    model = model.cpu().eval()
    onnx_yolu = args.cikti / "model.onnx"
    torch.onnx.export(model, torch.zeros(1, 3, GIRIS_BOYUTU, GIRIS_BOYUTU), str(onnx_yolu),
                      input_names=["giris"], output_names=["kayip"], opset_version=11,
                      do_constant_folding=True, dynamo=False)
    print(f"ONNX: {onnx_yolu}")

    try:  # PyTorch ve ONNX çıktıları aynı mı?
        import onnxruntime as ort
        x = np.stack([goruntu_oku(test[i][0]).transpose(2, 0, 1) for i in range(4)]).astype(np.float32)
        oturum = ort.InferenceSession(str(onnx_yolu), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            fark = max(abs(float(oturum.run(None, {"giris": x[i:i + 1]})[0].ravel()[0])
                           - float(model(torch.from_numpy(x[i:i + 1])).ravel()[0])) for i in range(4))
        print(f"PyTorch-ONNX en büyük fark: {fark:.5f}")
    except ImportError:
        print("onnxruntime kurulu değil; ONNX doğrulaması atlandı")

    # TIDL kalibrasyonu için eğitim setinden görüntüler
    kal = args.cikti / "kalibrasyon"
    if kal.exists():
        shutil.rmtree(kal)
    kal.mkdir()
    for i, (yol, _) in enumerate(random.Random(1).sample(egitim, min(args.kalibrasyon, len(egitim)))):
        shutil.copy2(yol, kal / f"kal_{i:03d}{Path(yol).suffix}")

    (args.cikti / "egitim_ozeti.json").write_text(json.dumps({
        "cihaz": cihaz, "egitim_ornek": len(egitim), "val_ornek": len(val), "test_ornek": len(test),
        "en_iyi_val_mae": en_iyi, "test_mae": test_mae, "test_mae_10_ustu": test_yuksek,
        "gecmis": gecmis, "ayarlar": {k: str(v) for k, v in vars(args).items()},
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
