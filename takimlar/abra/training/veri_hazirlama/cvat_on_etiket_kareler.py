"""Karelere ayrılmış bir videodan her N. kareyi seçer, modelin tahminini CVAT ilk etiketi olarak hazırlar.

cvat_on_etiket.py'nin kare klasörü sürümü (kaynak video silindiği için). Eski betik değişmedi.

Çıktı:
  <cikti>/goruntuler/<onek>_<kare no>.jpg     CVAT görevine yüklenecek kareler (kaynak JPG aynen kopyalanır)
  <cikti>/on_etiket_segmentation_mask.zip     CVAT > Upload annotations > "Segmentation mask 1.1"
  <cikti>/onizleme/sayfa_XX.jpg               10x10 küçük resim sayfaları (yüz/plaka kontrolü için)
  <cikti>/secim.json                          seçilen kareler ve sınıf oranları

Kullanım: python cvat_on_etiket_kareler.py <kare_klasoru> <model.pt> <cikti_klasoru> [--adim 10] [--onek ad]
"""
import argparse
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

KOK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KOK / "egitim"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from degerlendir import model_yukle  # noqa: E402
from siniflar import RENKLER as _RENKLER, SINIFLAR  # noqa: E402

RENKLER = np.asarray(_RENKLER, np.uint8)


@torch.no_grad()
def tahmin(ag, a, rgb):
    H, W = a["boyut"]
    x = torch.from_numpy(np.asarray(Image.fromarray(rgb).resize((W, H), Image.BILINEAR)).copy())
    x = x.cuda().permute(2, 0, 1)[None].float() / 255.0
    ort = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    seg, _ = ag((x - ort) / std)
    seg = torch.nn.functional.interpolate(seg, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    return seg.argmax(1)[0].cpu().numpy().astype(np.uint8)


def onizleme_sayfalari(yollar, adlar, klasor, sutun=10, satir=10, kw=192, kh=120):
    klasor.mkdir(parents=True, exist_ok=True)
    n = sutun * satir
    for s in range(0, len(yollar), n):
        sayfa = Image.new("RGB", (sutun * kw, satir * kh))
        d = ImageDraw.Draw(sayfa)
        for i, (y, ad) in enumerate(zip(yollar[s:s + n], adlar[s:s + n])):
            k = Image.open(y).convert("RGB").resize((kw, kh))
            x0, y0 = (i % sutun) * kw, (i // sutun) * kh
            sayfa.paste(k, (x0, y0))
            d.rectangle([x0, y0, x0 + 44, y0 + 12], fill=(0, 0, 0))
            d.text((x0 + 2, y0), ad.split("_")[-1], fill=(255, 255, 0))
        sayfa.save(klasor / f"sayfa_{s // n + 1:02d}.jpg", quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kareler")
    ap.add_argument("model")
    ap.add_argument("cikti")
    ap.add_argument("--adim", type=int, default=10)
    ap.add_argument("--onek", default=None, help="dosya adı öneki (varsayılan: klasör adından)")
    arg = ap.parse_args()

    kaynak = sorted(Path(arg.kareler).glob("kare_*.jpg"))
    secilen = kaynak[::arg.adim]
    onek = arg.onek or Path(arg.kareler).name.replace("kareler_", "")
    cikti = Path(arg.cikti)
    if cikti.exists() and any(cikti.iterdir()):
        sys.exit(f"Çıktı klasörü boş değil, üzerine yazılmıyor: {cikti}")
    (cikti / "goruntuler").mkdir(parents=True, exist_ok=True)
    ag, a, _ = model_yukle(arg.model, torch.device("cuda"))

    labelmap = "# label:color_rgb:parts:actions\nbackground:0,0,0::\n" + "".join(
        f"{ad}:{','.join(str(int(v)) for v in RENKLER[i])}::\n" for i, ad in enumerate(SINIFLAR))
    kayit, adlar, hedefler = [], [], []
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as z:
        z.writestr("labelmap.txt", labelmap)
        for y in secilen:
            no = y.stem.split("_")[-1]
            ad = f"{onek}_{no}"
            hedef = cikti / "goruntuler" / f"{ad}.jpg"
            shutil.copy2(y, hedef)
            rgb = np.asarray(Image.open(y).convert("RGB"))
            sinif = tahmin(ag, a, rgb)
            b = io.BytesIO()
            Image.fromarray(RENKLER[sinif]).save(b, format="PNG")
            z.writestr(f"SegmentationClass/{ad}.png", b.getvalue())
            oran = np.bincount(sinif.ravel(), minlength=len(SINIFLAR)) / sinif.size
            kayit.append({"ad": ad, "kaynak": y.name, **{SINIFLAR[k]: round(float(oran[k]), 4) for k in range(len(SINIFLAR))}})
            adlar.append(ad)
            hedefler.append(hedef)
        z.writestr("ImageSets/Segmentation/default.txt", "\n".join(adlar) + "\n")
    (cikti / "on_etiket_segmentation_mask.zip").write_bytes(zbuf.getvalue())
    (cikti / "secim.json").write_text(json.dumps(
        {"kaynak": str(Path(arg.kareler).resolve()), "model": str(Path(arg.model).resolve()),
         "adim": arg.adim, "toplam_kaynak": len(kaynak), "secilen": kayit}, ensure_ascii=False, indent=1))
    onizleme_sayfalari(hedefler, adlar, cikti / "onizleme")

    ort = {s: np.mean([k[s] for k in kayit]) for s in SINIFLAR}
    print(f"{len(kaynak)} kareden {len(secilen)} kare seçildi (her {arg.adim}. kare): {cikti}")
    print("Ortalama sınıf oranları: " + ", ".join(f"{s} %{v * 100:.1f}" for s, v in ort.items()))


if __name__ == "__main__":
    main()
