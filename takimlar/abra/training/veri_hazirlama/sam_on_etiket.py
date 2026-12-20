"""Bizim modelin sınıf tahminini SAM 2'nin keskin sınırlarıyla birleştirip CVAT ön etiketi üretir.

Yöntem (her kare için):
  1. Model (ör. tam_v1_2) her piksel için 8 sınıfın olasılığını verir.
  2. SAM 2 (otomatik maske üretici) kareyi sınıfsız parçalara böler.
  3. Her parça için modelin o parça içindeki ortalama olasılıkları hesaplanır; en yüksek sınıf parçanın sınıfı olur.
     Parçanın piksellerinin en az --saflik kadarı o sınıfa aitse parça uygulanır, değilse (ör. kaldırım + yol
     birlikte tek parça) model etiketi korunur.
  4. Parçalar büyükten küçüğe boyanır (küçük nesne büyük alanın üstünde kalır). Parçasız yerlerde model kalır.

Çıktı:
  <cikti>/on_etiket_sam_segmentation_mask.zip   CVAT > Upload annotations > "Segmentation mask 1.1"
  <cikti>/sam_karsilastirma/<ad>.jpg             orijinal | model | model+SAM
  <cikti>/sam_ozet.json                          kare başına değişen piksel oranı, parça sayıları

Kullanım (SAM 2 kurulu değil, klasöründen kullanılır):
  PYTHONPATH=araclar/sam2 python sam_on_etiket.py <goruntu_klasoru> <model.pt> <cikti> [--saflik 0.6]
"""
import argparse
import io
import json
import sys
import time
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
SAM_KOK = KOK / "araclar" / "sam2"


@torch.no_grad()
def olasilik(ag, a, rgb):
    """Modelin orijinal kare boyutundaki sınıf olasılıkları: (8, H, W) float32, GPU."""
    H, W = a["boyut"]
    x = torch.from_numpy(np.asarray(Image.fromarray(rgb).resize((W, H), Image.BILINEAR)).copy())
    x = x.cuda().permute(2, 0, 1)[None].float() / 255.0
    ort = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    seg, _ = ag((x - ort) / std)
    seg = torch.nn.functional.interpolate(seg.float(), size=rgb.shape[:2], mode="bilinear", align_corners=False)
    return seg.softmax(1)[0]


def birlestir(p, maskeler, saflik):
    """p: (8,H,W) GPU olasılık; maskeler: SAM çıktısı. Dönüş: birleşik sınıf haritası + istatistik."""
    model_sinif = p.argmax(0)
    sonuc = model_sinif.clone()
    uygulanan = atlanan = 0
    for m in sorted(maskeler, key=lambda m: -m["area"]):
        seg = torch.from_numpy(m["segmentation"]).cuda()
        if seg.sum() == 0:
            continue
        ort_p = p[:, seg].mean(1)
        k = int(ort_p.argmax())
        pay = float((model_sinif[seg] == k).float().mean())
        if pay >= saflik:
            sonuc[seg] = k
            uygulanan += 1
        else:
            atlanan += 1
    return model_sinif.cpu().numpy().astype(np.uint8), sonuc.cpu().numpy().astype(np.uint8), uygulanan, atlanan


def panel(rgb, model, birlesik, genislik=640):
    h = int(genislik * rgb.shape[0] / rgb.shape[1])
    parcalar = [Image.fromarray(rgb).resize((genislik, h))]
    for s in (model, birlesik):
        renk = Image.fromarray(RENKLER[s]).resize((genislik, h), Image.NEAREST)
        parcalar.append(Image.blend(parcalar[0], renk, 0.6))
    tuval = Image.new("RGB", (genislik * 3, h + 24), (255, 255, 255))
    d = ImageDraw.Draw(tuval)
    for i, (im, yazi) in enumerate(zip(parcalar, ["orijinal", "model (tam_v1_2)", "model + SAM 2"])):
        tuval.paste(im, (i * genislik, 24))
        d.text((i * genislik + 8, 5), yazi, fill=(0, 0, 0))
    return tuval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("goruntuler")
    ap.add_argument("model")
    ap.add_argument("cikti")
    ap.add_argument("--saflik", type=float, default=0.6)
    ap.add_argument("--sam-agirlik", default=str(SAM_KOK / "checkpoints" / "sam2.1_hiera_small.pt"))
    ap.add_argument("--sam-ayar", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    arg = ap.parse_args()

    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    cikti = Path(arg.cikti)
    (cikti / "sam_karsilastirma").mkdir(parents=True, exist_ok=True)
    ag, a, _ = model_yukle(arg.model, torch.device("cuda"))
    sam = build_sam2(arg.sam_ayar, arg.sam_agirlik, device="cuda")
    uretici = SAM2AutomaticMaskGenerator(sam, points_per_side=32, pred_iou_thresh=0.8,
                                         stability_score_thresh=0.9, min_mask_region_area=400)

    dosyalar = sorted(Path(arg.goruntuler).glob("*.png")) + sorted(Path(arg.goruntuler).glob("*.jpg"))
    labelmap = "# label:color_rgb:parts:actions\nbackground:0,0,0::\n" + "".join(
        f"{ad}:{','.join(str(int(v)) for v in RENKLER[i])}::\n" for i, ad in enumerate(SINIFLAR))
    ozet = {"saflik": arg.saflik, "sam": Path(arg.sam_agirlik).name, "model": arg.model, "kareler": {}}
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as z:
        z.writestr("labelmap.txt", labelmap)
        for f in dosyalar:
            t0 = time.time()
            rgb = np.asarray(Image.open(f).convert("RGB"))
            p = olasilik(ag, a, rgb)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                maskeler = uretici.generate(rgb)
            model_s, birlesik, uyg, atl = birlestir(p, maskeler, arg.saflik)
            b = io.BytesIO()
            Image.fromarray(RENKLER[birlesik]).save(b, format="PNG")
            z.writestr(f"SegmentationClass/{f.stem}.png", b.getvalue())
            panel(rgb, model_s, birlesik).save(cikti / "sam_karsilastirma" / f"{f.stem}.jpg", quality=90)
            degisen = float((model_s != birlesik).mean())
            ozet["kareler"][f.stem] = {"sam_parca": len(maskeler), "uygulanan": uyg, "atlanan": atl,
                                       "degisen_piksel_yuzde": round(degisen * 100, 2),
                                       "sure_sn": round(time.time() - t0, 1)}
            print(f"{f.stem}: {len(maskeler)} parça, {uyg} uygulandı, {atl} atlandı, "
                  f"değişen %{degisen * 100:.1f}, {time.time() - t0:.1f} sn", flush=True)
        z.writestr("ImageSets/Segmentation/default.txt", "\n".join(f.stem for f in dosyalar) + "\n")
    (cikti / "on_etiket_sam_segmentation_mask.zip").write_bytes(zbuf.getvalue())
    (cikti / "sam_ozet.json").write_text(json.dumps(ozet, indent=2, ensure_ascii=False))
    print(f"\n{len(dosyalar)} kare hazır: {cikti}")


if __name__ == "__main__":
    main()
