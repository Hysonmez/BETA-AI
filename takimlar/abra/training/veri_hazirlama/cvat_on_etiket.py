"""Videodan kare seçer ve modelin tahminini CVAT'a yüklenecek ilk etiket olarak hazırlar.

Çıktı:
  <cikti>/goruntuler/*.png                 CVAT görevine yüklenecek kareler (kayıpsız)
  <cikti>/on_etiket_segmentation_mask.zip  CVAT > Upload annotations > "Segmentation mask 1.1"
  <cikti>/KULLANIM.md

Kare seçimi: video eşit aralıklarla taranır, birbirine çok benzeyen kareler (dHash) atlanır.
Etiketler: 8 sınıf, renkleri siniflar.py ile aynı. Belirsiz (255) = boyanmamış alan (CVAT'ta "background").

Kullanım: python cvat_on_etiket.py <video> <model.pt> <cikti_klasoru> [--kare 10]
"""
import argparse
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

KOK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(KOK / "egitim"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from degerlendir import model_yukle  # noqa: E402
from siniflar import RENKLER as _RENKLER, SINIFLAR  # noqa: E402

RENKLER = np.asarray(_RENKLER, np.uint8)


def video_bilgi(yol):
    c = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height:format=duration", "-of", "json", str(yol)],
                       capture_output=True, text=True, check=True)
    j = json.loads(c.stdout)
    return j["streams"][0]["width"], j["streams"][0]["height"], float(j["format"]["duration"])


def kare_al(yol, saniye, w, h):
    c = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{saniye:.2f}", "-i", str(yol), "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
    return np.frombuffer(c.stdout, np.uint8).reshape(h, w, 3)


def dhash(rgb):
    g = np.asarray(Image.fromarray(rgb).convert("L").resize((9, 8)), np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


@torch.no_grad()
def tahmin(ag, a, rgb):
    H, W = a["boyut"]
    x = torch.from_numpy(np.asarray(Image.fromarray(rgb).resize((W, H), Image.BILINEAR)).copy())
    x = x.cuda().permute(2, 0, 1)[None].float() / 255.0
    ort = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    seg, _ = ag((x - ort) / std)
    # Orijinal kare boyutuna büyüt (olasılıklar üzerinde, sonra argmax)
    seg = torch.nn.functional.interpolate(seg, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    return seg.argmax(1)[0].cpu().numpy().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("model")
    ap.add_argument("cikti")
    ap.add_argument("--kare", type=int, default=10)
    ap.add_argument("--son-atla", type=float, default=5.0, help="videonun son kaç saniyesi taranmasın (kayıt kapatma anı)")
    arg = ap.parse_args()

    cikti = Path(arg.cikti)
    (cikti / "goruntuler").mkdir(parents=True, exist_ok=True)
    ag, a, _ = model_yukle(arg.model, torch.device("cuda"))
    w, h, sure = video_bilgi(arg.video)

    # Adayları tara, benzerleri ele, eşit aralıklı seçim yap
    adaylar = []
    for t in np.linspace(1, sure - arg.son_atla, arg.kare * 6):
        rgb = kare_al(arg.video, t, w, h)
        hs = dhash(rgb)
        if all((hs != o).sum() > 12 for _, _, o in adaylar):
            adaylar.append((t, rgb, hs))
    idx = np.linspace(0, len(adaylar) - 1, min(arg.kare, len(adaylar))).astype(int)
    secilen = [adaylar[i] for i in idx]

    stem = Path(arg.video).stem
    labelmap = "# label:color_rgb:parts:actions\nbackground:0,0,0::\n" + "".join(
        f"{ad}:{','.join(str(int(v)) for v in RENKLER[i])}::\n" for i, ad in enumerate(SINIFLAR))
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as z:
        z.writestr("labelmap.txt", labelmap)
        adlar = []
        for t, rgb, _ in secilen:
            ad = f"{stem}_{int(t * 10):05d}"
            adlar.append(ad)
            Image.fromarray(rgb).save(cikti / "goruntuler" / f"{ad}.png")
            sinif = tahmin(ag, a, rgb)
            renkli = RENKLER[sinif].astype(np.uint8)
            b = io.BytesIO()
            Image.fromarray(renkli).save(b, format="PNG")
            z.writestr(f"SegmentationClass/{ad}.png", b.getvalue())
            print(f"{ad}: {t:6.1f} sn | " + ", ".join(
                f"{SINIFLAR[k]} %{(sinif == k).mean() * 100:.0f}" for k in np.argsort(-np.bincount(sinif.ravel(), minlength=8))[:3]))
        z.writestr("ImageSets/Segmentation/default.txt", "\n".join(adlar) + "\n")
    (cikti / "on_etiket_segmentation_mask.zip").write_bytes(zbuf.getvalue())
    print(f"\n{len(secilen)} kare hazır: {cikti}")


if __name__ == "__main__":
    main()
