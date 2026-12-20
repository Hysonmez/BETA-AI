"""SkyGuard-RL 2. aşama: kendi videolarımızla ince ayar (SiLU'lu öğretmen modeli üretir).

Adımlar (Colab'da A100 ile çalıştırıldı):
  1. Kare çıkarma: her videodan en fazla ~60 kare (en az 0,5 sn arayla), uzun kenar 1280.
  2. Otomatik etiket: OWLv2 (google/owlv2-base-patch16-ensemble), açık sözlüklü tespit.
     Küçük İHA'lar için kare, %25 örtüşen kare parçalara bölünür. Her karede en iyi İHA kutusu
     alınır; skor >= 0,30 ise ya da komşu karede yakın bir kutu varsa (zamansal tutarlılık)
     kabul edilir. Videolarda yalnız İHA olduğu için bütün kutular sınıf 0'dır.
  3. İnce ayar: 1. aşama modelinden (runs/skyguard/weights/best.pt), 640 px, 25 epoch.
     Ana veriden 7.000 + 800 görüntü; kendi kareler 4 kez tekrarlanır, %12'si doğrulamaya.
Genelleme denemesi için ayrılan videolar (IMG_6615*, bb170510*) eğitime girmez.
Çıktı: runs/skyguard_ince/weights/best.pt -> egit_relu.py için öğretmen ve başlangıç ağırlığı.

Kullanım:
  python3 ince_ayar_owl.py --videolar ozel_videolar/ --veri /content/veri \
      --baslangic runs/skyguard/weights/best.pt --proje runs
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import shutil

AYRILAN = ("IMG_6615", "bb170510")
METIN = [["a drone", "a quadcopter", "a small drone flying in the sky", "a bird"]]


def kareleri_cikar(videolar: str, cikis: str) -> list[str]:
    import cv2

    by: dict[str, str] = {}
    for v in sorted(glob.glob(f"{videolar}/*")):
        k = os.path.splitext(os.path.basename(v))[0].lower()
        if k not in by or os.path.getsize(v) > os.path.getsize(by[k]):
            by[k] = v
    shutil.rmtree(cikis, ignore_errors=True)
    os.makedirs(cikis)
    for v in sorted(by.values()):
        ad = os.path.splitext(os.path.basename(v))[0].replace(" ", "_")[:40]
        cap = cv2.VideoCapture(v)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        adim = max(int(round(fps * max(0.5, n / fps / 60))), 1)
        i = k = 0
        while cap.grab():
            if i % adim == 0:
                ok, f = cap.retrieve()
                if ok:
                    h, w = f.shape[:2]
                    s = 1280 / max(h, w)
                    if s < 1:
                        f = cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(f"{cikis}/{ad}__{k:04d}.jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    k += 1
            i += 1
        print(f"{ad:42s} -> {k} kare")
    return sorted(glob.glob(f"{cikis}/*.jpg"))


def owl_etiketle(resimler: list[str], etiket: str) -> None:
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
    model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to(dev).eval()
    if dev == "cuda":
        model = model.half()
    pp = getattr(proc, "post_process_object_detection", None) or proc.image_processor.post_process_object_detection

    def parcalar(h, w):
        k = min(h, w)
        if h >= w:
            return [(0, y, w, y + k) for y in sorted({0, max(0, (h - k) // 2), h - k})]
        return [(x, 0, x + k, h) for x in sorted({0, max(0, (w - k) // 2), w - k})]

    @torch.no_grad()
    def tespit(bgr):
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        sonuc = []
        for x1, y1, x2, y2 in parcalar(h, w):
            im = Image.fromarray(rgb[y1:y2, x1:x2])
            inp = proc(text=METIN, images=im, return_tensors="pt").to(dev)
            if dev == "cuda":
                inp["pixel_values"] = inp["pixel_values"].half()
            s = max(im.size)
            r = pp(model(**inp), threshold=0.08, target_sizes=torch.tensor([[s, s]], device=dev))[0]
            for b, sk, lb in zip(r["boxes"].float().cpu().numpy(), r["scores"].float().cpu().numpy(),
                                 r["labels"].cpu().numpy()):
                bx1, bx2 = np.clip([b[0], b[2]], 0, x2 - x1)
                by1, by2 = np.clip([b[1], b[3]], 0, y2 - y1)
                if (bx2 - bx1) * (by2 - by1) > 0.6 * (x2 - x1) * (y2 - y1):
                    continue  # kareyi kaplayan kutu: arka plan
                sonuc.append((float(sk), int(lb), bx1 + x1, by1 + y1, bx2 + x1, by2 + y1))
        return sorted(sonuc, key=lambda t: -t[0])

    os.makedirs(etiket, exist_ok=True)
    kayit = {}
    for p in resimler:
        bgr = cv2.imread(p)
        kayit[os.path.basename(p)[:-4]] = (bgr.shape[0], bgr.shape[1], tespit(bgr)[:5])
    vids: dict[str, list[str]] = {}
    for ad in sorted(kayit):
        vids.setdefault(ad.split("__")[0], []).append(ad)
    for v, ads in vids.items():
        en = []
        for ad in ads:
            dd = [t for t in kayit[ad][2] if t[1] != 3]  # 3 = "a bird" istemi
            en.append(dd[0] if dd and dd[0][0] >= 0.12 else None)
        tut = 0
        for j, ad in enumerate(ads):
            H, W, _ = kayit[ad]
            b, ok = en[j], False
            if b is not None:
                ok = b[0] >= 0.30
                for jj in (j - 1, j + 1):
                    if not ok and 0 <= jj < len(ads) and en[jj] is not None:
                        n = en[jj]
                        d = np.hypot((b[2] + b[4] - n[2] - n[4]) / 2, (b[3] + b[5] - n[3] - n[5]) / 2)
                        ok = d < 0.2 * max(H, W)
            with open(f"{etiket}/{ad}.txt", "w") as f:
                if ok:
                    x1, y1, x2, y2 = b[2:]
                    f.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
                    tut += 1
        print(f"{v:42s} kare {len(ads):3d}  etiketli {tut:3d}")


def veri_kur(veri: str, resimler: list[str], etiket: str, cikis: str) -> str:
    shutil.rmtree(cikis, ignore_errors=True)
    for b in ("train", "val"):
        os.makedirs(f"{cikis}/{b}/images")
        os.makedirs(f"{cikis}/{b}/labels")

    def kopya(img, lbl, bolum, ad):
        os.symlink(os.path.abspath(img), f"{cikis}/{bolum}/images/{ad}{os.path.splitext(img)[1]}")
        shutil.copy(lbl, f"{cikis}/{bolum}/labels/{ad}.txt")

    random.seed(1)
    for bolum, n in (("train", 7000), ("val", 800)):
        imgs = sorted(glob.glob(f"{veri}/{bolum}/images/*"))
        for p in random.sample(imgs, min(n, len(imgs))):
            ad = os.path.splitext(os.path.basename(p))[0]
            lb = f"{veri}/{bolum}/labels/{ad}.txt"
            if os.path.exists(lb):
                kopya(p, lb, bolum, "ana_" + ad)
    random.seed(2)
    for p in resimler:
        ad = os.path.basename(p)[:-4]
        if ad.split("__")[0].startswith(AYRILAN):
            continue
        lb = f"{etiket}/{ad}.txt"
        if not open(lb).read().strip():
            continue
        if random.random() < 0.12:
            kopya(p, lb, "val", "ozel_" + ad)
        else:
            for k in range(4):
                kopya(p, lb, "train", f"ozel{k}_" + ad)
    yol = os.path.abspath(cikis)
    open(f"{yol}/data.yaml", "w").write(
        f"path: {yol}\ntrain: train/images\nval: val/images\nnc: 2\nnames: [drone, bird]\n")
    return f"{yol}/data.yaml"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--videolar", required=True)
    ap.add_argument("--veri", required=True, help="veri_hazirla.py çıktısı")
    ap.add_argument("--baslangic", required=True, help="1. aşama modeli (best.pt)")
    ap.add_argument("--kareler", default="ozel_kare")
    ap.add_argument("--etiketler", default="ozel_etiket")
    ap.add_argument("--cikis", default="ince_veri")
    ap.add_argument("--proje", default="runs")
    a = ap.parse_args()

    resimler = kareleri_cikar(a.videolar, a.kareler)
    owl_etiketle(resimler, a.etiketler)
    data = veri_kur(a.veri, resimler, a.etiketler, a.cikis)

    from ultralytics import YOLO
    YOLO(a.baslangic).train(data=data, epochs=25, imgsz=640, batch=64, workers=8, lr0=0.002, lrf=0.1,
                            warmup_epochs=1, close_mosaic=5, patience=8, scale=0.6, degrees=5,
                            project=a.proje, name="skyguard_ince", exist_ok=True, plots=False)


if __name__ == "__main__":
    main()
