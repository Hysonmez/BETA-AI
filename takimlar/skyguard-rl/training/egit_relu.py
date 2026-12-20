"""SkyGuard-RL: ReLU etkinleştirmeli YOLOv8n ince ayarı (teslim edilen model).

SiLU'lu YOLOv8n 8 bit TIDL derlemesinde C7x'te açılmıyor (algInit failed, NODE_CREATE).
Bu betik bütün Conv etkinleştirmelerini ReLU yapıp ağı, SiLU'lu ince ayarlı modelden
başlatarak yeniden eğitir. Teslim edilen model bu betikle üretildi (Colab, A100).

Veri:
  * Ana veri seti (veri_hazirla.py çıktısı): eğitimden 7.000, doğrulamadan 800 görüntü.
  * Kendi çektiğimiz 14 video: 0,3 sn arayla kare alınır, SiLU'lu öğretmen model
    (imgsz 960, güven 0,30) ile sözde etiketlenir. Bu videolarda yalnız İHA vardır, bütün
    kutular sınıf 0'dır. Kareler eğitimde 4 kez tekrarlanır; %12'si doğrulamaya ayrılır.
    Genelleme denemesi için ayrılan videolar (IMG_6615*, bb170510*) eğitime girmez.

Kullanım:
  python3 egit_relu.py --veri /content/veri --videolar ozel_videolar/ \
      --ogretmen runs/skyguard_ince/weights/best.pt --cikis /content/relu --proje runs
Sonra:
  python3 onnx_kes.py --pt runs/skyguard_relu/weights/best.pt --cikis ../model --boyut 416
  python3 tidl_derle.py --model ../model --kalibrasyon <kareler> --kare 40 --yineleme 12 --bit 8
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import shutil

AYRILAN = ("IMG_6615", "bb170510")


def ana_veri(veri: str, bolum: str, n: int, hedef: str) -> None:
    imgs = sorted(glob.glob(f"{veri}/{bolum}/images/*"))
    imgs = random.sample(imgs, min(n, len(imgs)))
    for p in imgs:
        ad, uz = os.path.splitext(os.path.basename(p))
        lb = f"{veri}/{bolum}/labels/{ad}.txt"
        hedef_img = f"{hedef}/images/ana_{ad}{uz}"
        if os.path.exists(lb) and not os.path.lexists(hedef_img):
            os.symlink(os.path.abspath(p), hedef_img)
            shutil.copy(lb, f"{hedef}/labels/ana_{ad}.txt")


def video_kareleri(videolar: str, ogretmen: str, cikis: str) -> tuple[int, int]:
    import cv2
    from ultralytics import YOLO

    ogr = YOLO(ogretmen)
    vids = [v for v in sorted(glob.glob(f"{videolar}/*")) if not os.path.basename(v).startswith(AYRILAN)]
    n_tr = n_val = 0
    for vi, v in enumerate(vids):
        cap = cv2.VideoCapture(v)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        adim = max(1, int(fps * 0.3))
        vad = f"{vi:02d}_" + os.path.splitext(os.path.basename(v))[0][:16]
        for j in range(0, n, adim):
            cap.set(cv2.CAP_PROP_POS_FRAMES, j)
            ok, f = cap.read()
            if not ok:
                break
            r = ogr.predict(f, imgsz=960, conf=0.30, verbose=False)[0]
            if len(r.boxes) == 0:
                continue
            sat = "".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in r.boxes.xywhn.tolist())
            ad = f"oz_{vad}_{j:05d}"
            bol = "val" if random.random() < 0.12 else "train"
            cv2.imwrite(f"{cikis}/{bol}/images/{ad}.jpg", f)
            open(f"{cikis}/{bol}/labels/{ad}.txt", "w").write(sat)
            if bol == "val":
                n_val += 1
                continue
            n_tr += 1
            for k in range(1, 4):
                os.symlink(f"{ad}.jpg", f"{cikis}/train/images/{ad}_k{k}.jpg")
                shutil.copy(f"{cikis}/train/labels/{ad}.txt", f"{cikis}/train/labels/{ad}_k{k}.txt")
    return n_tr, n_val


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--veri", required=True, help="veri_hazirla.py çıktısı (train/ val/)")
    ap.add_argument("--videolar", required=True, help="kendi İHA videolarımızın klasörü")
    ap.add_argument("--ogretmen", required=True, help="SiLU'lu ince ayarlı model (best.pt)")
    ap.add_argument("--cikis", default="relu_veri")
    ap.add_argument("--proje", default="runs")
    ap.add_argument("--epok", type=int, default=60)
    ap.add_argument("--boyut", type=int, default=416)
    a = ap.parse_args()

    random.seed(1)
    shutil.rmtree(a.cikis, ignore_errors=True)
    for b in ("train", "val"):
        os.makedirs(f"{a.cikis}/{b}/images")
        os.makedirs(f"{a.cikis}/{b}/labels")
    ana_veri(a.veri, "train", 7000, f"{a.cikis}/train")
    ana_veri(a.veri, "val", 800, f"{a.cikis}/val")
    n_tr, n_val = video_kareleri(a.videolar, a.ogretmen, a.cikis)
    yol = os.path.abspath(a.cikis)
    open(f"{yol}/data.yaml", "w").write(
        f"path: {yol}\ntrain: train/images\nval: val/images\nnc: 2\nnames: [drone, bird]\n")
    print(f"kendi video kareleri: eğitim {n_tr} (x4), doğrulama {n_val}")

    import torch.nn as nn
    from ultralytics import YOLO
    from ultralytics.nn.modules import conv

    conv.Conv.default_act = nn.ReLU()
    m = YOLO("yolov8n.yaml").load(a.ogretmen)

    def denetle(tr):
        akt = {type(x.act).__name__ for x in tr.model.modules() if isinstance(x, conv.Conv)}
        print("etkinleştirmeler:", akt, flush=True)
        if "SiLU" in akt:
            raise SystemExit("SiLU kaldı: 8 bit TIDL'de C7x açılmaz")

    m.add_callback("on_train_start", denetle)
    m.train(data=f"{yol}/data.yaml", epochs=a.epok, patience=15, imgsz=a.boyut, batch=96, workers=8,
            lr0=0.004, cos_lr=True, warmup_epochs=2, close_mosaic=8, scale=0.6, degrees=5,
            project=a.proje, name="skyguard_relu", exist_ok=True, plots=False)


if __name__ == "__main__":
    main()
