import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

perVideo, stepSec, conf, emptyShare = 700, 0.4, 0.45, 0.08


def copyBase(base, out):
    for split, name in (("train", "train"), ("valid", "val")):
        for kind in ("images", "labels"):
            target = out / kind / name
            target.mkdir(parents=True, exist_ok=True)
            for f in (base / split / kind).iterdir(): shutil.copy2(f, target / f"rf_{f.name}")


def label(teacher, path, tag, out):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step, index, kept = max(1, round(fps * stepSec)), 0, 0
    while kept < perVideo:
        ok, frame = cap.read()
        if not ok: break
        index += 1
        if index % step: continue
        if frame.shape[1] > 1280: frame = cv2.resize(frame, (1280, round(frame.shape[0] * 1280 / frame.shape[1])), interpolation=cv2.INTER_AREA)
        boxes = teacher.predict(frame, imgsz=960, conf=conf, verbose=False)[0].boxes
        if not len(boxes) and random.random() > emptyShare: continue
        split = "val" if index % (step * 10) == 0 else "train"
        name = f"{tag}_{index:06d}"
        cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lines = [f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in boxes.xywhn.tolist()]
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
        kept += 1
    cap.release()
    print(tag, "kare", kept, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Dedektör eğitim kümesini kurar: etiketli temel küme (Roboflow plate-detection-vh2rk v2, YOLO biçimi) + "
                                                 "videolardan öğretmen modelle sözde etiketlenmiş kareler (0,4 sn'de bir, video başına en çok 700 kare)")
    parser.add_argument("--taban", required=True, help="temel veri kümesi kökü (train/ ve valid/ altında images + labels)")
    parser.add_argument("--ogretmen", required=True, help="öğretmen plaka dedektörü ağırlığı (.pt)")
    parser.add_argument("--cikti", required=True, help="eğitim kümesinin yazılacağı klasör")
    parser.add_argument("videolar", nargs="*", help="sözde etiketlenecek videolar")
    args = parser.parse_args(argv)
    random.seed(7)
    out = Path(args.cikti)
    if out.exists(): shutil.rmtree(out)
    copyBase(Path(args.taban), out)
    teacher = YOLO(args.ogretmen)
    for path in map(Path, args.videolar):
        if path.exists(): label(teacher, path, path.stem.replace(" ", "_")[:24], out)
        else: print("yok:", path, flush=True)
    (out / "data.yaml").write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnc: 1\nnames: ['plaka']\n", encoding="utf-8")
    for split in ("train", "val"): print(split, len(list((out / "images" / split).iterdir())), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
