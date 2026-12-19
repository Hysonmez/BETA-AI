import argparse
import shutil
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

copies, conf, minAspect, maxAspect = 4, 0.3, 1.3, 8.5


def main(argv=None):
    parser = argparse.ArgumentParser(description="İHA kamerası videolarından ek eğitim kareleri: öğretmen model iki ölçekte (512 ve 1280) çalışır, plaka biçimine "
                                                 "uymayan kutular elenir; eğitim kareleri 4 kez yinelenerek ağırlıklandırılır, her 8. kare doğrulamaya ayrılır")
    parser.add_argument("--ogretmen", required=True, help="öğretmen plaka dedektörü ağırlığı (.pt)")
    parser.add_argument("--cikti", required=True, help="hazirla.py ile kurulan eğitim kümesi klasörü")
    parser.add_argument("videolar", nargs="+")
    args = parser.parse_args(argv)
    teacher, out = YOLO(args.ogretmen), Path(args.cikti)
    for path in map(Path, args.videolar):
        cap, index, kept, tag = cv2.VideoCapture(str(path)), 0, 0, "iha_" + path.stem[:28]
        while True:
            ok, frame = cap.read()
            if not ok: break
            index += 1
            if frame.shape[1] > 1280: frame = cv2.resize(frame, (1280, round(frame.shape[0] * 1280 / frame.shape[1])), interpolation=cv2.INTER_AREA)
            shaped = []
            for size in (512, 1280):
                boxes = teacher.predict(frame, imgsz=size, conf=conf, verbose=False)[0].boxes
                for norm, (_, _, pw, ph) in zip(boxes.xywhn.tolist(), boxes.xywh.tolist()):
                    if ph < 7 or pw < 14 or not minAspect <= pw / ph <= maxAspect or pw > 0.85 * frame.shape[1]: continue
                    if any(abs(norm[0] - o[0]) < 0.5 * max(norm[2], o[2]) and abs(norm[1] - o[1]) < 0.5 * max(norm[3], o[3]) for o in shaped): continue
                    shaped.append(norm)
            if not shaped: continue
            lines = "\n".join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for x, y, w, h in shaped)
            val = index % 8 == 0
            for copy in range(1 if val else copies):
                name = f"{tag}_{index:05d}_k{copy}"
                split = "val" if val else "train"
                if copy == 0: cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 93])
                else: shutil.copy2(out / "images" / split / f"{tag}_{index:05d}_k0.jpg", out / "images" / split / f"{name}.jpg")
                (out / "labels" / split / f"{name}.txt").write_text(lines, encoding="utf-8")
            kept += 1
        cap.release()
        print(path.name, "kare", index, "etiketli", kept, flush=True)
    for split in ("train", "val"): print(split, len(list((out / "images" / split).iterdir())), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
