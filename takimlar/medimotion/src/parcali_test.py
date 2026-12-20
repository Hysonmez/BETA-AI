"""MediMotion YOLOX ile yol bölgesinde örtüşen pencereler üzerinde çıkarım."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def road_windows(w, h):
    """Referans yol pencerelerini tüm kare boyutuna ölçekle ve sağ kenarı kapsa."""
    if w < 1 or h < 1:
        raise ValueError("Görüntü boyutları pozitif olmalı.")
    seen = set()
    for width, top in ((700, 650), (450, 700), (450, 820)):
        lefts = list(range(250, 1900 - width + 1, width // 2))
        lefts.append(1900 - width)
        for left in lefts:
            x0, y0 = round(left * w / 1900), round(top * h / 1150)
            x1 = round((left + width) * w / 1900)
            y1 = round(min(top + width * 3 // 4, 1150) * h / 1150)
            window = (x0, y0, x1, y1)
            if x1 > x0 and y1 > y0 and window not in seen:
                seen.add(window)
                yield window


def classwise_nms(found):
    """Örtüşen çukur ve kasis kutuları birbirini bastırmamalı."""
    keep = []
    for label in (0, 1):
        rows = [row for row in found if row[5] == label]
        if not rows:
            continue
        boxes = [[a, b, x-a, y-b] for a, b, x, y, _, _ in rows]
        indices = cv2.dnn.NMSBoxes(boxes, [row[4] for row in rows], 0.30, 0.30)
        keep.extend(rows[int(k)] for k in np.asarray(indices).ravel())
    return sorted(keep, key=lambda row: row[4], reverse=True)


def detect(session, image):
    if image is None or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Üç kanallı, boş olmayan BGR görüntü gerekli.")
    h, w = image.shape[:2]
    scale = min(w / 1900, h / 1150)
    found = []
    for x0, y0, x1, y1 in road_windows(w, h):
        crop = image[y0:y1, x0:x1]
        if not crop.size:
            continue
        ch, cw = crop.shape[:2]
        r = min(416 / cw, 416 / ch)
        rh, rw = max(1, int(ch * r)), max(1, int(cw * r))
        pad = np.full((416, 416, 3), 114, np.uint8)
        pad[:rh, :rw] = cv2.resize(crop, (rw, rh))
        tensor = np.ascontiguousarray(pad.transpose(2, 0, 1)[None], dtype=np.float32)
        for a, b, x, y, score, label in session.run(None, {"images": tensor})[0]:
            if int(label) in (0, 1) and score > 0.30:
                a, x = np.clip([a / r + x0, x / r + x0], x0, x1)
                b, y = np.clip([b / r + y0, y / r + y0], y0, y1)
                if x > a and y > b:
                    found.append([float(a), float(b), float(x), float(y), float(score), int(label)])
    return classwise_nms(found), scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    results = []
    for i, path in enumerate(args.images, 1):
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Görsel okunamadı: {path}")
        rows, scale = detect(session, image)
        detections = []
        for a, b, x, y, score, label in rows:
            name = ("cukur", "kasis")[label]
            detections.append({"sinif": name, "skor": score, "xyxy": [a, b, x, y]})
            cv2.rectangle(image, (int(a), int(b)), (int(x), int(y)), (0, 0, 255), 3)
            cv2.putText(image, f"{name} {score:.2f}", (int(a), max(20, int(b)-6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        ok, data = cv2.imencode(".jpg", image)
        if not ok:
            raise IOError("Çıktı kodlanamadı.")
        data.tofile(args.output / f"{i:03}_{path.stem}.jpg")
        results.append({"dosya": path.name, "pencere_olcegi": scale, "tespitler": detections})
    (args.output / "tespitler.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
