import json, os, sys
from PIL import Image

def convert(img_dir, lbl_dir, out_path, names=("smoke", "fire")):
    categories = [{"id": i + 1, "name": n} for i, n in enumerate(names)]
    images, annotations, ann_id, skipped = [], [], 1, 0
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    for img_id, fname in enumerate(files, start=1):
        with Image.open(os.path.join(img_dir, fname)) as im:
            w, h = im.size
        images.append({"id": img_id, "file_name": fname, "width": w, "height": h})
        lbl = os.path.join(lbl_dir, os.path.splitext(fname)[0] + ".txt")
        if not os.path.exists(lbl):
            continue
        with open(lbl) as f:
            for line in f:
                p = line.split()
                if len(p) != 5:
                    continue
                c = int(p[0]); xc, yc, bw, bh = map(float, p[1:])
                x1 = max(0.0, (xc - bw / 2) * w); y1 = max(0.0, (yc - bh / 2) * h)
                x2 = min(float(w), (xc + bw / 2) * w); y2 = min(float(h), (yc + bh / 2) * h)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    skipped += 1
                    continue
                annotations.append({"id": ann_id, "image_id": img_id, "category_id": c + 1,
                                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                                    "area": round((x2 - x1) * (y2 - y1), 2), "iscrowd": 0})
                ann_id += 1
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"info": {"description": "D-Fire"}, "licenses": [], "images": images, "annotations": annotations, "categories": categories}, f)
    print(f"{out_path}: {len(images)} goruntu, {len(annotations)} kutu, {skipped} gecersiz kutu atlandi")

if __name__ == "__main__":
    root = sys.argv[1]
    for split, name in (("train", "train"), ("test", "val")):
        convert(os.path.join(root, split, "images"), os.path.join(root, split, "labels"),
                os.path.join(root, "annotations", f"instances_{name}.json"))
