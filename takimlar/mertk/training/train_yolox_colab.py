#!/usr/bin/env python3
"""
SigmaFOD-TileNPU — Google Colab / Kaggle (CUDA T4/P100) YOLOX-Nano-TI-Lite COCO Donusturucu & Exp Uretici.
TI AM67A C7x-MMA NPU dostu mimari: conv_focus=True, split_max_pool_kernel=True, depthwise=False, act='relu'.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

CLASSES = ["bolt_nut", "washer", "wire_metal", "clamp_tool", "plastic_debris", "stone_fod"]


def yolo_split_to_coco_json(img_dir: Path, lbl_dir: Path, out_json: Path) -> None:
    images = []
    annotations = []
    ann_id = 1
    categories = [{"id": i, "name": name} for i, name in enumerate(CLASSES)]

    for img_id, img_path in enumerate(sorted(img_dir.glob("*.jpg")), 1):
        with Image.open(img_path) as im:
            w, h = im.size
        images.append({"id": img_id, "file_name": img_path.name, "width": w, "height": h})

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = (cx - bw * 0.5) * w
            y1 = (cy - bh * 0.5) * h
            pw = bw * w
            ph = bh * h
            if pw <= 1.0 or ph <= 1.0:
                continue
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id,
                    "bbox": [round(x1, 2), round(y1, 2), round(pw, 2), round(ph, 2)],
                    "area": round(pw * ph, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"images": images, "annotations": annotations, "categories": categories}),
        encoding="utf-8",
    )
    print(f"COCO JSON yazildi: {out_json} ({len(images)} goruntu, {len(annotations)} etiket)")


def write_exp_file(out_path: Path, data_dir: str, max_epoch: int = 40) -> None:
    exp_code = f'''#!/usr/bin/env python3
import os
import torch.nn as nn
from yolox.exp import Exp as MyExp

class Exp(MyExp):
    def __init__(self):
        super().__init__()
        self.depth = 0.33
        self.width = 0.25
        self.act = "relu"
        self.input_size = (416, 416)
        self.test_size = (416, 416)
        self.random_size = (10, 16)
        self.mosaic_scale = (0.5, 1.5)
        self.mosaic_prob = 0.5
        self.enable_mixup = False
        self.num_classes = {len(CLASSES)}
        self.data_dir = "{data_dir}"
        self.train_ann = "instances_train.json"
        self.val_ann = "instances_val.json"
        self.train_name = "train"
        self.val_name = "val"
        self.max_epoch = {max_epoch}
        self.no_aug_epochs = 8
        self.warmup_epochs = 3
        self.basic_lr_per_img = 0.01 / 64.0
        self.data_num_workers = 2
        self.eval_interval = 5
        self.exp_name = "yolox_nano_ti_lite_fod"

    def get_model(self, sublinear=False):
        def init_yolo(M):
            for m in M.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eps = 1e-3
                    m.momentum = 0.03

        if "model" not in self.__dict__:
            from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
            in_channels = [256, 512, 1024]
            # TI AM67A C7x-MMA NPU native ayarlari:
            # conv_focus=True (Slice yok), split_max_pool_kernel=True (5x5 MaxPool), depthwise=False
            backbone = YOLOPAFPN(
                self.depth, self.width, in_channels=in_channels,
                act=self.act, depthwise=False, conv_focus=True, split_max_pool_kernel=True
            )
            head = YOLOXHead(self.num_classes, self.width, in_channels=in_channels, act=self.act, depthwise=False)
            self.model = YOLOX(backbone, head)

        self.model.apply(init_yolo)
        self.model.head.initialize_biases(1e-2)
        return self.model
'''
    out_path.write_text(exp_code, encoding="utf-8")
    print(f"TI-Lite YOLOX-Nano Exp dosyasi yazildi: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOX-Nano-TI-Lite COCO donusturucu ve Exp uretici")
    parser.add_argument("--yolo-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("datasets/fod"))
    parser.add_argument("--exp-out", type=Path, default=Path("training/yolox_nano_lite_fod_exp.py"))
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    for split in ("train", "val"):
        img_src = args.yolo_root / split / "images"
        lbl_src = args.yolo_root / split / "labels"
        # edgeai-yolox COCODataset train2017/val2017 dizin isimlerini arar
        for alias in (split, f"{split}2017"):
            link_dst = args.out / alias
            link_dst.parent.mkdir(parents=True, exist_ok=True)
            if link_dst.is_symlink() or link_dst.exists():
                link_dst.unlink()
            link_dst.symlink_to(img_src.resolve())
        yolo_split_to_coco_json(
            img_src, lbl_src, args.out / "annotations" / f"instances_{split}.json"
        )
    write_exp_file(args.exp_out, str(args.out.resolve()), max_epoch=args.epochs)


if __name__ == "__main__":
    main()
