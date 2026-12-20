#!/usr/bin/env python3
"""Reference augmentation and memory-size experiments (PC, float teacher, GPU).

Teaching adds each reference image and, depending on --augs, rotated or flipped copies of it, so
the memory also covers parts seen at other orientations (screws lie in any direction). Scoring
uses the board's own code (MemoryBank, anomaly_map, image_score), so only the features differ
from the board (float here, INT8 there).

Decisions are made on the held-out VisA categories (splits.json). The test set is evaluated only
to report before/after, never to tune.

    python3 training/eval_augment_pc.py --splits data/splits.json --test-set test-seti \
        --augs none,rot90,rot45,flip --bank-max 4096,2048 --json runs/augment.json
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from data import imread, load_splits, preprocess
from eval_fewshot_pc import teacher_net
from gosterogret import Config, MemoryBank, anomaly_map, auroc, image_score

KS = (5, 10, 20)


def rotate(img, angle):
    if angle % 90 == 0:
        k = (angle // 90) % 4
        return img if k == 0 else cv2.rotate(img, (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180,
                                                   cv2.ROTATE_90_CLOCKWISE)[k - 1])
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


# extra copies added for every reference (the original is always added first)
AUGS = {
    "none": [],
    "rot90": [lambda im, a=a: rotate(im, a) for a in (90, 180, 270)],
    "rot45": [lambda im, a=a: rotate(im, a) for a in (45, 90, 135, 180, 225, 270, 315)],
    "flip": [lambda im: im[:, ::-1], lambda im: im[::-1]],
}


def visa_sets(splits_path):
    s = load_splits(splits_path)
    return {c: {"ref": v["ref"][:max(KS)], "query": [(p, int(l)) for p, l in v["test"]]}
            for c, v in s["holdout_sets"].items()}


def testset_sets(root: Path):
    sets = defaultdict(lambda: {"ref": [], "query": []})
    with open(root / "etiketler.csv", newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["dosya_adi"])
    for r in rows:
        p = str(root / "ornekler" / r["dosya_adi"])
        if r["bolum"] == "referans":
            sets[r["urun"]]["ref"].append(p)
        else:
            sets[r["urun"]]["query"].append((p, int(r["etiket"])))
    return dict(sets)


class Extractor:
    def __init__(self, cfg, device):
        self.cfg, self.device = cfg, device
        self.net = teacher_net("random", cfg.emb_dim).eval().to(device)

    @torch.no_grad()
    def __call__(self, images, batch=16):
        out = []
        for i in range(0, len(images), batch):
            x = np.concatenate([preprocess(im, self.cfg) for im in images[i:i + batch]])
            y = self.net(torch.from_numpy(x).to(self.device)).float().cpu().numpy()
            b, d, h, w = y.shape
            out += [np.ascontiguousarray(y[j].reshape(d, h * w).T) for j in range(b)]
        return out


def run(sets, ext, cfg, augs, bank_sizes, log):
    res = {}
    for name, s in sets.items():
        refs = [imread(p) for p in s["ref"]]
        q_feats, labels = [], []
        for i in range(0, len(s["query"]), 32):
            chunk = s["query"][i:i + 32]
            q_feats += ext([imread(p) for p, _ in chunk])
            labels += [l for _, l in chunk]
        for aug in augs:
            # per reference: [original, copies...]
            ref_feats = [ext([im] + [t(im) for t in AUGS[aug]]) for im in refs]
            for bmax in bank_sizes:
                for k in KS:
                    bank = MemoryBank(cfg.emb_dim, bmax, cfg.bank_policy, cfg.seed)
                    t0 = time.perf_counter()
                    for f in ref_feats[:k]:                 # originals first: they set the threshold
                        bank.add_image(f[0])
                    for f in ref_feats[:k]:
                        for g in f[1:]:
                            bank.add_image(g)
                    build = time.perf_counter() - t0
                    scores = [image_score(anomaly_map(bank.min_dists(f), cfg.map_size, cfg.blur_sigma), cfg.topk)
                              for f in q_feats]
                    a = auroc(scores, labels)
                    res.setdefault(aug, {}).setdefault(str(bmax), {}).setdefault(str(k), {})[name] = \
                        {"auroc": a, "bank": len(bank), "build_s": round(build, 3)}
                    log(f"  {name:11s} aug={aug:5s} bank_max={bmax} K={k:2d} AUROC={a:.4f} bank={len(bank)}")
    return res


def summarize(title, res, log):
    log(f"\n{title}: mean AUROC (K=5 / 10 / 20), K=10 per item")
    for aug, by_b in res.items():
        for bmax, by_k in by_b.items():
            means = [np.mean([v["auroc"] for v in by_k[str(k)].values()]) for k in KS]
            per = "  ".join(f"{n}={v['auroc']:.3f}" for n, v in sorted(by_k["10"].items()))
            log(f"  aug={aug:5s} bank_max={bmax}: {means[0]:.4f} / {means[1]:.4f} / {means[2]:.4f}   {per}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--test-set", type=Path, help="also report on this test-seti/ (never used to decide)")
    ap.add_argument("--augs", default="none,rot90,rot45,flip")
    ap.add_argument("--bank-max", default="4096,2048")
    ap.add_argument("--input-size", type=int, default=256,
                    help="network input side; the feature map is input/8 (the board model uses 256)")
    ap.add_argument("--json", help="write results here")
    a = ap.parse_args()

    cfg = Config().replace(input_size=a.input_size, map_size=a.input_size // 8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ext = Extractor(cfg, device)
    augs = a.augs.split(",")
    sizes = [int(b) for b in a.bank_max.split(",")]
    out = {"augs": augs, "bank_max": sizes, "policy": cfg.bank_policy, "input_size": cfg.input_size}
    out["visa_holdout"] = run(visa_sets(a.splits), ext, cfg, augs, sizes, print)
    if a.test_set:
        out["test_set"] = run(testset_sets(a.test_set), ext, cfg, augs, sizes, print)
    summarize("VisA held-out (decision)", out["visa_holdout"], print)
    if a.test_set:
        summarize("test set (report only)", out["test_set"], print)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
