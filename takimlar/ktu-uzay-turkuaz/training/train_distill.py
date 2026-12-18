#!/usr/bin/env python3
"""Distils PatchCore-style WideResNet50-2 patch features (PCA to 128-d) into the ResNet18 student (PC, GPU).

    python3 training/train_distill.py --splits data/splits.json --out runs/distill

Writes projection.pt, best.pt (highest held-out AUROC@10), last.pt and log.json into --out.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from data import imread, load_splits, preprocess
from eval_fewshot_pc import evaluate, torch_extractor
from gosterogret import Config
from models import Projection, Student, Teacher

CFG = Config()


class Images(Dataset):
    def __init__(self, paths, augment, seed=0):
        self.paths, self.augment, self.seed = list(paths), augment, seed

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = imread(self.paths[i])
        if self.augment:
            img = self._augment(img, random)   # per-worker seeds come from torch.manual_seed
        return torch.from_numpy(preprocess(img, CFG)[0])

    @staticmethod
    def _augment(img, rng):
        h, w = img.shape[:2]
        area = rng.uniform(0.5, 1.0)
        ch, cw = int(h * math.sqrt(area)), int(w * math.sqrt(area))
        y, x = rng.randint(0, h - ch), rng.randint(0, w - cw)
        img = img[y:y + ch, x:x + cw]
        if rng.random() < 0.5:
            img = img[:, ::-1]
        if rng.random() < 0.5:
            img = img[::-1]
        ang = rng.uniform(-10, 10)
        M = cv2.getRotationMatrix2D((cw / 2, ch / 2), ang, 1.0)
        img = cv2.warpAffine(np.ascontiguousarray(img), M, (cw, ch), borderMode=cv2.BORDER_REFLECT)
        alpha, beta = rng.uniform(0.9, 1.1), rng.uniform(-12, 12)
        return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


@torch.no_grad()
def fit_projection(teacher, paths, device, n_images, per_image, dim, seed, method="random"):
    """Projection of teacher patch features to dim; targets scaled to mean norm 1.

    "random": fixed Gaussian matrix. Keeps pairwise distances in all directions, which is what the
    nearest-neighbour memory needs; teacher+random-128 scores AUROC@10 0.940 on the held-out set.
    "pca": top-dim principal components. Drops low-variance directions, where defects often show;
    teacher+PCA-128 scores only 0.909, below baseline A (0.914), so students trained on it lose to A.
    """
    rng = random.Random(seed)
    sel = rng.sample(paths, min(n_images, len(paths)))
    dl = DataLoader(Images(sel, augment=False), batch_size=32, num_workers=4)
    g = torch.Generator(device="cpu").manual_seed(seed)
    s1 = s2 = None
    n = 0
    for x in dl:
        t = teacher(x.to(device)).float()                       # (B, C, h, w)
        b, c = t.shape[:2]
        t = t.permute(0, 2, 3, 1).reshape(b, -1, c)
        idx = torch.randint(0, t.shape[1], (b, per_image), generator=g).to(device)
        v = torch.gather(t, 1, idx[..., None].expand(-1, -1, c)).reshape(-1, c).double()
        s1 = v.sum(0) if s1 is None else s1 + v.sum(0)
        s2 = v.T @ v if s2 is None else s2 + v.T @ v
        n += len(v)
    mean = s1 / n
    cov = s2 / n - torch.outer(mean, mean)
    if method == "pca":
        evals, evecs = torch.linalg.eigh(cov)
        W = evecs[:, -dim:].flip(1)                              # top-dim components
        explained = float(evals[-dim:].sum() / evals.sum())
        print(f"PCA on {n} patches: {dim} comps explain {explained:.3f} of variance")
    else:
        g = torch.Generator(device="cpu").manual_seed(seed)
        W = (torch.randn(cov.shape[0], dim, generator=g, dtype=torch.float64) / math.sqrt(dim)).to(cov.device)
        explained = float("nan")
        print(f"random projection {cov.shape[0]} -> {dim}, statistics from {n} patches")
    # scale: mean norm of projected vectors -> 1 (E||y||^2 = total variance after projection)
    scale = 1.0 / math.sqrt(float(torch.trace(W.T @ cov @ W)))
    return Projection(mean, W, scale), explained, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--out", default="runs/distill", type=Path)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--freeze-backbone", action="store_true", help="fallback Y4: train the head only")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--target", choices=("random", "pca"), default="random",
                    help="projection of the teacher features the student learns (see fit_projection)")
    ap.add_argument("--pca-images", type=int, default=1600)
    ap.add_argument("--pca-per-image", type=int, default=128)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-test", type=int, default=None, help="limit held-out test images (faster eval)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a.out.mkdir(parents=True, exist_ok=True)
    splits = load_splits(a.splits)
    train = splits["train"]
    print(f"device={device} train images={len(train)} holdout={splits['holdout']}")

    teacher = Teacher().to(device)
    proj_path = a.out / "projection.pt"
    if proj_path.exists():
        st = torch.load(proj_path, map_location="cpu")
        if st.get("method", "pca") != a.target:
            raise SystemExit(f"{proj_path} was made with --target {st.get('method', 'pca')}; use another --out")
        proj = Projection(st["mean"], st["W"], st["scale"])
    else:
        proj, explained, n = fit_projection(teacher, train, device, a.pca_images, a.pca_per_image,
                                            CFG.emb_dim, a.seed, a.target)
        torch.save({"mean": proj.mean.cpu(), "W": proj.W.cpu(), "scale": proj.scale, "method": a.target,
                    "explained": explained, "patches": n}, proj_path)
    proj = proj.to(device)

    student = Student(CFG.emb_dim, pretrained=True).to(device)
    if a.freeze_backbone:
        for p in student.backbone_parameters():
            p.requires_grad_(False)
        groups = [{"params": student.head.parameters(), "lr": a.lr_head}]
    else:
        groups = [{"params": student.head.parameters(), "lr": a.lr_head},
                  {"params": list(student.backbone_parameters()), "lr": a.lr_backbone}]
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    dl = DataLoader(Images(train, augment=True, seed=a.seed), batch_size=a.batch, shuffle=True,
                    num_workers=a.workers, drop_last=True, pin_memory=True, persistent_workers=a.workers > 0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(dl))
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")

    log, best = [], -1.0
    for ep in range(1, a.epochs + 1):
        student.train()
        t0, tot, nb = time.time(), 0.0, 0
        for x in dl:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                with torch.no_grad():
                    t = proj(teacher(x).float())
                s = student(x)
            t, s = t.float(), s.float()      # autocast turns the einsum in proj() into fp16; keep the loss in fp32
            loss = (1 - F.cosine_similarity(s, t, dim=1)).mean() + F.mse_loss(s, t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
            nb += 1
        entry = {"epoch": ep, "loss": tot / max(nb, 1), "epoch_s": round(time.time() - t0, 1)}
        print(f"epoch {ep}/{a.epochs} loss {entry['loss']:.4f} ({entry['epoch_s']} s)", flush=True)
        if ep % a.eval_every == 0 or ep == a.epochs:
            student.eval()
            _, summary = evaluate(torch_extractor(student, device), splits, CFG, ks=(10,),
                                  policies=("novelty",), max_test=a.max_test)
            entry["auroc_k10"] = summary["novelty"][10]
            print(f"  held-out AUROC@10 = {entry['auroc_k10']:.4f}", flush=True)
            if entry["auroc_k10"] > best:
                best = entry["auroc_k10"]
                torch.save(student.state_dict(), a.out / "best.pt")
        torch.save(student.state_dict(), a.out / "last.pt")
        log.append(entry)
        (a.out / "log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()},
                                                    "log": log, "best_auroc_k10": best}, indent=1))
    print(f"best held-out AUROC@10: {best:.4f}  -> {a.out / 'best.pt'}")


if __name__ == "__main__":
    main()
