#!/usr/bin/env python3
"""Few-shot AUROC on the held-out VisA categories, with a selectable feature source (PC).

    python3 training/eval_fewshot_pc.py --splits data/splits.json --features torch-resnet18
    python3 training/eval_fewshot_pc.py --splits data/splits.json --features torch-student --ckpt runs/best.pt
    python3 training/eval_fewshot_pc.py --splits data/splits.json --features torch-teacher --teacher-proj random
    python3 training/eval_fewshot_pc.py --splits data/splits.json --features onnx-cpu  --model model
    python3 training/eval_fewshot_pc.py --splits data/splits.json --features onnx-tidl --model model   # x86 INT8 emulation
    sudo python3 training/eval_fewshot_pc.py --features board-tidl --model model --visa-root data/visa_holdout  # on the board

Uses the board's own code (src/gosterogret) for memory, scoring and AUROC.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from data import imread, load_splits, preprocess
from gosterogret import Config, MemoryBank, anomaly_map, auroc, image_score

KS = (5, 10, 20)
POLICIES = ("all", "random", "novelty")


def greedy_coreset(feats, n, seed=0):
    """PatchCore greedy (k-center) coreset selection, reference policy."""
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(feats)))]
    d = ((feats - feats[idx[0]]) ** 2).sum(1)
    for _ in range(n - 1):
        i = int(d.argmax())
        idx.append(i)
        d = np.minimum(d, ((feats - feats[i]) ** 2).sum(1))
    return feats[np.sort(idx)]


def evaluate(extract, splits, cfg: Config, ks=KS, policies=("novelty",), max_test=None, log=print):
    """extract(list of BGR images) -> list of (N, D) arrays. Returns nested results dict."""
    res = {}
    for cat, s in splits["holdout_sets"].items():
        refs = s["ref"][: max(ks)]
        test = s["test"][:max_test] if max_test else s["test"]
        log(f"{cat}: extracting {len(refs)} references + {len(test)} test images ...")
        ref_f = extract([imread(p) for p in refs])
        test_f, labels = [], []
        for i in range(0, len(test), 32):
            chunk = test[i:i + 32]
            test_f += extract([imread(p) for p, _ in chunk])
            labels += [l for _, l in chunk]
        for pol in policies:
            for k in ks:
                t0 = time.perf_counter()
                if pol == "coreset":
                    allf = np.concatenate(ref_f[:k])
                    bank = MemoryBank(cfg.emb_dim, len(allf), "all", cfg.seed)
                    bank.add_image(greedy_coreset(allf, min(cfg.bank_max, len(allf)), cfg.seed))
                else:
                    bank = MemoryBank(cfg.emb_dim, cfg.bank_max, pol, cfg.seed)
                    for f in ref_f[:k]:
                        bank.add_image(f)
                build = time.perf_counter() - t0
                scores = [image_score(anomaly_map(bank.min_dists(f), cfg.map_size, cfg.blur_sigma), cfg.topk)
                          for f in test_f]
                a = auroc(scores, labels)
                res.setdefault(pol, {}).setdefault(k, {})[cat] = {"auroc": a, "bank": len(bank),
                                                                 "build_s": build}
                log(f"  {cat:12s} {pol:8s} K={k:2d} AUROC={a:.4f} bank={len(bank)} build={build:.2f}s")
    summary = {pol: {k: float(np.mean([v["auroc"] for v in byk[k].values()])) for k in byk}
               for pol, byk in res.items()}
    return res, summary


def torch_extractor(net, device, batch=16):
    import torch

    def extract(images):
        out = []
        for i in range(0, len(images), batch):
            x = np.concatenate([preprocess(im, Config()) for im in images[i:i + batch]])
            with torch.no_grad():
                y = net(torch.from_numpy(x).to(device)).float().cpu().numpy()
            b, d, h, w = y.shape
            out += [np.ascontiguousarray(y[j].reshape(d, h * w).T) for j in range(b)]
        return out
    return extract


def teacher_net(proj_spec, emb_dim, seed=0):
    """Teacher (WideResNet50-2, 1536-d) followed by a projection to emb_dim: "random" (fixed
    Gaussian, distance-preserving) or the path of a projection.pt written by train_distill.py."""
    import torch
    import torch.nn as nn
    from models import Projection, Teacher
    if proj_spec == "random":
        g = torch.Generator().manual_seed(seed)
        proj = Projection(torch.zeros(1536), torch.randn(1536, emb_dim, generator=g) / emb_dim ** 0.5, 1.0)
    else:
        st = torch.load(proj_spec, map_location="cpu")
        proj = Projection(st["mean"], st["W"], st["scale"])
    return nn.Sequential(Teacher(), proj)


def onnx_extractor(model_dir, tidl):
    import onnxruntime as ort
    import os
    meta = json.loads((Path(model_dir) / "model.json").read_text())
    cfg = Config.from_model_json(Path(model_dir) / "model.json")
    onnx_path = str(Path(model_dir) / meta.get("onnx", "student.onnx"))
    if tidl:   # x86 emulation of the compiled INT8 network (TI onnxruntime, TIDL_TOOLS_PATH set)
        opts = {"artifacts_folder": str(Path(model_dir) / meta.get("artifacts", "artifacts")),
                "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"], "debug_level": 0}
        sess = ort.InferenceSession(onnx_path, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                    provider_options=[opts, {}])
    else:
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    def extract(images):
        out = []
        for im in images:
            y = sess.run(None, {name: preprocess(im, cfg)})[0]
            d, h, w = y.shape[1:]
            out.append(np.ascontiguousarray(y.reshape(d, h * w).T, dtype=np.float32))
        return out
    return extract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits.json")
    ap.add_argument("--features", required=True,
                    choices=("torch-resnet18", "torch-student", "torch-teacher", "onnx-cpu", "onnx-tidl",
                             "board-tidl"))
    ap.add_argument("--visa-root", help="VisA folder on this machine, if it differs from splits.json "
                                        "(e.g. the held-out copy on the board)")
    ap.add_argument("--ckpt", help="student checkpoint for torch-student")
    ap.add_argument("--teacher-proj", default="random",
                    help="torch-teacher: 'random' or a projection.pt from train_distill.py")
    ap.add_argument("--model", default=str(Path(__file__).resolve().parents[1] / "model"))
    ap.add_argument("--policies", default="novelty", help="comma list of all,random,novelty,coreset")
    ap.add_argument("--max-test", type=int, default=None)
    ap.add_argument("--json", help="write results here")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)   # progress shows up immediately, also through tee

    if a.features.startswith("torch"):
        import torch
        from models import ResNet18Baseline, Student
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if a.features == "torch-resnet18":
            net = ResNet18Baseline()
        elif a.features == "torch-teacher":
            net = teacher_net(a.teacher_proj, Config().emb_dim)
        else:
            net = Student(pretrained=False)
            net.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
        extract = torch_extractor(net.eval().to(device), device)
    elif a.features == "board-tidl":   # on the board itself (needs sudo): the real C7x, not emulation
        from gosterogret.features import FeatureExtractor
        fx = FeatureExtractor(a.model, mode="tidl")
        extract = lambda images: [fx.extract(im) for im in images]   # noqa: E731
    else:
        extract = onnx_extractor(a.model, tidl=a.features == "onnx-tidl")

    splits = load_splits(a.splits)
    if a.visa_root:
        old = splits["visa_root"].rstrip("/") + "/"
        new = str(Path(a.visa_root).resolve()) + "/"
        for s in splits["holdout_sets"].values():
            s["ref"] = [p.replace(old, new, 1) for p in s["ref"]]
            s["test"] = [[p.replace(old, new, 1), l] for p, l in s["test"]]
    # torch sources run at the default 256 input; ONNX and board models carry their own size
    cfg = Config() if a.features.startswith("torch") else Config.from_model_json(Path(a.model) / "model.json")
    res, summary = evaluate(extract, splits, cfg, KS, a.policies.split(","), a.max_test)
    print("\nmean AUROC over held-out categories")
    for pol, byk in summary.items():
        print(f"  {a.features:15s} {pol:8s} " + "  ".join(f"K={k}: {v:.4f}" for k, v in byk.items()))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"features": a.features, "per_category": res,
                                            "summary": summary}, indent=1) + "\n")


if __name__ == "__main__":
    main()
