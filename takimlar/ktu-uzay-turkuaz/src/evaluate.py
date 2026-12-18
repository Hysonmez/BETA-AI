#!/usr/bin/env python3
"""Evaluates few-shot anomaly detection on test-seti/ and writes sonuc.json.

For every product and K in {5, 10, 20}: the memory bank is built from the first K reference
(good) images, sorted by name; every query image of that product is scored; image-level AUROC
is computed. The primary metric is the AUROC at K=10 averaged over products.

    python3 src/evaluate.py --test-set test-seti --model model --out out/sonuc.json [--cpu-compare 30]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gosterogret import Config, MemoryBank, anomaly_map, auroc, image_score, percentile  # noqa: E402
from gosterogret.features import FeatureExtractor  # noqa: E402

KS = (5, 10, 20)
PRIMARY_K = 10
METRIC_NAME = f"ortalama_goruntu_AUROC_{PRIMARY_K}_ornek"


def read_labels(test_set: Path):
    rows = []
    with open(test_set / "etiketler.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            name = r["dosya_adi"].strip()
            path = test_set / "ornekler" / name
            if not path.is_file():
                path = test_set / name
            if not path.is_file():
                raise FileNotFoundError(f"listed in etiketler.csv but missing: {name}")
            part = r["bolum"].strip()
            if part not in ("referans", "sorgu"):
                raise ValueError(f"{name}: bolum must be referans or sorgu, got {part!r}")
            rows.append({"name": name, "path": path, "product": r["urun"].strip(),
                         "part": part, "label": int(r["etiket"])})
    rows.sort(key=lambda r: r["name"])
    return rows


def build_bank(cfg: Config, feats_list):
    bank = MemoryBank(cfg.emb_dim, cfg.bank_max, cfg.bank_policy, cfg.seed)
    t0 = time.perf_counter()
    for f in feats_list:
        bank.add_image(f)
    return bank, (time.perf_counter() - t0) * 1000.0


def score(bank: MemoryBank, cfg: Config, feats):
    t0 = time.perf_counter()
    amap = anomaly_map(bank.min_dists(feats), cfg.map_size, cfg.blur_sigma)
    s = image_score(amap, cfg.topk)
    return s, (time.perf_counter() - t0) * 1000.0


def cosine_rows(a, b):
    na = np.linalg.norm(a, axis=1) + 1e-12
    nb = np.linalg.norm(b, axis=1) + 1e-12
    return (a * b).sum(1) / (na * nb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-set", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--mode", default="auto", choices=("auto", "tidl", "cpu"))
    ap.add_argument("--cpu-compare", type=int, default=0, metavar="N",
                    help="also run the network on CPU for N images (speed-up and INT8 deviation)")
    ap.add_argument("--policy", default=None, help="memory policy override (all|random|novelty)")
    a = ap.parse_args()

    fx = FeatureExtractor(a.model, mode=a.mode)
    cfg = fx.cfg if a.policy is None else fx.cfg.replace(bank_policy=a.policy)
    print(f"feature extractor: mode={fx.mode} model={fx.version} policy={cfg.bank_policy}", flush=True)

    rows = read_labels(a.test_set)
    feats, t_pre, t_net, t_ext = {}, [], [], []
    for r in rows:
        img = cv2.imread(str(r["path"]), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"cannot read {r['path']}")
        t0 = time.perf_counter()
        x = fx.preprocess(img)
        t1 = time.perf_counter()
        out = fx.run(x)
        t2 = time.perf_counter()
        d, h, w = out.shape[1:]
        feats[r["name"]] = np.ascontiguousarray(out.reshape(d, h * w).T, dtype=np.float32)
        t_pre.append((t1 - t0) * 1000.0)
        t_net.append((t2 - t1) * 1000.0)
        t_ext.append((time.perf_counter() - t0) * 1000.0)
    print(f"features: {len(rows)} images, extract {np.mean(t_ext):.1f} ms/img", flush=True)

    by_product = defaultdict(lambda: {"ref": [], "query": []})
    for r in rows:
        by_product[r["product"]]["ref" if r["part"] == "referans" else "query"].append(r)
    ext_ms = dict(zip((r["name"] for r in rows), t_ext))

    detail = {"mode": fx.mode, "model_version": fx.version, "policy": cfg.bank_policy, "products": {}}
    aurocs = defaultdict(dict)            # k -> product -> auroc
    teach_s, bank_sizes, search_ms, e2e_ms = defaultdict(list), defaultdict(list), [], []
    for product in sorted(by_product):
        refs, queries = by_product[product]["ref"], by_product[product]["query"]
        labels = [q["label"] for q in queries]
        pd = detail["products"][product] = {"n_ref": len(refs), "n_query": len(queries),
                                            "n_defect": int(sum(labels))}
        for k in KS:
            if len(refs) < k:
                print(f"  {product}: only {len(refs)} references, skipping K={k}")
                continue
            chosen = refs[:k]
            bank, build_ms = build_bank(cfg, [feats[r["name"]] for r in chosen])
            teach_s[k].append((build_ms + sum(ext_ms[r["name"]] for r in chosen)) / 1000.0)
            bank_sizes[k].append(len(bank))
            scores = []
            for q in queries:
                s, t = score(bank, cfg, feats[q["name"]])
                scores.append(s)
                if k == PRIMARY_K:
                    search_ms.append(t)
                    e2e_ms.append(ext_ms[q["name"]] + t)
            if 0 < sum(labels) < len(labels):
                aurocs[k][product] = auroc(scores, labels)
            pd[f"k{k}"] = {"auroc": aurocs[k].get(product), "bank": len(bank),
                           "scores": {q["name"]: round(s, 5) for q, s in zip(queries, scores)}}
        print(f"  {product}: " + ", ".join(
            f"K={k} AUROC={aurocs[k][product]:.4f}" for k in KS if product in aurocs[k]), flush=True)

    if not aurocs[PRIMARY_K]:
        raise SystemExit(f"no product has >= {PRIMARY_K} references and both query classes")

    def mean_auroc(k):
        return round(float(np.mean(list(aurocs[k].values()))), 6)

    extra = {}
    for k in KS:
        if aurocs[k]:
            extra[f"auroc_k{k}"] = mean_auroc(k)
            extra[f"ogretme_suresi_k{k}_sn"] = round(float(np.mean(teach_s[k])), 4)
            extra[f"hafiza_boyutu_k{k}"] = int(round(np.mean(bank_sizes[k])))
    for product, v in sorted(aurocs[PRIMARY_K].items()):
        extra[f"auroc_k{PRIMARY_K}_{product}"] = round(v, 6)
    extra["onislem_ms"] = round(float(np.mean(t_pre)), 3)
    extra["ag_ms"] = round(float(np.mean(t_net)), 3)
    extra["ozellik_cikarma_ms"] = round(float(np.mean(t_ext)), 3)
    extra["hafiza_arama_ms"] = round(float(np.mean(search_ms)), 3)
    extra["hizlandirici_kullanildi"] = 1 if fx.mode == "tidl" else 0
    acc = fx.accelerator_ms()
    if acc is not None:
        extra["hizlandirici_son_ms"] = round(acc, 3)

    if a.cpu_compare > 0:
        sample = rows[:: max(1, len(rows) // a.cpu_compare)][: a.cpu_compare]
        cpu = FeatureExtractor(a.model, mode="cpu")
        cpu_net, cos = [], []
        for r in sample:
            x = cpu.preprocess(cv2.imread(str(r["path"]), cv2.IMREAD_COLOR))
            out = cpu.run(x)
            cpu_net.append(cpu.last_net_ms)
            d, h, w = out.shape[1:]
            cos.append(float(cosine_rows(feats[r["name"]], out.reshape(d, h * w).T).mean()))
        extra["cpu_ag_ms"] = round(float(np.mean(cpu_net)), 3)
        extra["hizlanma_kati_ag"] = round(float(np.mean(cpu_net) / max(np.mean(t_net), 1e-9)), 3)
        extra["hizlandirici_cpu_kosinus"] = round(float(np.mean(cos)), 6)
        print(f"cpu compare: net {extra['cpu_ag_ms']} ms vs {extra['ag_ms']} ms, "
              f"cosine {extra['hizlandirici_cpu_kosinus']}", flush=True)

    result = {
        "metrik_adi": METRIC_NAME,
        "metrik_degeri": mean_auroc(PRIMARY_K),
        "fps": round(1000.0 / float(np.mean(e2e_ms)), 3),
        "gecikme_ort_ms": round(float(np.mean(e2e_ms)), 3),
        "gecikme_p95_ms": round(percentile(e2e_ms, 95), 3),
        "ornek_sayisi": len(rows),
        "ek_metrikler": extra,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (a.out.parent / "detay.json").write_text(json.dumps(detail, ensure_ascii=False, indent=1) + "\n",
                                             encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
