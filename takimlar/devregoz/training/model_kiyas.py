"""U05/U06 comparison and live threshold selection from tahminler.jsonl files (devregoz.evaluate output).

    S=/veri/secili/s02   # labelled session folder incl. siniflar.txt
    python3 training/model_kiyas.py u05 --a ckpt.jsonl --b fp32.jsonl --live-conf 0.40
    python3 training/model_kiyas.py u06 --test-seti $S --a fp32.jsonl --b int8.jsonl
    python3 training/model_kiyas.py esik --test-seti $S --tahmin int8.jsonl

u05: above live_conf every box pairs with one of the same class at IoU >= 0.95, score difference <= 0.02,
at least one pair. u06: mAP50 loss <= 0.03. esik: 0.10..0.80 step 0.05; exact count on board images, then
fewer negative boxes, then micro F1, then the higher threshold. Exit 1 = criterion failed.
Use only s02 here; s03 stays closed until model and threshold are frozen.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from _common import CLASSES, dataset, fail

from devregoz import metrics

NC = len(CLASSES)


def read(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[r["image"]] = np.asarray(r["dets"], np.float64).reshape(-1, 6)
    if not out:
        fail(f"{path} boş")
    return out


def pair_boxes(a: np.ndarray, b: np.ndarray, conf: float):
    """Greedy one-to-one pairs of same-class boxes: (worst IoU, worst score gap, pairs, unmatched).

    A box above conf in one set may pair with one slightly below conf in the other, so a tiny score change
    at the threshold is judged by the score gap and not as a missing box.
    """
    worst_iou, worst_gap, pairs, missing = 1.0, 0.0, 0, 0
    used = np.zeros(len(b), bool)
    for d in a[np.argsort(-a[:, 4], kind="stable")]:
        free = np.where(~used & (b[:, 5] == d[5]))[0]
        ious = metrics.iou_matrix(d[None, :4], b[free, :4])[0] if free.size else np.zeros(0)
        k = int(np.argmax(ious)) if ious.size else -1
        hit = k >= 0 and ious[k] >= 0.5
        relevant = d[4] >= conf or (hit and b[free[k], 4] >= conf)
        if hit:
            used[free[k]] = True
        if not relevant:
            continue
        if not hit:
            missing += 1
            continue
        pairs += 1
        worst_iou = min(worst_iou, float(ious[k]))
        worst_gap = max(worst_gap, abs(float(d[4] - b[free[k], 4])))
    missing += int((~used & (b[:, 4] >= conf)).sum())
    return worst_iou, worst_gap, pairs, missing


def u05(a: dict, b: dict, conf: float) -> dict:
    if a.keys() != b.keys():
        fail("iki tahmin dosyası aynı görüntüleri içermiyor")
    res = [pair_boxes(a[k], b[k], conf) for k in sorted(a)]
    out = {"goruntu": len(res), "en_dusuk_iou": min(r[0] for r in res), "en_buyuk_skor_farki": max(r[1] for r in res),
           "eslesen": sum(r[2] for r in res), "eslesmeyen": sum(r[3] for r in res)}
    out["pass"] = (out["eslesmeyen"] == 0 and out["eslesen"] > 0 and out["en_dusuk_iou"] >= 0.95
                   and out["en_buyuk_skor_farki"] <= 0.02)
    return out


def ordered(samples, preds: dict):
    missing = [s.image.name for s in samples if s.image.name not in preds]
    if missing or len(preds) != len(samples):
        fail(f"tahmin dosyası ile test seti farklı: eksik {missing[:3]}")
    return [preds[s.image.name] for s in samples]


def u06(samples, a: dict, b: dict) -> dict:
    gts = [s.gt for s in samples]
    ap = [metrics.mean_ap(metrics.per_class_ap(ordered(samples, p), gts, NC)) for p in (a, b)]
    return {"map50_a": ap[0], "map50_b": ap[1], "kayip": ap[0] - ap[1], "pass": ap[0] - ap[1] <= 0.03}


def choose_conf(samples, preds: dict) -> dict:
    gts, p = [s.gt for s in samples], ordered(samples, preds)
    rows = []
    for i in range(2, 17):
        conf = round(0.05 * i, 2)
        c, f = metrics.count_metrics(p, gts, NC, conf), metrics.prf(p, gts, NC, conf)
        rows.append({"esik": conf, "sayim_tam_kartli": c["sayim_tam_dogruluk_kartli"] or 0.0,
                     "negatif_fp": c["negatif_fp_goruntu_basi"] or 0.0, "f1": f["f1"] or 0.0})
    best = max(rows, key=lambda r: (r["sayim_tam_kartli"], -r["negatif_fp"], r["f1"], r["esik"]))
    return {"tablo": rows, "secilen": best, "pass": True}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("u05", "u06"):
        p = sub.add_parser(name)
        p.add_argument("--a", type=Path, required=True, help="reference (checkpoint / FP32)")
        p.add_argument("--b", type=Path, required=True, help="candidate (FP32 ONNX / INT8)")
        if name == "u05":
            p.add_argument("--live-conf", type=float, required=True)
        else:
            p.add_argument("--test-seti", type=Path, required=True)
    p = sub.add_parser("esik")
    p.add_argument("--test-seti", type=Path, required=True)
    p.add_argument("--tahmin", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "u05":
        result = u05(read(a.a), read(a.b), a.live_conf)
    else:
        samples = dataset.load(a.test_seti, NC)
        if any(s.session != "s02" for s in samples):
            fail("yalnız s02 kullanılır")
        result = u06(samples, read(a.a), read(a.b)) if a.cmd == "u06" else choose_conf(samples, read(a.tahmin))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
