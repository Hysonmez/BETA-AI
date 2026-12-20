"""Test kümesi değerlendirmesi: mAP + boyuta/mesafeye göre yakalama + boş karelerde yanlış alarm + ONNX süresi.
Eşik (conf) doğrulama kümesinde F1'i en yükseklten seçilir; test yalnızca son ölçüm içindir."""
import json, time, sys
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
from ultralytics import YOLO

RUN = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "runs" / "iha_v1")
DS = Path(__file__).resolve().parent / "dataset"
W, H = 640, 360
meta = {m["name"]: m for m in json.load(open(DS / "meta.json"))}
model = YOLO(str(RUN / "weights" / "best.pt"))

def gt_boxes(name):
    out = []
    for l in meta[name]["labels"]:
        out.append(dict(x0=(l["cx"] - l["w"] / 2) * W, y0=(l["cy"] - l["h"] / 2) * H, x1=(l["cx"] + l["w"] / 2) * W, y1=(l["cy"] + l["h"] / 2) * H, px=l["px"], d=l["d"], kind=l["kind"]))
    return out
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0
def predict(split):
    files = sorted((DS / "images" / split).glob("*.jpg")); res = {}
    for i in range(0, len(files), 16):
        for f, r in zip(files[i:i + 16], model.predict([str(x) for x in files[i:i + 16]], imgsz=640, conf=0.05, iou=0.5, verbose=False, device="cpu")):
            res[f.stem] = [(*b.xyxy[0].tolist(), float(b.conf)) for b in r.boxes]
    return res
def match(preds, conf, iou_thr=0.3):
    tp = fp = fn = 0; rows = []; fp_neg = 0; n_neg = 0
    for name, P in preds.items():
        G = gt_boxes(name); P = [p for p in P if p[4] >= conf]; used = set()
        if not G: n_neg += 1; fp_neg += len(P)
        for g in G:
            best, bj = 0, -1
            for j, p in enumerate(P):
                if j in used: continue
                v = iou((g["x0"], g["y0"], g["x1"], g["y1"]), p[:4])
                if v > best: best, bj = v, j
            hit = best >= iou_thr
            if hit: used.add(bj); tp += 1
            else: fn += 1
            rows.append(dict(px=g["px"], d=g["d"], kind=g["kind"], hit=hit))
        fp += len(P) - len(used)
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return dict(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-9), fp_per_neg_img=fp_neg / max(n_neg, 1), n_neg=n_neg), rows

pv = predict("val")
best = max(((c, match(pv, c)[0]["f1"]) for c in np.arange(0.1, 0.8, 0.05)), key=lambda t: t[1])
CONF = float(round(best[0], 2)); print(f"doğrulamada seçilen conf eşiği: {CONF} (val F1={best[1]:.3f})")
pt = predict("test"); S, rows = match(pt, CONF)
print("TEST:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in S.items()})
def bins(key, edges, kind=None):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        r = [x for x in rows if a <= x[key] < b and (kind is None or x["kind"] == kind)]
        if r: out.append((f"{a}-{b}", len(r), round(sum(x["hit"] for x in r) / len(r), 3)))
    return out
print("FPV yakalama, görüntü boyutuna göre (px):", bins("px", [4, 8, 12, 16, 24, 40, 200], "fpv"))
print("FPV yakalama, mesafeye göre (m):", bins("d", [0, 40, 70, 100, 130, 170], "fpv"))
print("Ekip quad yakalama, mesafeye göre (m):", bins("d", [0, 100, 200, 300, 400], "quad"))
val = model.val(data=str(DS / "data.yaml"), split="test", imgsz=640, device="cpu", verbose=False, plots=False)
mp = dict(mAP50=round(float(val.box.map50), 3), mAP50_95=round(float(val.box.map), 3))
print("TEST mAP:", mp)
# ONNX
onnx_path = model.export(format="onnx", imgsz=640, opset=17, simplify=False)
import onnxruntime as ort
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
x = np.random.rand(1, 3, 640, 640).astype(np.float32); sess.run(None, {sess.get_inputs()[0].name: x})
t0 = time.time(); [sess.run(None, {sess.get_inputs()[0].name: x}) for _ in range(10)]; ms = (time.time() - t0) / 10 * 1000
print(f"ONNX: {onnx_path}  — bu makinede (2 çekirdek CPU) {ms:.0f} ms/kare")
json.dump(dict(conf=CONF, test=S, map=mp, onnx_ms_cpu2=ms, px_bins=bins("px", [4, 8, 12, 16, 24, 40, 200], "fpv"),
               d_bins=bins("d", [0, 40, 70, 100, 130, 170], "fpv"), quad_bins=bins("d", [0, 100, 200, 300, 400], "quad")),
          open(RUN / "eval.json", "w"), indent=1)
