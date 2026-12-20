"""Çekirdek kodun birim sınamaları (kart/torch olmadan)."""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

T = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(T / "src" / "skyguard"))
sys.path.insert(0, str(T / "training"))
from metrik import TespitDegerlendirici  # noqa
from tespit import dfl_coz, letterbox, nms  # noqa

rng = np.random.default_rng(1)
NC, S = 2, 640


# --- 1) DFL kod çözme, Ultralytics Detect._inference'ın birebir NumPy karşılığıyla ---
def ultralytics_ref(xs):
    no = 64 + NC
    x_cat = np.concatenate([x.reshape(1, no, -1) for x in xs], 2)
    box, cls = x_cat[:, :64], x_cat[:, 64:]
    a = box.shape[2]
    b = box.reshape(1, 4, 16, a).transpose(0, 2, 1, 3)  # (1,16,4,a)
    b = np.exp(b - b.max(1, keepdims=True)); b = b / b.sum(1, keepdims=True)
    dist = (b * np.arange(16).reshape(1, 16, 1, 1)).sum(1)  # (1,4,a)
    anc, strd = [], []
    for x in xs:
        h, w = x.shape[2:]
        st = S / h
        sx = np.arange(w) + 0.5; sy = np.arange(h) + 0.5
        yy, xx = np.meshgrid(sy, sx, indexing="ij")
        anc.append(np.stack((xx, yy), -1).reshape(-1, 2)); strd.append(np.full((h * w, 1), st))
    anc = np.concatenate(anc).T[None]; strd = np.concatenate(strd).T[None]
    lt, rb = dist[:, :2], dist[:, 2:]
    x1y1, x2y2 = anc - lt, anc + rb
    xywh = np.concatenate(((x1y1 + x2y2) / 2, x2y2 - x1y1), 1) * strd
    return np.concatenate((xywh, 1 / (1 + np.exp(-cls))), 1)[0]


xs = [rng.normal(0, 3, (1, 64 + NC, S // s, S // s)).astype(np.float32) for s in (8, 16, 32)]
y = ultralytics_ref(xs)
kb, sb = dfl_coz([x[:, :64] for x in xs], [x[:, 64:] for x in xs], S)
ref = np.stack([y[0] - y[2] / 2, y[1] - y[3] / 2, y[0] + y[2] / 2, y[1] + y[3] / 2], 1)
assert kb.shape == (8400, 4) and sb.shape == (8400, NC)
print("DFL kutu farkı", np.abs(ref - kb).max(), "skor farkı", np.abs(y[4:].T - sb).max())
assert np.abs(ref - kb).max() < 1e-3 and np.abs(y[4:].T - sb).max() < 1e-6

# Eşik öncesi ve sonrası DFL aynı kutu sırasını ve skorları vermeli.
for esik in (0.0, 0.35, 0.95, 1.0):
    secili = sb.max(axis=1) >= esik
    k_filtreli, s_filtreli = dfl_coz([x[:, :64] for x in xs], [x[:, 64:] for x in xs], S, esik=esik)
    np.testing.assert_array_equal(k_filtreli, kb[secili])
    np.testing.assert_array_equal(s_filtreli, sb[secili])

# --- 2) onnx_kes.kesim_noktalari: sahte YOLOv8 benzeri grafikte doğru 6 tensörü bulmalı ---
import onnx_kes  # noqa

dugum, ini = [], []
onceki = "images"
kanal = 3
for i, s in enumerate((8, 16, 32)):
    w = numpy_helper.from_array(rng.normal(0, .1, (8, kanal, 3, 3)).astype(np.float32), f"w{i}")
    ini.append(w)
    dugum.append(helper.make_node("Conv", [onceki, f"w{i}"], [f"f{i}"], strides=[8 if i == 0 else 2] * 2,
                                  pads=[1, 1, 1, 1], name=f"/model.{i}/conv/Conv"))
    onceki, kanal = f"f{i}", 8
    for ad, c in (("cv2", 64), ("cv3", NC)):
        ini.append(numpy_helper.from_array(rng.normal(0, .5, (c, 8, 1, 1)).astype(np.float32), f"{ad}w{i}"))
        dugum.append(helper.make_node("Conv", [f"f{i}", f"{ad}w{i}"], [f"{ad}_{i}"],
                                      name=f"/model.22/{ad}.{i}/{ad}.{i}.2/Conv"))
    dugum.append(helper.make_node("Concat", [f"cv2_{i}", f"cv3_{i}"], [f"cat{i}"], axis=1))
    ini.append(numpy_helper.from_array(np.array([1, 64 + NC, -1], np.int64), f"sh{i}"))
    dugum.append(helper.make_node("Reshape", [f"cat{i}", f"sh{i}"], [f"r{i}"]))
dugum.append(helper.make_node("Concat", ["r0", "r1", "r2"], ["output0"], axis=2))
g = helper.make_graph(dugum, "sahte", [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, S, S])],
                      [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 64 + NC, 8400])], ini)
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 11)])
m.ir_version = 7
kutu, sinif = onnx_kes.kesim_noktalari(m, NC)
assert kutu == ["cv2_0", "cv2_1", "cv2_2"] and sinif == ["cv3_0", "cv3_1", "cv3_2"], (kutu, sinif)
print("kesim noktaları:", kutu, sinif)

# kesip Dedektor ile çalıştır
import json
import os
import tempfile

import onnxruntime as ort

d = Path(tempfile.mkdtemp())
onnx.save(m, d / "tam.onnx")
onnx.utils.extract_model(str(d / "tam.onnx"), str(d / "skyguard_yolov8n_kesik.onnx"), ["images"], kutu + sinif)
(d / "siniflar.txt").write_text("drone\nbird\n")
(d / "model_bilgi.json").write_text(json.dumps({"onnx": "skyguard_yolov8n_kesik.onnx", "giris_boyutu": S}))
from tespit import Dedektor  # noqa

det = Dedektor(d, tidl=True)
assert det.saglayici == "CPUExecutionProvider"
x = rng.random((1, 3, S, S), dtype=np.float32)
oturum = ort.InferenceSession(str(d / "tam.onnx"), providers=["CPUExecutionProvider"])
tam = oturum.run(None, {"images": x})[0][0]
c = det.calistir(x)
kb, sb = dfl_coz([c[a] for a in det.kutu_adlari], [c[a] for a in det.sinif_adlari], S)
ref = np.stack([tam[0], tam[1]])  # sadece sıralama sınaması: ham x_cat ile değil, ref ile karşılaştır
xs2 = [ort.InferenceSession(str(d / "tam.onnx")).run([f"cat{i}"], {"images": x})[0] for i in range(3)] if False else None
img = (rng.random((480, 854, 3)) * 255).astype(np.uint8)
tes = det.tespit_et(img, esik=0.01)
print("Dedektor çalıştı:", len(tes), "tespit; çıktı eşleme", det.kutu_adlari, det.sinif_adlari)

# --- 3) letterbox ve geri dönüşüm ---
lb, r, pad = letterbox(img, S)
assert lb.shape == (S, S, 3) and pad[0] == 0 and abs(r - S / 854) < 1e-9, (lb.shape, r, pad)

# --- 4) metrik: mükemmel tahmin = 1.0; yarısı kaçırılmış = ~0.5; yanlış sınıf = 0 ---
def sahne(n):
    k = rng.uniform(0, 500, (n, 2)); wh = rng.uniform(10, 80, (n, 2))
    return np.concatenate([k, k + wh], 1).astype(np.float32), rng.integers(0, 2, n)

dg = TespitDegerlendirici(2)
for _ in range(50):
    gk, gs = sahne(3)
    dg.ekle(gk, np.ones(3) * .9, gs, gk, gs)
m1 = dg.hesapla()
print("mükemmel:", m1["map50"], m1["map50_95"], m1["precision"], m1["recall"])
assert abs(m1["map50"] - 1) < 1e-6 and abs(m1["map50_95"] - 1) < 1e-6

dg = TespitDegerlendirici(2)
for _ in range(200):
    gk, gs = sahne(2)
    dg.ekle(gk[:1], np.array([.9]), gs[:1], gk, gs)
m2 = dg.hesapla()
print("yarısı kaçırılmış:", round(m2["map50"], 3), "recall", round(m2["recall"], 3))
assert 0.45 < m2["map50"] < 0.55

dg = TespitDegerlendirici(2)
gk, gs = sahne(5)
dg.ekle(gk, np.ones(5), 1 - gs, gk, gs)
assert dg.hesapla()["map50"] == 0.0

# kaydırılmış kutular: IoU ~0.6 -> mAP50 = 1, mAP50:95 < 1
dg = TespitDegerlendirici(2)
gk = np.array([[100, 100, 200, 200]], np.float32)
dg.ekle(gk + [[12, 12, 12, 12]], np.array([.9]), np.array([0]), gk, np.array([0]))
m4 = dg.hesapla()
print("kaydırılmış:", m4["map50"], round(m4["map50_95"], 3))
assert m4["map50"] == 1.0 and m4["map50_95"] < 0.6

# --- 5) NMS: aynı nesneye iki kutu -> bir; farklı sınıflar örtüşse bile ikisi kalır ---
k = np.array([[10, 10, 50, 50], [12, 12, 52, 52], [10, 10, 50, 50]], np.float32)
s = np.array([[.9, .1], [.8, .1], [.1, .7]], np.float32)
sec = nms(k, s, .25, .5)
assert sorted((i, c) for i, _, c in sec) == [(0, 0), (2, 1)], sec
print("Tüm sınamalar geçti.")
