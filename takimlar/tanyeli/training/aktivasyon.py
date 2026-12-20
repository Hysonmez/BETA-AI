"""YOLO11 ONNX'indeki SiLU'lari (Sigmoid + Mul) kartta donmayan tek adimlik islemle degistirir.
  python aktivasyon.py GIRIS.onnx CIKIS.onnx gelu|relu
gelu: SiLU(x) ~ s*GELU(x/s). s agirliklara gomulur, yeniden egitim gerekmez. relu: yalnizca donma/hiz denemesi (isabet bozulur)."""
import sys
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

S = 1.65
giris, cikis, tur = sys.argv[1:4]
m = onnx.load(giris)
g = m.graph
ureten = {c: n for n in g.node for c in n.output}
sabit = {t.name: t for t in g.initializer}
silu = {}
for n in g.node:
    if n.op_type == "Mul":
        sig = next((ureten[i] for i in n.input if i in ureten and ureten[i].op_type == "Sigmoid"), None)
        if sig is not None and set(n.input) == {sig.output[0], sig.input[0]}:
            silu[n.output[0]] = (n, sig)
assert silu, "SiLU bulunamadi"
if tur == "gelu":
    once_silu = {sig.input[0] for _, sig in silu.values()}
    sonlar = {o.name for o in g.output}
    say = {}
    for n in [n for n in g.node if n.op_type == "Conv"]:
        if n.input[0] == g.input[0].name:
            w, b, ad = 1 / S, 1 / S, "ilk"
        elif n.output[0] in sonlar:
            w, b, ad = S, 1, "kafa"
        elif "/attn/qkv/" in n.name:
            w, b, ad = S, 1, "qkv"
        elif "/attn/pe/" in n.name:
            w, b, ad = 1, 1, "pe"
        elif "/attn/proj/" in n.name:
            w, b, ad = 1 / S, 1 / S, "proj"
        else:
            assert n.output[0] in once_silu or "/ffn/" in n.name, "beklenmeyen conv: " + n.name
            w, b, ad = 1, 1 / S, "ic"
        say[ad] = say.get(ad, 0) + 1
        for i, c in zip(n.input[1:], (w, b)):
            if c != 1:
                sabit[i].CopyFrom(nh.from_array((nh.to_array(sabit[i]) * c).astype(np.float32), i))
    print("conv sayilari", say)
    g.initializer.extend(nh.from_array(np.array(v, np.float32), a) for a, v in
                         (("gelu_kok2", 2 ** .5), ("gelu_bir", 1.0), ("gelu_yarim", .5)))
for k, (mul, sig) in silu.items():
    x, yer = sig.input[0], list(g.node).index(sig)
    if tur == "relu":
        yeni = [h.make_node("Relu", [x], [k], k + "_relu")]
    else:
        yeni = [h.make_node("Div", [x, "gelu_kok2"], [k + "_1"], k + "_1"), h.make_node("Erf", [k + "_1"], [k + "_2"], k + "_2"),
                h.make_node("Add", [k + "_2", "gelu_bir"], [k + "_3"], k + "_3"),
                h.make_node("Mul", [x, k + "_3"], [k + "_4"], k + "_4"), h.make_node("Mul", [k + "_4", "gelu_yarim"], [k], k + "_5")]
    g.node.remove(mul)
    g.node.remove(sig)
    for i, n in enumerate(yeni):
        g.node.insert(yer + i, n)
del g.value_info[:]
m = onnx.shape_inference.infer_shapes(m)
onnx.checker.check_model(m)
onnx.save(m, cikis)
print(tur, len(silu), "aktivasyon degisti")
