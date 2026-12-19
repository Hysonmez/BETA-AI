# gain_net + kazanç uygulama + detector -> tek ONNX. Girdi uint8 görüntü ve uint8 maske.
import sys, numpy as np, onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
G = onnx.load(sys.argv[1]); D = onnx.load(sys.argv[2]); out = sys.argv[3]; MASKE = "--maskesiz" not in sys.argv
def onekle(m, p):
    g = m.graph; ad = {}
    isim = lambda n: ad.setdefault(n, p + n) if n else n
    for x in list(g.initializer): x.name = isim(x.name)
    for n in g.node:
        n.name = p + (n.name or n.output[0])
        n.input[:] = [isim(i) for i in n.input]; n.output[:] = [isim(o) for o in n.output]
    return ad
ga = onekle(G, "g/"); da = onekle(D, "d/")
gin, gout = ga[G.graph.input[0].name], ga[G.graph.output[0].name]
din = da[D.graph.input[0].name]
c = lambda ad, v: nh.from_array(np.array(v, np.float32).reshape([1]*(np.ndim(v) == 0 and 1 or 1)), ad)
init = [nh.from_array(np.array([1/255], np.float32), "k255"), nh.from_array(np.array(0, np.float32), "sifir"),
        nh.from_array(np.array(1, np.float32), "bir"), nh.from_array(np.array([-1], np.float32), "eksi")]
N = [h.make_node("Cast", ["image"], ["xu"], to=T.FLOAT), h.make_node("Mul", ["xu", "k255"], ["x"]),
] + ([h.make_node("Cast", ["maske"], ["m"], to=T.FLOAT)] if MASKE else []) + [
     # TIDL 4x4 havuzu desteklemiyor: iki 2x2 ortalama aynı sonucu verir.
     h.make_node("AveragePool", ["x"], ["x2"], kernel_shape=[2, 2], strides=[2, 2]),
     h.make_node("AveragePool", ["x2"], [gin], kernel_shape=[2, 2], strides=[2, 2])]
N += list(G.graph.node)
# Ekranda gösterim için küçük kazanç haritası da çıkış olsun (Resize öncesi).
yeniden = [n for n in G.graph.node if n.op_type == "Resize"][-1]; on_kazanc = yeniden.input[0]
N += [h.make_node("Mul", ["x", gout], ["xg"]), h.make_node("Clip", ["xg", "sifir", "bir"], ["e" if MASKE else din])]
if MASKE: N += [
      # Sub yok: y = m*e + (1-m)*x
      h.make_node("Mul", ["m", "eksi"], ["me"]), h.make_node("Add", ["me", "bir"], ["ters"]),
      h.make_node("Mul", ["m", "e"], ["a1"]), h.make_node("Mul", ["ters", "x"], ["a2"]),
      h.make_node("Add", ["a1", "a2"], [din])]
N += list(D.graph.node)
g = h.make_graph(N, "gecegor", [h.make_tensor_value_info("image", T.UINT8, [1, 3, 640, 640])] +
                 ([h.make_tensor_value_info("maske", T.UINT8, [1, 1, 640, 640])] if MASKE else []),
                 [o for o in D.graph.output] + [h.make_tensor_value_info("kazanc", T.FLOAT, [1, 3, 160, 160])], init + list(G.graph.initializer) + list(D.graph.initializer))
for o in g.output: o.name = da[o.name] if o.name in da else o.name
# Çıkış adlarını eski adlara geri çevir (p8, p16, p32).
ters = {v: k for k, v in da.items()}
for n in g.node:
    n.output[:] = [ters[o] if o in ters and ters[o] in ("p8", "p16", "p32") else o for o in n.output]
    n.input[:] = [ters[i] if i in ters and ters[i] in ("p8", "p16", "p32") else i for i in n.input]
for o in g.output: o.name = ters.get(o.name, o.name)
for n in g.node:
    n.output[:] = ["kazanc" if o == on_kazanc else o for o in n.output]
    n.input[:] = ["kazanc" if i == on_kazanc else i for i in n.input]
m = h.make_model(g, opset_imports=[h.make_opsetid("", 11)], ir_version=G.ir_version)
onnx.checker.check_model(m); m = onnx.shape_inference.infer_shapes(m); onnx.save(m, out)
print("düğüm", len(m.graph.node), [o.name for o in m.graph.output])
