"""TIDL'in tek çözünürlük (OTF odd res) kipinden kaçınan öğretmen/öğrenci biçimi (18.12 kart ölçümleri: 4x4 adım 1 Conv'un
tek genişlikli çıkışı kartta W+1 satır aralığıyla yazılıyor). ozk5'ten başlar; boyutlar 260 -> 130 -> 136 -> 68 -> 68 (hepsi çift; tek boyut TIDL'de gProcModFlagForOTFOddRes hatası):
  - Pad(2)+Conv4x4 pad1 -> Pad(2) + Conv5x5 pad2 ("same", çift), W5[:4,:4]=W4: çıkış[k] = asıl[k-1] (önde 1 fazla)
  - ardındaki AvgPool k2 s2 pad1 -> pad 0 (önde fazla eleman pad'in yerini alır)
  - ikinci Conv'da Pad 2 -> 3 ve W5[1:,1:]=W4 (136; havuz 68)
  - son Conv4x4 pad1 (66) -> Conv5x5 pad2, W5[:4,:4]=W4 (68; cikarim ortadaki 64x64, ofset 2)
Fark: öndeki fazla eleman sıfır değil relu(b); havuzun ilk satır/sütununa relu(b)/2 ekler -> haritanın üst/sol
birkaç satır/sütununda küçük sınır etkisi (FP32 kıyası betikte).
    python k5f.py ozk5.onnx cikis.onnx [kontrol]
"""
import sys
import numpy as np
import onnx
from onnx import numpy_helper
m = onnx.load(sys.argv[1]); g = m.graph
ilk = {i.name: i for i in g.initializer}
uretici = {o: n for n in g.node for o in n.output}
tuketici = {}
for n in g.node:
    for i in n.input: tuketici.setdefault(i, []).append(n)
def ozn(n, ad, v=None):
    return next((list(a.ints) for a in n.attribute if a.name == ad), v)
def ayarla(n, ad, deger):
    for a in n.attribute:
        if a.name == ad:
            del a.ints[:]; a.ints.extend(deger)
def pad_var(n):
    u = uretici.get(n.input[0])
    if u is not None and u.op_type == "Relu" and u.name.endswith("_ozdes_relu"):
        u = uretici.get(u.input[0])
    return u is not None and u.op_type == "Pad"
for n in g.node:
    if n.op_type != "Conv" or ozn(n, "kernel_shape") != [4, 4] or ozn(n, "strides", [1, 1]) != [1, 1]: continue
    w = numpy_helper.to_array(ilk[n.input[1]]); w5 = np.zeros(w.shape[:2] + (5, 5), np.float32)
    if pad_var(n):
        ilk_conv = "ogretmen.0/" in n.name or "ogrenci.0/" in n.name
        if ilk_conv:
            w5[:, :, :4, :4] = w
        else:  # ikinci Conv: Pad 2 -> 3 (136 -> havuz 68, çift), W5[1:,1:]=W4
            u = uretici[n.input[0]]
            pd = uretici[u.input[0]] if u.op_type == "Relu" else u
            pv = numpy_helper.to_array(ilk[pd.input[1]]).copy(); assert (pv[[2, 3, 6, 7]] == 2).all(), pv
            pv[[2, 3, 6, 7]] = 3
            pad_ad = pd.name + "_k5f2"; g.initializer.append(numpy_helper.from_array(pv.astype(np.int64), pad_ad)); pd.input[1] = pad_ad
            w5[:, :, 1:, 1:] = w
        r = tuketici[n.output[0]]; assert len(r) == 1 and r[0].op_type == "Relu"
        h = tuketici[r[0].output[0]]; assert len(h) == 1 and h[0].op_type == "AveragePool", h
        ayarla(h[0], "pads", [0, 0, 0, 0]); print("Conv5 same (önde fazla) + AvgPool pad0", n.name)
    else:
        w5[:, :, :4, :4] = w; print("son Conv5 (68)", n.name)
    ad = n.input[1] + "_k5"; g.initializer.append(numpy_helper.from_array(w5, ad)); n.input[1] = ad
    ayarla(n, "kernel_shape", [5, 5]); ayarla(n, "pads", [2, 2, 2, 2])
for v in list(g.value_info): g.value_info.remove(v)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if len(sys.argv) > 3:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    a = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    b = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    for u, v in zip(a, b):
        ou = (u.shape[-1] - 64) // 2 if u.shape[-1] in (66, 67) else 0; ov = (v.shape[-1] - 64) // 2
        u = u[..., ou:ou + 64, ou:ou + 64]; v = v[..., ov:ov + 64, ov:ov + 64]
        fark = np.abs(u - v)
        print("sekil", u.shape, "en buyuk fark", float(fark.max()), "ic (kenardan 6) en buyuk fark", float(fark[..., 6:, 6:].max()),
              "kor", float(np.corrcoef(u.ravel(), v.ravel())[0, 1]))
