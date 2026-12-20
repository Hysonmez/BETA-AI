"""Pad'siz, tüm boyutları 2'nin kuvveti olan hibrit (18.12 kart: 260/130/136/68 boyutlu ve PadLayer'lı baş kısım
16 bitte takılıyor ya da oluşturulamıyor; Pad'siz 64'lük AE kararlı). hibrit.py çıktısından (c7x.onnx, arm.onnx):
  C7x: Conv1 5x5 pad2 (W4 -> W5[a:a+4, a:a+4]) 256 -> havuz 128 -> Conv2 5x5 pad2 (W5[b:b+4, b:b+4]) 128 -> havuz 64
       -> Conv3 64. Açık Pad ve özdeş Relu düğümleri silinir.
  ARM: Conv3 çıkışı (64) -> Pad (ust, sol, 3-ust, 3-sol) -> son Conv 4x4 pad0 -> 64.
İç bölge asıl ağın kaydırılmış/kırpılmış kopyasıdır; yalnız kenar bandı (dolgu yeri farkı) yaklaşık kalır.
    python duz.py hib_klasoru cikis_klasoru a b ust sol [kiyas asil.onnx goruntu.jpg]"""
import sys
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper


def c7x_duzle(yol, a, b):
    m = onnx.load(yol); g = m.graph
    ini = {i.name: i for i in g.initializer}
    uretici = {o: n for n in g.node for o in n.output}
    sil, yeniden = set(), {}
    for n in g.node:
        if n.op_type == "Pad" or n.name.endswith("_ozdes_relu"):
            sil.add(n.name); kaynak = n.input[0]
            while kaynak in yeniden: kaynak = yeniden[kaynak]
            yeniden[n.output[0]] = kaynak
    for n in g.node:
        for j, i in enumerate(n.input):
            while i in yeniden: i = yeniden[i]
            n.input[j] = i
        k = next((list(x.ints) for x in n.attribute if x.name == "kernel_shape"), None)
        if n.op_type == "Conv" and k == [5, 5]:
            W5 = numpy_helper.to_array(ini[n.input[1]])
            ilk = n.name.endswith(".0/Conv")
            o = 0 if ilk else 1  # k5f2: Conv1 W5[:4,:4], Conv2 W5[1:,1:]
            W4 = W5[:, :, o:o + 4, o:o + 4]
            assert np.abs(W5).sum() - np.abs(W4).sum() < 1e-3 * np.abs(W5).sum()
            yer = a if ilk else b
            Wy = np.zeros_like(W5); Wy[:, :, yer:yer + 4, yer:yer + 4] = W4
            g.initializer.remove(ini[n.input[1]]); g.initializer.append(numpy_helper.from_array(Wy, n.input[1]))
    yeni = [n for n in g.node if n.name not in sil]
    del g.node[:]; g.node.extend(yeni)
    for v in list(g.value_info): g.value_info.remove(v)
    kul = {i for n in g.node for i in n.input}
    for i in list(g.initializer):
        if i.name not in kul: g.initializer.remove(i)
    for o in g.output:
        if "ae" not in o.name:
            for d in o.type.tensor_type.shape.dim[2:]: d.dim_value = 64
    onnx.checker.check_model(m)
    return m


def arm_duzle(yol, ust, sol):
    m = onnx.load(yol); g = m.graph
    for gi in g.input:
        if "ae" not in gi.name:
            for d in gi.type.tensor_type.shape.dim[2:]: d.dim_value = 64
    yeni = []
    for n in g.node:
        if n.op_type == "Slice" and n.name.endswith("_kes"):  # Slice [0:67] -> Pad
            p = n.name + "_pad"
            g.initializer.append(numpy_helper.from_array(
                np.array([0, 0, ust, sol, 0, 0, 3 - ust, 3 - sol], np.int64), p))
            yeni.append(helper.make_node("Pad", [n.input[0], p], [n.output[0]], name=n.name + "_dolgu", mode="constant"))
            continue
        yeni.append(n)
    del g.node[:]; g.node.extend(yeni)
    for v in list(g.value_info): g.value_info.remove(v)
    kul = {i for n in g.node for i in n.input}
    for i in list(g.initializer):
        if i.name not in kul: g.initializer.remove(i)
    onnx.checker.check_model(m)
    return m


if __name__ == "__main__":
    d, cik = Path(sys.argv[1]), Path(sys.argv[2]); cik.mkdir(parents=True, exist_ok=True)
    a, b, ust, sol = map(int, sys.argv[3:7])
    onnx.save(c7x_duzle(str(d / "c7x.onnx"), a, b), str(cik / "c7x.onnx"))
    onnx.save(arm_duzle(str(d / "arm.onnx"), ust, sol), str(cik / "arm.onnx"))
    if len(sys.argv) > 7 and sys.argv[7] == "kiyas":
        import onnxruntime as ort
        from PIL import Image
        x = np.asarray(Image.open(sys.argv[9]).convert("RGB").resize((256, 256), Image.BILINEAR),
                       np.float32).transpose(2, 0, 1)[None]
        S = lambda p: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        A = S(sys.argv[8]).run(None, {"goruntu": x})
        s1 = S(cik / "c7x.onnx"); r = s1.run(None, {"goruntu": x})
        s2 = S(cik / "arm.onnx"); B = s2.run(None, dict(zip([o.name for o in s1.get_outputs()], r)))
        for o, u, v in zip(s2.get_outputs(), A, B):
            ic = (slice(None), slice(None), slice(8, 56), slice(8, 56))
            k = lambda p, q: float(np.corrcoef(p.ravel(), q.ravel())[0, 1])
            print(o.name, "kor", round(k(u, v), 4), "ic", round(k(u[ic], v[ic]), 4), "ic|fark|max", float(np.abs(u[ic] - v[ic]).max()))
