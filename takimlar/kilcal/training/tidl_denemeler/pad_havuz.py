"""AveragePool -> Pad -> Conv(pad 0) zincirinde dolguyu havuzun GİRİŞİNE taşır (TIDL Pad'i Conv'a katlamasın).

pad_ac.py çıktısında ikinci Pad (öğretmen.3/öğrenci.3 önü) TIDL'de yine Conv'a katlanıyor ve sabit noktalı modda
alt/sağ kenar bozuk çıkıyor. Havuz 2x2/s2, count_include_pad=1 olduğu için çıkıştaki p sıfır satır, girişte 2p sıfır
satıra denktir: Pad(havuz_pad + 2*conv_pad) -> AveragePool(pad 0) -> Conv(pad 0). FP32 çıktısı birebir aynıdır.

    python pad_havuz.py ozpad.onnx ozhp.onnx
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper

m = onnx.load(sys.argv[1]); g = m.graph
uretici = {o: n for n in g.node for o in n.output}
ilk = {i.name: i for i in g.initializer}
sil = []
for n in list(g.node):
    if n.op_type != "Pad" or n.input[0] not in uretici or uretici[n.input[0]].op_type != "AveragePool":
        continue
    havuz = uretici[n.input[0]]
    a = {x.name: x for x in havuz.attribute}
    assert list(a["strides"].ints) == [2, 2] and list(a["kernel_shape"].ints) == [2, 2]
    assert a["count_include_pad"].i == 1 and a["ceil_mode"].i == 0
    hp = list(a["pads"].ints)  # [ust, sol, alt, sag]
    cp = numpy_helper.to_array(ilk[n.input[1]]).tolist()  # [0,0,ust,sol, 0,0,alt,sag]
    yeni = [hp[0] + 2 * cp[2], hp[1] + 2 * cp[3], hp[2] + 2 * cp[6], hp[3] + 2 * cp[7]]
    g.initializer.append(numpy_helper.from_array(
        np.array([0, 0, yeni[0], yeni[1], 0, 0, yeni[2], yeni[3]], np.int64), n.name + "_hp_c"))
    # Pad düğümünü havuzun önüne taşı
    n.input[0], n.input[1] = havuz.input[0], n.name + "_hp_c"
    hedef = n.output[0]
    n.output[0] = n.name + "_hp_o"
    havuz.input[0] = n.output[0]
    for k in g.node:  # Conv eski Pad çıkışı yerine havuz çıkışını okusun
        for i, x in enumerate(k.input):
            if x == hedef:
                k.input[i] = havuz.output[0]
    a["pads"].ints[:] = [0, 0, 0, 0]
    print("tasindi", n.name, "havuz", havuz.name, "pad", yeni)
# topolojik sıra: Pad havuzdan önce gelsin
sira, hazir = [], {i.name for i in g.input} | set(ilk) | {i.name for i in g.initializer}
kalan = list(g.node)
while kalan:
    for n in kalan:
        if all(i in hazir or i == "" for i in n.input):
            sira.append(n); hazir |= set(n.output); kalan.remove(n); break
    else:
        raise SystemExit("topolojik sıralama başarısız")
del g.node[:]; g.node.extend(sira)
for v in list(g.value_info):
    g.value_info.remove(v)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])

if len(sys.argv) > 3:  # FP32 eşdeğerlik denetimi: python pad_havuz.py a.onnx b.onnx kontrol
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    r = [ort.InferenceSession(p, providers=["CPUExecutionProvider"]).run(None, {"goruntu": x}) for p in sys.argv[1:3]]
    print("en buyuk fark", max(float(np.abs(a - b).max()) for a, b in zip(*r)))
