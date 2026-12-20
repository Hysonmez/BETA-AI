"""Tam parça (tam_parca.py çıktısı: ogretmen/ogrenci/ae _tam) yapısını bir PCB'den ötekine ağırlık aktarımıyla kurar.
(18.12 15:30: /tmp/kart5 ara dosyaları (c7x_dc/arm) PC kapanınca silindi; graf yapısı PCB'den bağımsız, yalnız ağırlıklar değişir.)
Her başlatıcı için kaynak sırası: hedef PCB'nin C7x parçası (tcrf/scrf/ac: duz.py k5 yerleşimi ve havuz ağırlıkları hazır)
-> hedef PCB'nin özgün özellik çıkışlı modeli (oz) -> '_k5' ise oz'daki 4x4 ağırlık, referanstaki aynı ofsete yerleştirilir.
    python tam_aktar.py ref_tam.onnx ref_oz.onnx hedef_parca.onnx hedef_oz.onnx cikis.onnx
Doğrulama: ref = PCB1, hedef = PCB2 ile kurup mevcut temel_pcb2_*tf.onnx ile birebir karşılaştır."""
import sys
import numpy as np
import onnx
from onnx import numpy_helper as nh

ref_tam, ref_oz, h_parca, h_oz, cikis = sys.argv[1:6]
I = lambda p: {i.name: nh.to_array(i) for i in onnx.load(p).graph.initializer}
roz, hp, hoz = I(ref_oz), I(h_parca), I(h_oz)
m = onnx.load(ref_tam)
yeni = []
for i in m.graph.initializer:
    n, v = i.name, nh.to_array(i)
    if n in hp and hp[n].shape == v.shape:
        y, k = hp[n], "parca"
    elif n in hoz and hoz[n].shape == v.shape:
        y, k = hoz[n], "oz"
    elif n.endswith("_k5") and n[:-3] in hoz:
        W4r, W4h = roz[n[:-3]], hoz[n[:-3]]
        ofs = [(a, b) for a in range(2) for b in range(2) if np.array_equal(v[:, :, a:a + 4, b:b + 4], W4r)]
        assert len(ofs) == 1, (n, ofs)
        a, b = ofs[0]
        y = np.zeros_like(v); y[:, :, a:a + 4, b:b + 4] = W4h; k = f"oz4@{a},{b}"
    else:
        raise SystemExit(f"kaynak yok: {n}")
    assert y.dtype == v.dtype and y.shape == v.shape, n
    yeni.append(nh.from_array(y, n))
    print(n, k)
del m.graph.initializer[:]; m.graph.initializer.extend(yeni)
onnx.checker.check_model(m); onnx.save(m, cikis)
