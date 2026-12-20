"""Eğitilmiş YOLOv8 modelini ONNX'e aktarır ve tespit başlığının sonundan keser.

Neden kesiyoruz: YOLOv8'in ONNX çıktısı kutu koordinatlarını (0..640) ve sınıf
olasılıklarını (0..1) tek tensörde birleştirir. TIDL bu tensörü 8 bit nicemlediğinde sınıf
skorları bozulur; ayrıca DFL/Softmax/Reshape katmanları hızlandırıcıyı parçalara böler.
Model, her ölçekteki son kutu ve sınıf evrişimlerinden (cv2.i.2 ve cv3.i.2) kesilir:
6 çıktı, tamamı evrişim ağı -> tek parça olarak TIDL'de çalışır. Kod çözme CPU'da yapılır
(src/skyguard/tespit.py:dfl_coz). Kesilen modelin, kesilmemiş modelle aynı sonucu verdiği
bu betikte sayısal olarak doğrulanır.

Kullanım:
  python3 onnx_kes.py --pt runs/detect/train/weights/best.pt --cikis model/ --boyut 640
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src" / "skyguard"))


def disari_aktar(pt: str, boyut: int, opset: int) -> Path:
    from ultralytics import YOLO

    m = YOLO(pt)
    for o in (opset, 12, 13):
        try:
            yol = m.export(format="onnx", imgsz=boyut, opset=o, simplify=True, dynamic=False, batch=1)
            print(f"ONNX opset {o}: {yol}")
            return Path(yol)
        except Exception as e:  # noqa: BLE001
            print(f"opset {o} ile dışa aktarma başarısız: {e}")
    raise SystemExit("ONNX dışa aktarma başarısız")


def kesim_noktalari(model: onnx.ModelProto, nc: int) -> tuple[list[str], list[str]]:
    """Her ölçek için (kutu conv çıktısı [64 kanal], sınıf conv çıktısı [nc kanal]) bul."""
    init = {i.name: i for i in model.graph.initializer}
    ureten = {o: n for n in model.graph.node for o in n.output}

    def conv_kanal(tensor: str) -> int | None:
        n = ureten.get(tensor)
        if n is None or n.op_type != "Conv" or n.input[1] not in init:
            return None
        return int(init[n.input[1]].dims[0])

    adaylar = []
    for n in model.graph.node:
        if n.op_type != "Concat" or len(n.input) != 2:
            continue
        k = [conv_kanal(t) for t in n.input]
        if k == [64, nc]:
            adaylar.append((n.input[0], n.input[1]))
    if len(adaylar) != 3:
        raise SystemExit(f"Beklenen 3 tespit başlığı yerine {len(adaylar)} bulundu; model YOLOv8 mi?")
    return [a[0] for a in adaylar], [a[1] for a in adaylar]


def maxpool_bol(model: onnx.ModelProto) -> int:
    """TIDL (C7x) 5x5 / 9x9 / 13x13, adım 1 MaxPool desteklemez (YOLOv8 SPPF bloğu).
    k x k, adım 1 MaxPool, art arda (k-1)/2 adet 3x3 adım 1 MaxPool ile birebir aynıdır
    (en büyük değer pencereleri birleşir). TI'nin "lite" modellerindeki dönüşümün aynısı."""
    from onnx import helper
    yeni, sayi = [], 0
    for n in model.graph.node:
        at = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        k = list(at.get("kernel_shape", []))
        if (n.op_type == "MaxPool" and len(k) == 2 and k[0] == k[1] and k[0] > 3 and k[0] % 2 == 1
                and list(at.get("strides", [1, 1])) == [1, 1]
                and list(at.get("pads", [0] * 4)) == [k[0] // 2] * 4):
            adim = (k[0] - 1) // 2
            onceki = n.input[0]
            for i in range(adim):
                cikis = n.output[0] if i == adim - 1 else f"{n.output[0]}_mp3_{i}"
                yeni.append(helper.make_node("MaxPool", [onceki], [cikis], kernel_shape=[3, 3],
                                             strides=[1, 1], pads=[1, 1, 1, 1],
                                             name=f"{n.name}_3x3_{i}"))
                onceki = cikis
            sayi += 1
        else:
            yeni.append(n)
    del model.graph.node[:]
    model.graph.node.extend(yeni)
    return sayi


def split_slice(model):
    """YOLOv8 C2f bloklarındaki Split (chunk) düğümlerini eşdeğer Slice düğümlerine çevirir.
    TIDL 11.0 içe aktarıcısı Split içeren ağda "tidl_optimizeNet" hatası veriyor; Slice sorunsuz."""
    init = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    yeni, sayi = [], 0
    for n in model.graph.node:
        if n.op_type != "Split":
            yeni.append(n); continue
        at = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        axis = int(at.get("axis", 0))
        if "split" in at:
            parcalar = list(at["split"])
        elif len(n.input) > 1 and n.input[1] in init:
            parcalar = [int(v) for v in init[n.input[1]]]
        else:
            yeni.append(n); continue
        bas = 0
        for i, (cikis, uz) in enumerate(zip(n.output, parcalar)):
            ad = f"{n.name}_slice{i}"
            for kisim, deger in (("s", bas), ("e", bas + uz), ("a", axis)):
                model.graph.initializer.append(numpy_helper.from_array(np.array([deger], np.int64), f"{ad}_{kisim}"))
            yeni.append(helper.make_node("Slice", [n.input[0], f"{ad}_s", f"{ad}_e", f"{ad}_a"], [cikis], name=ad))
            bas += uz
        sayi += 1
    del model.graph.node[:]
    model.graph.node.extend(yeni)
    return sayi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True)
    ap.add_argument("--cikis", required=True, help="takım klasöründeki model/ dizini")
    ap.add_argument("--boyut", type=int, default=640)
    ap.add_argument("--opset", type=int, default=11)
    ap.add_argument("--siniflar", default="drone,bird")
    a = ap.parse_args()
    siniflar = a.siniflar.split(",")
    nc = len(siniflar)
    cikis = Path(a.cikis)
    cikis.mkdir(parents=True, exist_ok=True)

    tam_yol = disari_aktar(a.pt, a.boyut, a.opset)
    tam = onnx.load(str(tam_yol))
    kutu, sinif = kesim_noktalari(tam, nc)
    giris = tam.graph.input[0].name
    kesik_yol = cikis / "skyguard_yolov8n_kesik.onnx"
    tmp = cikis / "_tam_tmp.onnx"
    shutil.copy(tam_yol, tmp)
    onnx.utils.extract_model(str(tmp), str(kesik_yol), [giris], kutu + sinif)
    tmp.unlink()
    # --- TIDL uyumu için graf düzenlemeleri (sayısal olarak birebir eşdeğer) ---
    kesik = onnx.load(str(kesik_yol))
    bolunen = maxpool_bol(kesik)
    dilim = split_slice(kesik)
    print(f"TIDL uyumu: {bolunen} büyük MaxPool -> art arda 3x3, {dilim} Split -> Slice")
    onnx.save(kesik, str(kesik_yol))
    # Grafı yeniden çıkar: kullanılmayan başlatıcı/ara bilgi kalmasın, her ara tensörün
    # boyutu bilinsin (TIDL "Unknown input dimension" ve optimizeNet hatalarını önler).
    tmp2 = cikis / "_yeniden_tmp.onnx"
    onnx.utils.extract_model(str(kesik_yol), str(tmp2), [giris], kutu + sinif)
    shutil.move(tmp2, kesik_yol)
    kesik = onnx.shape_inference.infer_shapes(onnx.load(str(kesik_yol)))
    onnx.save(kesik, str(kesik_yol))
    onnx.checker.check_model(kesik)
    turler = sorted({n.op_type for n in kesik.graph.node})
    print("Kesik modeldeki katman türleri:", turler)
    for o in kesik.graph.output:
        print("  çıktı", o.name, [d.dim_value for d in o.type.tensor_type.shape.dim])

    # --- sayısal doğrulama: kesik + NumPy kod çözme == tam model ---
    import onnxruntime as ort
    from tespit import dfl_coz

    rng = np.random.default_rng(0)
    x = rng.random((1, 3, a.boyut, a.boyut), dtype=np.float32)
    tam_s = ort.InferenceSession(str(tam_yol), providers=["CPUExecutionProvider"])
    kes_s = ort.InferenceSession(str(kesik_yol), providers=["CPUExecutionProvider"])
    y = tam_s.run(None, {giris: x})[0][0]  # (4+nc, N): cx, cy, w, h, skorlar
    c = dict(zip([o.name for o in kes_s.get_outputs()], kes_s.run(None, {giris: x})))
    kb, sb = dfl_coz([c[t] for t in kutu], [c[t] for t in sinif], a.boyut)
    ref_xyxy = np.stack([y[0] - y[2] / 2, y[1] - y[3] / 2, y[0] + y[2] / 2, y[1] + y[3] / 2], 1)
    fark_k = float(np.abs(ref_xyxy - kb).max())
    fark_s = float(np.abs(y[4:].T - sb).max())
    print(f"Doğrulama: kutu farkı {fark_k:.2e} px, skor farkı {fark_s:.2e}")
    if fark_k > 1e-2 or fark_s > 1e-4:
        raise SystemExit("Kesik model tam modelle uyuşmuyor!")

    (cikis / "siniflar.txt").write_text("\n".join(siniflar) + "\n", encoding="utf-8")
    bilgi_yol = cikis / "model_bilgi.json"
    bilgi = json.loads(bilgi_yol.read_text()) if bilgi_yol.exists() else {}
    bilgi.update({
        "onnx": kesik_yol.name,
        "giris_boyutu": a.boyut,
        "siniflar": siniflar,
        "mimari": "YOLOv8n (Ultralytics), tespit başlığı öncesinden kesilmiş",
        "kesik_katman_turleri": turler,
        "cikti_kutu": kutu,
        "cikti_sinif": sinif,
    })
    bilgi_yol.write_text(json.dumps(bilgi, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Hazır:", kesik_yol, f"({kesik_yol.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
