"""ONNX modelinin girişini 1x3x192x192 olarak sabitler ve ara katman şekillerini çıkarır.

TIDL derleyicisi her katmanın tensör boyutunu önceden bilmek ister ("Unknown input
dimension" hatası). Bu betik modelin hesabını değiştirmez; yalnızca şekil bilgisini ekler.

Kullanım (takimlar/heaven klasöründe):
    python3 training/sekil_duzelt.py [--model model/model.onnx]
"""
import argparse

import onnx
from onnx import shape_inference


def sekil(t):
    return [d.dim_value if d.dim_value else (d.dim_param or "?") for d in t.type.tensor_type.shape.dim]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model/model.onnx")
    ap.add_argument("--giris-adi", default="giris")
    ap.add_argument("--boyut", type=int, default=192)
    a = ap.parse_args()

    m = onnx.load(a.model)
    for t in m.graph.input:
        print("giris", t.name, sekil(t))
    for t in m.graph.output:
        print("cikis", t.name, sekil(t))

    adaylar = [t for t in m.graph.input if t.name == a.giris_adi] or [m.graph.input[0]]
    gir = adaylar[0]
    for d, v in zip(gir.type.tensor_type.shape.dim, [1, 3, a.boyut, a.boyut]):
        d.ClearField("dim_param")
        d.dim_value = v
    for t in m.graph.output:
        d = t.type.tensor_type.shape.dim
        if len(d) and not d[0].dim_value:
            d[0].ClearField("dim_param")
            d[0].dim_value = 1

    del m.graph.value_info[:]
    m = shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    print("yeni giris", gir.name, sekil(gir))
    for t in m.graph.output:
        print("yeni cikis", t.name, sekil(t))
    print("ara katman sekli:", len(m.graph.value_info))
    onnx.save(m, a.model)
    print("kaydedildi:", a.model)


if __name__ == "__main__":
    main()
