#!/usr/bin/env python3
"""Ultralytics ONNX çıktısını, son işleme (DFL, kutu çözme, sınıf sigmoid'i) başlamadan önce keser.

Neden: TIDL'de Softmax yalnızca genişlik/yükseklik ekseninde desteklenir; DFL'in kanal eksenindeki
Softmax'ı ve kutu çözme işlemleri hızlandırıcıya alınamaz ve grafiği parçalar. Bu yüzden ağın tamamı
hızlandırıcıda (C7x/MMA) çalışsın diye grafik her ölçeğin kutu (4*reg_max kanal) ve sınıf (nc kanal)
çıktısında kesilir. DFL, kutu çözme, sigmoid ve NMS kartta numpy ile yapılır (src/arac_tipi.py).

Kutu ve sınıf çıktıları ayrı tutulur: birleştirilirlerse INT8 nicemlemede aynı ölçeği paylaşırlar
ve sınıf skorları hassasiyet kaybeder.

  python training/onnx_kes.py --girdi model.onnx --cikti model_kesik.onnx
"""
import argparse

import onnx
from onnx import helper, shape_inference


def maxpool_5x5_donustur(model):
    """SPPF'teki 5x5/1 MaxPool'u ardışık iki 3x3/1 MaxPool'a çevirir.

    TIDL 11.0, 5x5 çekirdek + 1 adımlı MaxPool'u desteklemez (CPU'ya düşer ve grafiği böler).
    Dolgulu (-sonsuz) iki 3x3 maksimum havuzlama, tek 5x5 havuzlamayla birebir aynı sonucu verir.
    """
    g = model.graph
    yeni, sayi = [], 0
    for n in g.node:
        nit = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        if (n.op_type == "MaxPool" and list(nit.get("kernel_shape", [])) == [5, 5]
                and list(nit.get("strides", [1, 1])) == [1, 1]
                and list(nit.get("pads", [0, 0, 0, 0])) == [2, 2, 2, 2]):
            ara = n.output[0] + "_3x3_ara"
            yeni.append(helper.make_node("MaxPool", [n.input[0]], [ara], name=n.name + "_3x3_a",
                                         kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]))
            yeni.append(helper.make_node("MaxPool", [ara], [n.output[0]], name=n.name + "_3x3_b",
                                         kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]))
            sayi += 1
        else:
            yeni.append(n)
    del g.node[:]
    g.node.extend(yeni)
    return sayi


def split_to_slice(model, sadece_kanal_disi=True):
    """Split düğümlerini, yalnızca kullanılan çıktıları üreten Slice düğümlerine çevirir.

    onnxslim, C3k2 bloklarındaki Split -> Concat desenini kısaltırken Split'in ilk çıktısını
    boşta (hiçbir düğüme bağlı olmadan) bırakıyor; TIDL 11.0'ın ağ iyileştirme adımı buna
    "Network Optimization failed" hatası veriyor. Boşta çıktısı olan her Split ve kanal ekseni
    dışındaki Split'ler (C2PSA'daki q/k/v ayrımı) Slice'a çevrilir. Sonuç birebir aynıdır.
    """
    from onnx import numpy_helper
    import numpy as np

    g = model.graph
    sabitler = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    kullanilan = {i for n in g.node for i in n.input} | {o.name for o in g.output}
    yeni, ek_sabit, sayi = [], [], 0
    for n in g.node:
        nit = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        eksen = nit.get("axis", 0)
        bosta = any(o not in kullanilan for o in n.output)
        if n.op_type != "Split" or (sadece_kanal_disi and eksen == 1 and not bosta):
            yeni.append(n)
            continue
        parcalar = sabitler[n.input[1]].tolist() if len(n.input) > 1 and n.input[1] else list(nit["split"])
        bas = 0
        for k, (cikis, boy) in enumerate(zip(n.output, parcalar)):
            if cikis in kullanilan:
                ad = f"{n.name}_slice{k}"
                for son_ek, deger in (("bas", bas), ("son", bas + boy), ("eksen", eksen)):
                    ek_sabit.append(numpy_helper.from_array(np.array([deger], dtype=np.int64), f"{ad}_{son_ek}"))
                yeni.append(helper.make_node("Slice", [n.input[0], f"{ad}_bas", f"{ad}_son", f"{ad}_eksen"],
                                             [cikis], name=ad))
            bas += boy
        sayi += 1
    del g.node[:]
    g.node.extend(yeni)
    g.initializer.extend(ek_sabit)
    return sayi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--girdi", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--nc", type=int, default=7, help="Sınıf sayısı")
    ap.add_argument("--reg-max", type=int, default=16, help="DFL kutu sayısı (Ultralytics varsayılanı 16)")
    ap.add_argument("--tum-split", action="store_true", help="Kanal eksenindekiler dahil tüm Split'leri Slice yap")
    a = ap.parse_args()

    model = shape_inference.infer_shapes(onnx.load(a.girdi))
    g = model.graph
    sekiller = {}
    for vi in list(g.value_info) + list(g.output) + list(g.input):
        boyutlar = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        sekiller[vi.name] = boyutlar

    # Başın son konvolüsyonları: çıktısı (1, C, H, W), C = 4*reg_max (kutu) ya da nc (sınıf),
    # ve yalnızca Reshape'e giden (son işlemenin başladığı) Conv düğümleri.
    tuketiciler = {}
    for n in g.node:
        for i in n.input:
            tuketiciler.setdefault(i, []).append(n.op_type)
    kutu_k, sinif_k = 4 * a.reg_max, a.nc
    kutular, siniflar = {}, {}
    for n in g.node:
        if n.op_type != "Conv":
            continue
        s = sekiller.get(n.output[0])
        if not s or len(s) != 4 or s[1] not in (kutu_k, sinif_k):
            continue
        if tuketiciler.get(n.output[0]) != ["Reshape"]:
            continue
        (kutular if s[1] == kutu_k else siniflar)[s[2]] = n.output[0]
    if len(kutular) != 3 or sorted(kutular) != sorted(siniflar):
        raise SystemExit(f"Beklenen 3 ölçekli baş bulunamadı: kutu={kutular} sınıf={siniflar}")
    adlar = []
    for h in sorted(kutular, reverse=True):  # 80x80 (stride 8), 40x40 (16), 20x20 (32)
        adlar += [kutular[h], siniflar[h]]
        print(f"ölçek {h}x{h}: kutu={kutular[h]} {sekiller[kutular[h]]}  sınıf={siniflar[h]} {sekiller[siniflar[h]]}")

    giris = g.input[0].name
    onnx.utils.extract_model(a.girdi, a.cikti, [giris], adlar)
    kesik = onnx.load(a.cikti)
    print("5x5 MaxPool -> 2x 3x3:", maxpool_5x5_donustur(kesik))
    print("Split -> Slice:", split_to_slice(kesik, sadece_kanal_disi=not a.tum_split))
    kesik = shape_inference.infer_shapes(kesik)
    onnx.checker.check_model(kesik)
    onnx.save(kesik, a.cikti)
    print("yazıldı:", a.cikti, "| düğüm sayısı:", len(kesik.graph.node))


if __name__ == "__main__":
    main()
