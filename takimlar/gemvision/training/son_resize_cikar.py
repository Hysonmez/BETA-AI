#!/usr/bin/env python3
"""
Modelin son Resize katmanını (/decoders.0/upsample2/Resize, 128x128 -> 512x512) grafikten çıkarır.

Gerekçe: İki Resize katmanı birlikte C7x üzerinde çalıştığında kartta ölçülen mIoU, PC'deki
kayan noktalı sonuca göre yaklaşık 3 puan düşüktü (kart 78,8, PC 82). Son Resize katmanı
çıkarılıp ArgMax 128x128 çözünürlükte alındığında bu fark kapanmış ve çıkarım hızlanmıştır
(kartta doğrulama kümesinde mIoU 0,829, 38 FPS). Model 128x128 boyutunda sınıf maskesi
üretir; degerlendir.py ve src/ altındaki kodlar bu maskeyi en yakın komşu yöntemiyle görüntü
boyutuna büyütür.

Kullanım:
  python3 son_resize_cikar.py <giriş.onnx> <çıkış.onnx>
Ardından model yeniden derlenir: NOPROTO=1 python3 derle_kart11.py ... (bkz. derle_kart11.py)
"""
import argparse
import sys

import onnx

KATMAN_ADI = "/decoders.0/upsample2/Resize"
CIKIS_BOYUTU = 128


def son_resize_cikar(model):
    """Resize düğümünü kaldırır, onu kullanan düğümleri Resize'ın girişine bağlar."""
    grafik = model.graph
    adaylar = [n for n in grafik.node if n.name == KATMAN_ADI]
    if not adaylar:
        sys.exit(f"{KATMAN_ADI} bulunamadı (model daha önce değiştirilmiş olabilir)")
    resize = adaylar[0]
    kaynak, hedef = resize.input[0], resize.output[0]
    for dugum in grafik.node:
        for i, ad in enumerate(dugum.input):
            if ad == hedef:
                dugum.input[i] = kaynak
                print("bağlandı:", dugum.op_type, dugum.name)
    grafik.node.remove(resize)
    for cikis in grafik.output:
        boyutlar = cikis.type.tensor_type.shape.dim
        boyutlar[2].dim_value = CIKIS_BOYUTU
        boyutlar[3].dim_value = CIKIS_BOYUTU
    # Ara tensör şekilleri yeniden çıkarılır: şekil bilgisi eksik olursa TIDL hiçbir katmanı C7x'e atamaz.
    del grafik.value_info[:]
    return onnx.shape_inference.infer_shapes(model)


def main():
    ap = argparse.ArgumentParser(description="Modelin son Resize katmanını çıkarır.")
    ap.add_argument("giris", help="giriş ONNX modeli")
    ap.add_argument("cikis", help="kaydedilecek ONNX modeli")
    args = ap.parse_args()

    model = son_resize_cikar(onnx.load(args.giris))
    onnx.checker.check_model(model)
    onnx.save(model, args.cikis)
    sekiller = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output]
    print("kaydedildi:", args.cikis, sekiller)


if __name__ == "__main__":
    main()
