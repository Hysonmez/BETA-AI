# training/

Eğitim, ONNX dışa aktarım, TIDL derleme ve ölçüm betikleri. Eğitim kartta yapılmaz: model Mac'te (Apple M2, PyTorch MPS) eğitildi, x86 Linux'ta TI araçlarıyla derlendi. Eğitim verisi repoda değildir; SubPipeMini [Zenodo 12666132](https://zenodo.org/records/12666132) adresinden indirilir (CC BY 4.0).

## Akış

```bash
V=<SubPipeMini>/DATA/Segmentation        # 647 adet <zaman>.jpg|png + <zaman>_label.png

# 1. Augmentasyonu gözle denetle (12 örnek, augment_onizleme/)
python3 augment.py $V/<bir_kare>.jpg

# 2. Eğitim ve ablasyon: aynı tohum, aynı bölme, tek fark augmentasyon
python3 egit.py --veri $V --cikti calismalar/augmentasyonlu
python3 egit.py --veri $V --cikti calismalar/augmentasyonsuz --augment-yok

# 3. Ölçüm: doğrulamada eşik taraması, testte bütün metrikler
python3 esik_ayarla.py --ckpt calismalar/augmentasyonlu/en_iyi.pt --veri $V
python3 olcum.py --ckpt calismalar/augmentasyonlu/en_iyi.pt --veri $V --bol test

# 4. ONNX: sabit 1×3×512×512, ham logit, opset 17, IR 9, tek dosya
python3 disa_aktar.py --ckpt calismalar/augmentasyonlu/en_iyi.pt

# 5. Test seti (yarışmanın segmentasyon biçimi)
python3 test_seti_olustur.py --veri $V --cikti ../test-seti

# 6. x86 Linux: edgeai-tidl-tools 11_00_06_00, setup.sh source edilmiş, SOC=am67a
#    Teslimdeki artifacts: TI'nin önerdiği kanal başına asimetrik ölçek ve 10 döngü
python3 kalibrasyon_sec.py --veri $V --kare 20 --cikti kalibrasyon
python3 derle.py --onnx model.onnx --kalibrasyon kalibrasyon \
    --kare 20 --dongu 10 --olcek-tipi 4 --cikti artifacts
#    Karşılaştırma: ilk derleme (simetrik ölçek, 5 döngü)
python3 derle.py --onnx model.onnx --kalibrasyon kalibrasyon --cikti artifacts_v2

# 6b. İki derleme arasında seçim yalnızca doğrulama setinde (kartta, kartta.py ile)
python3 test_seti_olustur.py --veri $V --cikti ~/dogrulama-seti --bol dogrulama

# 7. Kartta sonuç alındıktan sonra README'yi doldur
python3 readme_guncelle.py <sonuclar/.../hatgoz/cikti/sonuc.json>
python3 readme_guncelle.py --video https://youtu.be/...
```

## Dosyalar

| Dosya | Görev |
|---|---|
| `veri.py` | Veri kümesi, maske okuma, **zamansal bölme** ve ön işleme sabitleri. Bölme her yerde bu tek fonksiyondan gelir |
| `augment.py` | Fizik tabanlı sualtı augmentasyonu: kanal başına zayıflama, saçılma ışığı, derinlik eğimi, bulanıklık, gürültü, geometrik dönüşümler |
| `model.py` | DeepLabV3+ hafif, MobileNetV2 omurga, çıkış adımı 16, TIDL uyumlu işlemler |
| `egit.py` | Eğitim: AdamW, kosinüs çizelgesi, çapraz entropi + Dice, doğrulama IoU'suna göre en iyi kontrol noktası |
| `olcum.py` | Toplu boru IoU, arka plan IoU, mIoU, Dice, piksel doğruluğu; isteğe bağlı eşik ve bileşen taraması |
| `esik_ayarla.py` | Boru olasılık eşiğini **yalnızca doğrulama** setinde tarar |
| `test_iou.py` | Float32 modeli `test-seti/` klasöründe ölçer |
| `disa_aktar.py` | ONNX dışa aktarım, grafikteki işlem türlerinin listesi, PyTorch ile ONNX Runtime çıktı karşılaştırması; IR 9 ve tek dosya zorunlu |
| `test_seti_olustur.py` | `test-seti/` klasörünü yarışma biçiminde üretir |
| `kalibrasyon_sec.py` | Eğitim bölümünden eşit aralıklı N kalibrasyon karesi seçer |
| `derle.py` | TIDL derlemesi (x86); tek subgraph denetimi ve `hatgoz_derleme.json` kaydı |
| `dene.py`, `kuvet_testi.py` | Modeli herhangi bir görüntüde ya da küvet karelerinde dener; iki kontrol noktasını yan yana koyar |
| `readme_guncelle.py` | README'deki sonuç alanlarını kartın `sonuc.json` çıktısından doldurur |

## Ön işleme sözleşmesi

`veri.py` içindeki `ORT` ve `STD`, `src/degerlendir.py`, `src/canli_demo.py`, `src/kartta.py` ve `derle.py` içinde birebir aynıdır. Farklı olsaydı model hata vermez, yalnızca maskeler bozulurdu.

## Gereksinimler

Mac tarafı: Python 3, `torch`, `torchvision`, `onnx`, `onnxruntime`, `onnxscript`, `pillow`, `numpy`, `scipy`. x86 tarafı: TI edgeai-tidl-tools 11_00_06_00 ve onun kurduğu TIDL'li ONNX Runtime.
