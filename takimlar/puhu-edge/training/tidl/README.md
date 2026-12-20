# TIDL derleme ve doğrulama

Kartta hazır modeli çalıştırmak için [takım kılavuzunu](../../README.md) izleyin. Bu belge modeli yeniden derlemek içindir. Teslim modeli için aşağıdaki `birlestir.py` adımını kullanın.

## Derleme ortamını sınama

Bu dizinde `./gate0.sh` komutu Ubuntu 22.04 üzerinde x86_64 imajını kurar,
örnek modeli üretir, derler ve aynı girdiyi CPU ve TIDL ile çalıştırır.
Her çalıştırma yeni bir `run-*/` dizinine yazar. Bu dizindeki `gate0.log`
ölçümleri, `tempDir/` TI ara dosyalarını, `gate0/` aktarılabilir sonuçları içerir.
Emülasyon gecikmesi kart performansını göstermez.

## Başka bir modeli derleme

Model ve kalibrasyon verilerini bu dizine koyun. Çıktı dizini boş olmalı.

```bash
docker build -t puhu-tidl:11.0.6 .
docker run --rm --network none --shm-size=2g --user "$(id -u):$(id -g)" \
  -v "$PWD:/work" puhu-tidl:11.0.6 derle.py \
  --model x.onnx --cikti sonuc --kalibrasyon veri --bit 8
```

Tek, sabit boyutlu float32 veya uint8 giriş desteklenir. Kalibrasyon için modelin
beklediği ön işlemleri uyguladığınız gerçek örnekleri kullanın. Betik
ortalama çıkarmaz ve ölçekleme yapmaz. Tek bir `.npy` veya alfabetik
sırada okunan `.npy` dosyalarının dizini kabul edilir. Örneğin giriş
`(1,3,224,224)` ise dosya `(3,224,224)`, `(N,3,224,224)` veya
`(N,1,3,224,224)` olabilir. Tüm örnekler kullanılır. Varsayılan
`--iterasyon 5` değeridir.

### Algılayıcıda karma kesinlik

Kutu, nesne ve sınıf çıktılarının değer aralıkları farklıdır. Hepsi 8 bitle
saklanınca doğruluk düşer. Algılayıcı bu yüzden son dokuz evrişimi ve üç
çıktısı 16 bit olacak şekilde derlenir:

```bash
python3 birlestir.py gain_net.onnx detector.onnx gecegor.onnx --maskesiz
python3 kalibrasyon.py --gecegor --goruntuler egitim --cikti kal --adet 64
H=$(for i in 0 1 2; do for b in reg obj cls; do
  echo -n "d//head/${b}_preds.$i/Conv_output_0,"; done; done)p8,p16,p32
docker run --rm --network none --shm-size=2g --user "$(id -u):$(id -g)" -v "$PWD:/work" puhu-tidl:11.0.6 derle.py --model gecegor.onnx --cikti sonuc/gecegor \
  --kalibrasyon kal/gecegor --ek "output_feature_16bit_names_list=$H" \
  --ek "quantization_scale_type=4"
```

İlk YOLOX-Tiny modelinin ara ağırlıklarıyla 400 doğrulama karesinde kartta ölçülen mAP@0.5 (FP32 0,508):

| Derleme | mAP@0.5 | Algılayıcı süresi |
|---|---|---|
| Tümü 8 bit | 0,475 | 24,3 ms |
| Son katmanlar 16 bit | **0,499** | 24,4 ms |
| Son katmanlar 16 bit, kanal başına ağırlık ölçeği | 0,497 | 24,4 ms |

Teslim edilen YOLOX-S-Lite algılayıcıda ağırlıklar kanal başına ölçeklenir:
`--ek "quantization_scale_type=4"`. Bir ara modelde 400 doğrulama karesinde
FP32 0,450, varsayılan INT8 0,408, kanal başına ölçekli INT8 0,444 ölçüldü.
Birleşik model test setinde kartta 0,7844 mAP@0.5 verdi. Modelin 212 düğümü de C7x üzerinde çalışır. Derleme çıktısını model/artifacts/gecegor dizinine yerleştirip takım dizininde `python3 src/paketle.py` çalıştırın. Birleştirme için eğitimden dışa aktarılan iki ONNX ve kalibrasyon için egitim dizininde 64 eğitim görüntüsü gerekir. Depodaki hazır birleşik model ve arşiv ile değerlendirme için yeniden derleme gerekmez.

Örnek model opset 13 kullanır. Rastgele sayı üreteci tohumu 722'dir.
Sekiz sentetik kalibrasyon örneği ve ayrı bir sınama girdisi yalnızca
derleme zincirini sınar. Derleyici ONNX şekil çıkarımını uygular.
TI 11'de bu iki düğümlü modelin niceleme aşamasında takılmasını önlemek
için `advanced_options:add_data_convert_ops=3` seçilmiştir. Varsayılan
Docker paylaşımlı belleği yetersiz kaldığından 2 GiB kullanılır.

## Kart üzerinde çalıştırma

`calistir_artifact.py` ile `gate0/` dizinini birlikte kullanın. Kartın
TIDL destekli ONNX Runtime ortamında aşağıdaki komutu çalıştırın.

```bash
python3 calistir_artifact.py --model gate0/model.onnx --artifacts gate0/artifacts \
  --girdi gate0/input.npy --provider TIDLExecutionProvider --cikti gate0/kart.npy
```

İlk çalışma ısınma içindir. Ardından varsayılan olarak 10 çalışmanın
ortalama süresi yazdırılır. Ek çıktılar dosya adına _1, _2 eklenerek kaydedilir.
CPU karşılaştırması için `gate0/cpu.npy`, ana makine emülasyonu için
`gate0/tidl.npy` kullanılır. Derlemede ve çalıştırmada ONNX Runtime
grafik iyileştirmeleri kapalıdır. Aynı ONNX dosyasını kullanın.
