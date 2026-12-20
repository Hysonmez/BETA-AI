# training/

Modeli eğitmek, hızlandırıcıya derlemek ve test verisini hazırlamak için kullandığımız betikler. Hiçbiri kartta çalışmaz; eğitim verisi de bu klasörde yok.

| Klasör | İş | Ortam |
|---|---|---|
| `tespit/` | Plaka dedektörünün eğitimi (veri hazırlama, ReLU'lu eğitim, ONNX'e aktarma) | Windows 11, Python 3.12, PyTorch 2.6 (CUDA 12.4), Ultralytics 8.4, RTX 3080 Ti |
| `tidl/` | Modellerin TIDL'e hazırlanması ve derlenmesi | hazırlık her yerde (onnx, onnxsim); derleme x86_64 Ubuntu 22.04, Python 3.10, TI `edgeai-tidl-tools` 11_00_06_00, `SOC=am67a` |
| `test_seti/` | Sentetik test setinin üretimi, baskı sayfaları, gerçek çekimin etiketlenmesi | Python 3.10+, numpy, opencv, Pillow |

## 1. Dedektör eğitimi (`tespit/`)

```bash
# 1) Veri: etiketli temel küme + videolardan sözde etiketli kareler
python training/tespit/hazirla.py --taban <plate-detection-vh2rk> --ogretmen <ogretmen.pt> --cikti <veri> <video>...
python training/tespit/ek.py --ogretmen <ogretmen.pt> --cikti <veri> <iha_videosu>...

# 2) Eğitim: ReLU'lu YOLOv8n, öğretmen ağırlığından başlar
python training/tespit/egit.py temel --veri <veri>/data.yaml --baslangic <ogretmen.pt>
python training/tespit/egit.py ince  --veri <veri>/data.yaml --baslangic calisma/temel/weights/best.pt

# 3) ONNX (opset 11) ve SiLU denetimi
python training/tespit/disa_aktar.py calisma/ince/weights/best.pt model/kaynak/tespit/plaka_relu_yolov8n.onnx
```

- `hazirla.py`: temel kümeyi kopyalar; videolardan 0,4 sn'de bir kare alır, öğretmen model (960 px, güven 0,45) ile etiketler, plakasız karelerin %8'ini negatif örnek olarak tutar.
- `ek.py`: İHA videolarında öğretmeni iki ölçekte (512 ve 1280 px) çalıştırır, plaka biçimine uymayan kutuları eler, kareleri dört kez yineleyerek ağırlıklandırır.
- `egit.py`: mimariyi `Conv.default_act = ReLU` ile kurar. SiLU'lu özgün model 8 bit nicemlemede C7x'i kilitlediği için aktivasyonu değiştirip ağı yeniden eğittik. Eğitimin başında aktivasyonlar denetlenir; SiLU görülürse eğitim durur.

## 2. TIDL hazırlığı ve derleme (`tidl/`)

```bash
# Hazırlık (her bilgisayarda): model/tespit/model.onnx ve model/okuma/model.onnx'i yeniden üretir
python training/tidl/tidlPrep.py model/kaynak/tespit/plaka_relu_yolov8n.onnx model/tespit --height 288 --width 512 --uint8
python training/tidl/tidlOcrPrep.py model/okuma

# Derleme (TI ortamında): artifacts/ klasörlerini üretir ve TI öykünmesinde kayan noktalı modelle karşılaştırır
TIDL_KOKU=<edgeai-tidl-tools> KALIBRASYON=<kareler> OCR_VERISI=<plaka-cript> bash training/tidl/derle.sh
```

Hazırlık adımı depodaki `model.onnx` dosyalarını bayt bayt aynı üretir (onnx 1.22, onnxsim 0.6.5 ile doğrulandı).

**`tidlPrep.py` (dedektör):**
1. Grafiği 6 baş çıkışında keser (3 sınıf + 3 kutu tensörü); DFL çözme ve NMS işlemcide kalır. TIDL 11_00_06_00 meta mimarisi bu Ultralytics çıktısını "Error in topologically sorting the network" ile reddetti.
2. SPPF'teki 5×5 MaxPool'ları matematiksel eşdeğeri iki 3×3 MaxPool'a çevirir.
3. Opset 11'e indirir; girişi 512×288 yapar (16:9 kamerada 640×640'ın boş dolgusu atılır).
4. Girişi uint8 yapar ve `Cast + Add + Mul(1/255)` düğümlerini grafiğe ekler; ölçekleme işlemciden C7x'e geçer.
5. Hazırlanan modeli kaynak modelle ONNX Runtime CPU'da karşılaştırır (baş tensörleri < 1e-3, kutular < 1 px).

**`tidlOcrPrep.py` (okuyucu):** fast-plate-ocr modelinin ağırlıklarına dokunmadan grafiği TIDL'in kartta doğru çalıştırdığı biçime getirir.
1. Toplu iş boyutunu 1'e sabitler, girişi NCHW uint8 yapar, bölge sınıflandırma başını keser.
2. Çıkışı logit yapar (son Softmax işlemcide). TIDL 11_00_06_00'da 16 bitte son 3B Softmax çıktıyı sıfırlıyordu.
3. Kenar dolgulu 2×2 / adım 1 MaxPool'ları `Slice + Concat + ReLU` ile yazılmış eşdeğer en büyük alma işlemine çevirir.
4. Dikkat bloklarını kafa başına 3 boyutlu MatMul'lara açar; 4 boyutlu Transpose kalmaz.
5. Yama evrişimi + yoğun katman + SiLU'yu tek bir 2×2 evrişimde birleştirir. Bulduğumuz hata: 384 kanallı yama çıkışını jetonlara çeviren düzleştirme (Reshape + Transpose) öykünmede doğru, kartta yanlış hesaplanıyordu; birleştirme bu düzleştirmeyi ortadan kaldırır.
6. Özgün modelle karşılaştırır (200 plakada aynı metin, olasılık farkı < 1e-4).

**`tidlCompile.py`, `tidlOcrCompile.py`:** `TIDLCompilationProvider` ile kalibrasyon ve nicemleme; ardından TI x86 öykünmesinde derlenmiş model kayan noktalı modelle karşılaştırılır. Ayarlar `model/README.md`'de. Dedektörü eğitim kümesinin doğrulama bölümünden 30 kareyle, okuyucuyu Roboflow `plaka-cript` kümesinden 50 plaka kırpımıyla kalibre ettik.

## 3. Test verisi (`test_seti/`)

```bash
python training/test_seti/uret.py                 # test-seti/ klasörünü sabit tohumdan yeniden üretir (yaklaşık 9 dk)
python training/test_seti/video_uret.py           # docs/ornek_sahne.mp4 (canlı uygulamayı kamerasız denemek için)
```

`plaka.py` kurmaca Türk plakası çizer (520×110 mm oranı, mavi şerit, Barlow Semi Condensed); `uret.py` yordamsal sahne kurar ve kamera etkilerini uygular. Ayrıntı: `test-seti/README.md`.

### Gerçek çekimle test verisi

Kameradan çekilmiş, kişisel veri içermeyen kareler eklemek için:

```bash
python training/test_seti/baski.py --adet 12 --cikti baski/kurmaca_plakalar.pdf      # kurmaca plakaları yazdır (A4, yarı ölçek)
sudo python3 src/canli.py --kaynak csi:imx708 --kaydet kareler --aralik 0.5          # kartta: 0,5 sn'de bir ham kare kaydet
python training/test_seti/etiketle.py kareler test-seti --plakalar baski/plakalar.txt --beklenen 1
```

`etiketle.py` yalnız öneri üretir: model kutu ve metin önerir, `inceleme.html` her kareyi gösterir, son kararı kareleri inceleyen kişi verir. Model kaçırdığı bir plakayı öneremeyeceği için kare başına plaka sayısı `--beklenen` ile verilir; sayısı uymayan kareler `kontrol_listesi.txt`'ye yazılır ve elle etiketlenir. Karelerde kişi, gerçek plaka ya da başka bir kişisel veri bulunmamalı.
