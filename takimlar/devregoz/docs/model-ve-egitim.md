# Model ve eğitim

Sıfırdan model eğitmek için genellikle binlerce görüntü gerekir. Bunun yerine COCO ile eğitilmiş hazır bir TI modelinden başladık ve onu kendi çektiğimiz kart görüntüleriyle bu işe uyarladık (ince ayar).

```mermaid
flowchart TD
  A["Kartları kamerayla çekme"] --> B["Hareketsiz kareleri seçme"]
  B --> C["Referans kareyi elle etiketleme,<br/>kutuları diğer karelere taşıma, gözle kontrol"]
  C --> D["Duruşa göre ayırma:<br/>eğitim, doğrulama, test"]
  D --> E["Döndürme, ışık değişimi ve<br/>sentetik kareler (yalnız eğitim)"]
  E --> F["İnce ayar<br/>PyTorch, MMDetection"]
  F --> G["Doğrulama karelerinde<br/>aday seçimi"]
  G --> H["ONNX'e aktarma"]
  H --> I["INT8 derleme<br/>20 kalibrasyon karesi"]
  I --> J["O1'de resmî ölçüm<br/>45 test karesi"]
  J -- "sonuç yetersizse yeni duruş ya da sınıf" --> A
```

## Kullanılan modeller

| Model | Nerede | Amaç |
|---|---|---|
| YOLOX-nano, 416×416 (TI, hazır) | O1 | Kartın ve araç zincirinin çalıştığını doğrulamak; teslimde kullanılmaz |
| YOLOX-tiny-lite, COCO ağırlığı (TI, hazır) | bilgisayar | Eğitimin başlangıç noktası |
| Devregoz V1, V2, V3 | bilgisayar ve O1 | Ara sürümler |
| **Devregoz V4** | **O1** | **Teslim edilen model** |

YOLOX-tiny-lite'ı seçtik, çünkü "lite" ailesi TI hızlandırıcısı için düzenlenmiştir: bütün katmanları C7x/MMA'da çalışır ve işlemciye geri dönüş olmaz.

## Model

| | |
|---|---|
| Mimari | YOLOX-tiny-lite: CSPDarknet gövde, PAFPN boyun, ayrık başlık; SiLU yerine ReLU |
| Giriş | 1×3×640×640, BGR, float32, 0-255, normalizasyon yok |
| Çıkış | `dets` N×5 (kutu ve skor), `labels` N |
| Parametre | 5.027.739 |
| İşlem | 7,57 GMAC, yalnız evrişim katmanları (ONNX grafiğinden) |
| Dosya boyutu | ONNX 20,2 MB (float32); derlenmiş INT8 ağ 6,8 MB ve giriş/çıkış tanımı 0,19 MB |
| Ön eğitim | TI edgeai-modelzoo COCO ağırlığı |

Sınıf sırası `test-seti/siniflar.txt` dosyasındadır.

## Veri

| Kaynak | Nasıl üretildi |
|---|---|
| Gerçek webcam kareleri | Kartlar elle döndürülerek kaydedildi, hareketsiz ve elsiz kareler seçildi |
| Döndürülmüş kopyalar | Gerçek karenin yönü, ölçeği, parlaklığı ve gürültüsü değiştirildi |
| Sentetik kareler | Kart, webcam karesinden ya da telefon fotoğrafından kesilip boş zemine farklı yön ve ışıkla yerleştirildi |
| Boş zemin | Kart bulunmayan kareler; yanlış tespiti azaltmak için |

Etiketleme: her kartın bir referans karesi elle etiketlendi. Kutular diğer karelere SIFT eşleşmesi ve homografiyle taşındı, sonra gözle kontrol edildi. Yüksek parçaların kamera açısından doğan kayması parça yüksekliğiyle düzeltildi. Etiketlemede model önerisi kullanılmadı. Kablo ve fişler etiketlenmedi.

Eğitim, doğrulama ve test ayrımı kartın duruşuna göredir. `training/split.py` aynı ya da çok benzer görüntü iki kümede bulunursa durur.

| Sürüm | Eğitim görüntüsü | Doğrulama |
|---|---|---|
| V1 | 834 | 4 |
| V2 | 1.127 (58 boş zemin) | 8 |
| V3 | 1.317 (58 boş zemin) | 9 |
| V4 (son) | 1.653 (58 boş zemin), 32.757 kutu | 11, 228 kutu |

## Eğitim ayarları

| Ayar | Değer |
|---|---|
| Çerçeve | TI edgeai-mmdetection r11.0, MMEngine 0.10.7, V1-V3: PyTorch 2.4.0 (CPU); V4: PyTorch 2.7.1, CUDA 12.8 (RTX 5070 Ti) |
| Optimizasyon | SGD, momentum 0,9, Nesterov, ağırlık azaltma 0,0005 |
| Öğrenme oranı | 0,000625; ısınma, kosinüs azalma, son epoch'larda sabit |
| Yığın | 4 görüntü |
| Artırma | Mosaic, ölçek 0,8-1,2, HSV; ayna çevirme yok |
| Epoch | V1: 24. V2: V1 üzerine 7. V3: V2 üzerine 5. V4: V3 üzerine 20 (son 5'i Mosaic'siz ve sabit oranla), 13 dakika |
| Ağırlık ortalaması | EMA 0,0001 |
| Seçim | V1 ve V2: doğrulamada en yüksek AP50. V3: aday epoch 1 ve 5, uygulamanın kendi değerlendirme koduyla doğrulama karelerinde karşılaştırıldı (mAP 0,976 ve 0,990), 5 seçildi. V4: epoch 18, 19, 20 aynı yolla karşılaştırıldı (üçünde de mAP 0,990); en az hatalı ve en son aday olan 19 test setine bakılmadan seçildi |
| Tohum | 42 |

V2'de 9 sınıflı başlık 12 sınıfa genişletildi; eski sınıfların ağırlıkları korundu, yeni USB sınıfları `usb` ağırlığından başlatıldı. V4'te başlık 14 sınıfa genişletildi; soğutucu `entegre`, jumper `pin_header` ağırlığından başlatıldı.

## Derleme

ONNX model, edgeai-tidl-tools 11_00_06_00 ile INT8 derlenir; ilk evrişim ile kutu, nesne ve sınıf çıkışları 16 bit tutulur (TI'nin bu model için önerdiği ayar). Kalibrasyonda dört karttan ve boş zeminden 20 eğitim karesi kullanılır (`training/calib_list.py`). Güven ve NMS eşikleri `model/manifest.json` dosyasından prototxt'ye yazılır. Katman raporu, düğümlerin hızlandırıcıya ayrılıp ayrılmadığını gösterir: 271 düğümün 271'i hızlandırıcıda, işlemcide 0.

Komutlar: [olcum.md](olcum.md).
