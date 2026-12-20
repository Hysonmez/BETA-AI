# YouthX · 17 Aralık 2026 model karşılaştırması

**Öneri:** Gemstone'da hızlı alarm adayını operatör gözetiminde, bağımsız kumaş kontrolünden sonra deneyin. Modeller makineyi otomatik durdurmak üzere devreye alınmadı. Canlı hareketli bant, aydınlatma değişimi ve gerçek mekanik gecikme henüz ölçülmedi.

## Telefon verisi

750 gönderilik arşivden hazırlanan YouthX750.zip kullanıldı. Yeni eğitimlerde temiz kumaş diye işaretlenmiş bir Ay görüntüsü çıkarıldı. Eğitimde 422 kusurlu ve 11 temiz kare kaldı. Eşik seçmek ve model seçmek için 62 kusurlu, 3 temiz doğrulama karesi vardı. Aşağıdaki sonuçlar aynı 94 kusurlu ve 15 temiz test karesindendir. K kodları kümeler arasında ayrıldı. Aynı kumaşa farklı kodlar verilmişse benzer örnekler bulunabilir. Test kümesi önceki denemede de kullanıldı. Son yarışma değerlendirmesi için yeni bir grup gerekir.

| Model | Eşik | Yakalanan kusurlu kare | Yanlış alarm | En az bir doğru tür ve kutu | mAP50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n 512 | 0,25 | 54/94 | 1/15 | 26/94 | %19,93 |
| YOLO11s 576 | 0,25 | 79/94 | 3/15 | 39/94 | %26,72 |
| YOLO11s 576 | 0,14 | 89/94 | 5/15 | 48/94 | %26,72 |
| DINOv2-S/14 ve bölgesel sınıflandırıcı | 0,4567 | 86/94 | 1/15 | Uygulanmaz | Uygulanmaz |

Alarm sütunları Mac'te ONNX ile ölçüldü. Eşleşme, aynı tür ve en az 0,50 IoU gerektirir. mAP50 test değerleri Colab'da çok sayıda eşik üzerinden hesaplandı. YOLO11s 47 turda erken durdu. Test mAP50–95 %8,59. Sınıf AP50 değerleri yağ %6,88, renk %33,30, delik %50,31 ve kesik %16,37. Önceki model sırasıyla %11,38, %34,19, %29,97 ve %4,20 aldı. Kutuların büyüklüğü ve etiket yorumları değişken. Model hâlâ özellikle yağı kaçırıyor.

DINOv2 alarmı yalnızca kusur varlığı için 100/109 doğru karar (%91,74) ve %92,41 dengeli doğruluk verdi. Her kareye kusurlu demek bile bu dağılımda %86,24 ham doğruluk verir. DINOv2 ağırlıkları donduruldu. İşaretli kutular içinde yüksek puanlı bölgeleri öğrenen üç doğrusal katmanın ağırlık ortalaması kullanıldı. Doğrulama için sadece üç temiz fotoğraf olması iki modelin eşik seçiminde de büyük belirsizlik yaratıyor.

## Gemstone üzerinde çevrimdışı ölçüm

Sabit RGB önizleme bölgesi x=58, y=8, genişlik=160, yükseklik=164. Bu testlerde tüm karelerin etiketleri esas alındı. Bazı kusur kutuları denetim bölgesinin dışına taşıyor.

| Yöntem | Yağ | Delik | Renk | Diğer | Temiz karede yanlış alarm | Medyan süre |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DINOv2, telefondan öğrenilmiş sabit model | 11/14 | 4/5 | 5/5 | 5/5 | 0/10 | 3802,8 ms |
| Küçük doğrusal model, grup çapraz doğrulaması | 13/14 | 5/5 | 5/5 | 5/5 | 2/10 | 27,52 ms |

Bu sütunlar ilgili kusur bulunan karede alarm sayısını gösterir. Alarmın kusur türünü tanıdığı anlamına gelmez. DINOv2 beş boş düzenek karesinde de alarm verdi. Boş düzenek ayrı kontrol edilmeli. Küçük model 39 kumaş karesindeki altı kayıt grubunun her birini sırayla dışarıda bırakarak değerlendirildi. Son edge.npz bu 39 karenin tamamından öğrenildi. Bunun için bağımsız yeni test yoktur. Süreler yalnızca model ve ön işlem içindir. Cihaz ve telefon değerlendirmeleri doğrudan karşılaştırılamaz.

## Kullanım

Paketin içinde stop-v2/edge.npz CPU modeli, stop-v2/alarm.onnx DINOv2 ikili modeli ve detect-v2/best.onnx dört sınıflı dedektördür. Her dosyayı kendi eşik ve ön işlemiyle kullanın. Gemstone'daki ilk iki alarm modeli takım dizininde runs/deneme-v2 içinde duruyor. Aktif operatör paneli değiştirilmedi.

Küçük modeli kullanmak için yalnızca NumPy yeterlidir. Aşağıdaki kod tam RGB uint8 önizleme bekler. Girdi daha önce kırpılmamalı. Donanım değiştiğinde bölgeyi ve modeli tekrar doğrulayın.

```python
from training.edge_alarm import EdgeAlarm
alarm = EdgeAlarm('stop-v2/edge.npz')
# Sadece kumaşın doğrulandığı karelerde çağrılır
def needs_review(preview_rgb):
    return alarm.margin(preview_rgb) >= 0
```

ONNX kontrolü için NumPy, Pillow, ONNX Runtime ve dedektör için OpenCV kullanın. Veri ZIP'i paket dışındadır. Komutları paket kökünden çalıştırın.

```sh
python3 training/check_alarm.py stop-v2/alarm.onnx YouthX750.zip
python3 training/check_detector.py detect-v2/best.onnx YouthX750.zip --threshold 0.25
```

YOLO11s için training/YouthX-v2.ipynb defterini T4 ile çalıştırın. DINOv2 için yerel facebook/dinov2-small model klasöründe config.json ve model.safetensors gerekir. PyTorch, Transformers, Pillow, NumPy ve ONNX kullanın.

```sh
python3 training/fabric_encoder.py YouthX750.zip dinov2-small emb
python3 training/train_alarm.py YouthX750.zip emb retrained --test
python3 training/export_alarm.py dinov2-small retrained
```

Gemstone modeli için etiketli kayıt dizinini ve bölge dosyasını verin. Yeni bir çıktı adı seçin.

```sh
python3 training/edge_alarm.py runs/inspection-photos runs/operator-roi.json edge-new.npz
```

Yeniden değerlendirmede her kumaşa tek K kodu verin. Temiz karelerde gölge, kırışıklık ve dikiş de bulunsun. Her yağ izi ve her kesik için ayrı, sıkı bir kutu işaretleyin. Aynı fiziksel kesik tüm fotoğraflarda aynı sınıfta kalsın. Yeni kayıtları eğitimden önce bağımsız test için ayırın.
