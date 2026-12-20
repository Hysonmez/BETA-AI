> Arşiv kaydıdır. Güncel seçim, kaynak örtüşmesi bulguları ve ölçüm kapsamı için [teslim kararına](teslim-karari.md) bakın. 666 seti bağımsız saha doğruluğu sayılmaz.

# Geliştirme ölçümleri ve pilot test ayrıntıları

### YOLOX yol görüntüsü ölçümleri

Fiziksel Gemstone O1’de 8 fotoğraf ve üç kayıtlı yol videosundan 108 kare işlendi. Her karede 15 pencere tarandı. Skor eşiği ve NMS IoU eşiği 0,30 olarak ayarlandı. Ölçüm pencere hazırlama, çıkarım ve kutu birleştirmeyi kapsar. Dosya okuma, tarayıcı aktarımı ve IMU bu sürelere dahil edilmedi. Video girişleri saniyede 3 kareyle örneklendi. Tablodaki hız, kaydedilen işleme sürelerinden hesaplandı.

| Girdi | Kare | Doğrulanan TIDL çağrısı | Ort. (ms/kare) | p95 (ms/kare) | İşleme hızı (kare/sn) |
|---|---:|---:|---:|---:|---:|
| [Fotoğraflar](olcumler/yolox-fotograf.json) | 8 | 120 | 290,9 | 303,1 | 3,44 |
| [Şehir içi](olcumler/yolox-video-sehir.json) | 36 | 540 | 290,2 | 313,2 | 3,45 |
| [Kasaba yolu](olcumler/yolox-video-kasaba.json) | 36 | 540 | 277,1 | 279,0 | 3,61 |
| [Otoyol](olcumler/yolox-video-acik-yol.json) | 36 | 540 | 276,8 | 279,7 | 3,61 |

### Önceki resmî pilot koşusu, 15 Aralık 2026

Bu önceki koşuda betik 15 sabit pencere ve 0,30 skor eşiği kullandı. Fiziksel O1’de geçerli bir sonuç dosyası yazdı. Kart Ubuntu 24.04 ve Edge AI 11.0 kullanıyordu. Referans Ubuntu 22.04 ortamında ölçüm bekleniyor. [Ham sonuç](olcumler/juri-pilot-sonuc.json)

| Ölçüm | Pilot sonuç |
|---|---:|
| mAP@0.5 | 0,000 |
| Çukur AP@0.5 | 0,000 |
| Kasis AP@0.5 | 0,000 |
| Ortalama / p95 gecikme | 277,4 / 284,3 ms |
| İşleme hızı | 3,60 kare/sn |
| Ölçülen kare / doğrulanmış TIDL çağrısı | 8 / 120 |

Bu fotoğraflarda aynı sınıftan hiçbir tahmin, etiketli kutuyla 0,50 IoU koşulunu karşılamadı. En yüksek aynı sınıf IoU değeri 0,129 oldu. Sabit pencereler kasis-01.jpg etiketini tamamen ıskaladı. Kasis-02.jpg etiketinin en fazla %44’ü tek bir pencereye girdi. [Kutu ve pencere incelemesi](olcumler/juri-pilot-kutu-inceleme.json) Geliştirme denemelerinde kaldırım dubası ve araç gölgesi yanlış kasis alarmı üretmişti.

### Araç kamerasıyla ek çukur değerlendirmesi

Eğitimde kullanılmayan IRD v1.0.0 Dashcam bölümünden, model çıktısına bakılmadan sınıf listelerinde eşit aralıklarla 10 pozitif ve 6 negatif kare seçildi. Üç indirme zaman aşımına uğradı. İndirilebilen 13 karede yayımlanmış YOLO kutuları COCO biçimine aktarıldı. Görseller en fazla 1920 × 1080 piksele ölçeklendi. Fiziksel Gemstone O1 aynı model, pencere düzeni ve skor eşiğiyle çalıştırıldı.

| Ölçüm | Sonuç |
|---|---:|
| Kare (pozitif / negatif) | 13 (8 / 5) |
| Etiketli çukur | 11 |
| Doğrulanan TIDL çağrısı | 195 |
| Çukur AP@0.5 | 0,099 |
| Ortalama / p95 gecikme | 287,2 / 289,0 ms |

Beş çukur tahmininden biri 0,50 IoU koşulunu karşıladı. IRD’nin bu araç kamerası bölümünde kasis örneği etiketlenmediği için yalnızca çukur AP’si raporlandı. Bu ek ölçüm iki sınıflı pilot jüri sonucunu değiştirmez. [Test kimlikleri, kutular ve skorlar](olcumler/yolox-ird-dashcam.json) · [IRD v1.0.0 kaynak ve atıf](https://doi.org/10.5281/zenodo.21370736) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

### Demo videosunda görsel etiket kontrolü

Daha önce kullanılan yol videosundan sabit aralıkla sekiz kare seçildi. Görüntüler kutular çizilmeden incelendi, ardından aynı kareler kartta yeniden çalıştırıldı. Yedi karede belirgin çukur veya kasis görülmedi. Bir karedeki küçük çöküntü belirsiz olarak işaretlendi. Model sekiz karede 7 çukur ve 1 kasis kutusu üretti. 10,67. saniyedeki yüksek skorlu kasis kutusu yaya geçidi çizgilerine denk geldi. Kesin pozitif kutu bulunmadığı için bu kontrolde AP hesaplanmadı. [Kare seçimi, etiket incelemesi ve kart tahminleri](olcumler/yolox-demo-video-etiket-inceleme.json)

### IMU ve sentetik füzyon ölçümleri

- **60 saniyelik gerçek masaüstü IMU kaydı:** 6.176 örnek, yaklaşık 103 Hz, p95 örnek aralığı 9,88 ms, en uzun aralık 10,98 ms. [Ham kayıt](olcumler/imu-masaustu-60sn.csv)
- **Altı konumlu kalibrasyon:** Ayrı sabit kontrol kaydında ivme normu hatası 0,0461’den 0,0048 m/s²’ye, jiroskop ortalama vektör normu 0,890’dan 0,035 °/s’ye düştü. [Kalibrasyon katsayıları ve konum istatistikleri](olcumler/imu-kalibrasyon.json) · [Kontrol yöntemi](prototip-ve-kalibrasyon.md)
- **İlk sentetik yama modeli:** TIDL, 180 karenin tamamında çalıştı. CPU ile 174 karede sınıf, dört olayın tamamında tür ve zaman eşleşti. Bu ölçüm 32×32 yama modeli ve sentetik IMU senaryosuna aittir. [CPU ve TIDL karşılaştırması](olcumler/sentetik-fuzyon.json)

### Pilot sette çıkarım yöntemi karşılaştırması

Aynı sekiz pilot fotoğrafta fiziksel Gemstone O1, 0,30 skor eşiği ve mAP@0.5 kullanıldı. Tam kare denemeleri, hata analizi için daha önce incelenmiş pilot set üzerindedir.

| Yöntem | Çukur AP@0.5 | Kasis AP@0.5 | mAP@0.5 | FPS |
|---|---:|---:|---:|---:|
| 15 sabit pencere | %0,0 | %0,0 | %0,0 | 3,60 |
| Tam kare | %27,1 | %0,0 | %13,5 | 40,74 |
| Tam kare ve üç yol penceresi | %11,6 | %0,0 | %5,8 | 12,10 |

Tam kare, bu pilotta çukur sınıfına katkı sağladı. Üç ek pencere daha çok aday üretti, ancak AP ve hız düştü. Kasis için üç yöntemde de 0,50 IoU ile doğru eşleşme elde edilmedi. [Kutu ve süre ölçümleri](olcumler/yolox-pilot-yontem-karsilastirma.json)

### Güncel tam kare ölçümü

15 Aralık 2026’da resmî betik fiziksel O1 üzerinde 0,05 skor eşiğiyle çevrimdışı çalıştı. Sekiz fotoğrafta mAP@0.5 **0,135**, çukur AP **0,271** ve kasis AP **0,000**. Önceki 15 pencereli sonuç **0,000** idi. Yukarıdaki 0,30 eşikli yöntem karşılaştırması ayrı bir tanı koşusudur. 49,2 FPS kaydı da yalnızca ön işleme ve tek model çağrısını zamanlayan ayrı hız profilidir. [Resmî tam kare pilot sonucu](olcumler/juri-pilot-tam-kare-sonuc.json) · [Tek model çağrısı profili](olcumler/yolox-hiz-profili.json)

### 666 görsellik iç test, 15 Aralık 2026

Fiziksel O1 üzerinde Ubuntu 24.04 ve Edge AI 11.0 ile mevcut tam kare değerlendirici, `/home/gemstone/test666` setinde TIDL INT8 kullanılarak yeniden çalıştırıldı. Skor eşiği 0,05 idi. 666 görselde 1.231 etiket (655 çukur, 258 kasis, 318 araç) ve 666 TIDL çağrısı vardı. Sonuç: mAP@0.5 **0,649640**, çukur AP **0,378424**, kasis AP **0,920855**, **47,86 FPS**, ortalama **20,89 ms**, p95 **24,24 ms**. [Kartın ürettiği ham sonuç](olcumler/ic-test-666-tam-kare-sonuc.json)

Sette eksik görsel, yinelenen görsel adı ve geçersiz görüntü kimliğine bağlı etiket bulunmadı. Etiket dosyasının SHA-256 özeti `6ede490aa4c4b38a43aee71bf784c3f1dc5b38591f74f000d3a0d06e95a5d1a1`; ONNX dosyasının özeti `eb8f6b0b3508e985c6ad5c92a111228e0bf10f172624067dfffd863c1cc46879`. Eğitim ve doğrulama arşivlerine karşı görsel örtüşme taraması yapılmadığı için setin bağımsızlığı henüz doğrulanmadı. Takımın önceki aynı set beyanı 48,9 FPS ve 20,5 ms idi; o koşunun ham çıktısı ve tarihi repoda yok. Önceki pencereli iç test için bildirilen mAP@0.5 %0,6; onun da ham çıktısı ve tarihi doğrulanamadı.
