# Isı kaplamalı çukur örnekleri

Görseller fiziksel O1 kartında mevcut TIDL INT8 modeliyle üretildi. Web demosundaki `Model`, `detect_full_frame` ve `paint_detection_heat` kodları kullanıldı; gösterim eşiği 0,30'dur. Modelin ürettiği kutular, etiketler ve skorlar korunmuştur. Renkli kaplama kutu/skor görselleştirmesidir; nesnenin piksel maskesini veya modelin dikkat haritasını göstermez.

| Görsel | Özgün girdi | Kaynak |
|---|---|---|
| `cukur-isi-01.jpg` | `Japan_012740.jpg` / `test_000370_5bbb2795.jpg` | RDD2022 D40 |
| `cukur-isi-02.jpg` | `India_000781.jpg` / `test_000138_e576e57c.jpg` | RDD2022 D40 |
| `videodan-cukur-isi.jpg` | `yol-girdi-30fps.mp4`, sıfır tabanlı kare 69, 2,3 saniye | Karttaki kayıtlı yol videosu |

Fotoğraf kaynağı: Arya ve diğerleri, [RDD2022](https://doi.org/10.6084/m9.figshare.21431547.v1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Bu türevlerde tespit kutusu, skor etiketi ve saydam renk kaplaması eklenmiştir; fotoğrafların boyutu değiştirilmemiştir.

Video karesi, mevcut web izleyicisinin bağlantısını kesmemek için aynı dosyadan ayrıca okunup aynı kart modeli/çizim koduyla işlendi. Kasis örneği kullanılmadı; seçilen karede modelin çukur sınıfı çıktıları bulunur. [Video kökeni](../../demo/yol-girdi-30fps.json) ve [video açıklaması](../../demo/README.md).

Bunlar seçilmiş görsel örneklerdir; 493 seti ve video için yeni bağımsız doğruluk kanıtı değildir. Video karesinde bağımsız kutu etiketleri bulunmadığından tespitin doğru olduğu bu örnekle doğrulanmış sayılmaz. Kaynak/çıktı SHA256 özetleri, gerçek kutular ve skorlar [üretim kaydındadır](kaynaklar.json).

## Web arayüzü kaydı

`web-arayuzu.gif`, kartın `192.168.7.2:8765` adresindeki gerçek arayüzünün tarayıcı ekran görüntülerinden oluşturuldu. 1280×920 boyutunda, 32 kare ve 7,02 saniyedir. Video, renkli tespit kaplamaları, canlı işlem verileri ve sentetik IMU/konfor göstergeleri kaydedildi; arayüz verileri sonradan üretilmedi. GIF kare süreleri ekran görüntülerinin alındığı zaman aralıklarından hesaplandı.

GIF'in kare hızı video kaynağının veya kartın işlem FPS'sinin ölçümü değildir. Paneldeki değerler canlı demo işlem hızını gösterir; 493 görüntülük resmî test sonucuyla aynı ölçüm değildir. [Kayıt ve SHA256 bilgileri](web-arayuzu-kayit.json).
