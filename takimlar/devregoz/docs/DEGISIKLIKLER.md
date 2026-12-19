# Değişiklik kaydı

Tarihler 2026, saatler TSİ. Ölçümler belirtilen küme içindir, resmî test sonucu değildir.

## Model

| Sürüm | Ne değişti | Ölçülen sonuç |
|---|---|---|
| V1 (19 Aralık 20.29) | 9 sınıf, 24 epoch. Gerçek ve sentetik webcam kareleri, telefon fotoğrafından sentetik kareler | 8 doğrulama karesinde eşik 0,40 ile 145 doğru, 10 yanlış, 7 kaçan (bilgisayar, FP32) |
| V2 (19 Aralık 21.36) | 12 sınıf. Kablolu O1 kareleri, yapıştırılmış USB-B örnekleri, boş zemin kareleri. V1 ağırlığından 7 epoch | Aynı karelerde USB tek sınıf sayılınca 150 doğru, 1 yanlış, 2 kaçan (bilgisayar, FP32). Uno'da USB-B 5 duruşun 2'sinde |
| V3 (19 Aralık 22.00) | Uno'nun tamamı eğitimde. V2 ağırlığından 5 epoch, canlı eşik 0,50 | 45 test karesinde mAP@0.5 0,983 (bilgisayar, FP32); V2 aynı sette 0,896 |
| V4 (19 Aralık 23.35) | 14 sınıf: soğutucu ve jumper. Farklı açılarda 21 yeni Zybo ve NUCLEO duruşu, sıkı etiketler. V3 ağırlığından 20 epoch, 16 bit kutu çıkışı | Aynı 45 kare ve düzeltilmiş etiketlerle, ortak 12 sınıfta mAP@0.5 0,991 (V3: 0,963), kaçan 11 (V3: 58), yanlış 16 (V3: 37) (bilgisayar, FP32) |

## Uygulama

| Tarih | Değişiklik |
|---|---|
| 18 Aralık | Takım iskeleti, çıkarım yolu, testler |
| 19 Aralık 18.52 | HDMI, ses jakı ve kayar anahtar sınıfları |
| 19 Aralık 20.17 | Referans model O1 hızlandırıcısında çalıştı |
| 19 Aralık 20.27 | Tek komutla kart kurulumu, kamera 60 saniyede 1.799 kare (sınır 1.710) |
| 19 Aralık 20.41 | Derlemede kalibrasyon kare sayısı seçilebilir |
| 19 Aralık 21.00 | Görüntü tespitten bağımsız, sayfada adım süreleri |
| 19 Aralık 21.16 | USB dört sınıf, ön işleme 65 ms'den 22 ms'ye |
| 19 Aralık 21.45 | Kart otomatik tanınıyor; bellek, işlemci ve sıcaklık sayfada; kullanılmayan araçlar ve çıktı biçimleri kaldırıldı |
| 19 Aralık 22.06 | Canlı görüntüde bir parçaya tek etiket; test seti donduruldu (45 kare) |
| 19 Aralık 23.04 | Test etiketleri sıkılaştırıldı, soğutucu ve jumper eklendi (45 görüntü aynı, 880 kutu) |
| 19 Aralık 23.35 | Sayfa yenilendi: koyu ve açık tema, yüzde renk dilimleri, daire ya da çubuk gösterge, açılan panel; görüntü iki iş parçacığında çizilir |
| 20 Aralık 00.37 | V4 resmî ölçümü, 10 dakika kararlılık, kamera kopması ve kamerasız mod kartta denendi; performans, haberleşme, test ve süreç belgeleri eklendi |
