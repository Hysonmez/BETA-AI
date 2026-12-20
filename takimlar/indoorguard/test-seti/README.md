# IndoorGuard bağımsız test seti

Bu klasör, model eğitimi ve TIDL kalibrasyonu tamamlandıktan sonra 18 Aralık 2026'da
aynı Logitech C920 kamerasıyla koridorda çekilen 32 kareyi içerir (iki çekim oturumu). Kareler eğitim
veya kalibrasyon görüntüleriyle çakışmaz. Görüntüler ham karedir; kırpılmamış,
yeniden boyutlandırılmamış veya düzenlenmemiştir.

## Senaryolar

| Önek | Kare sayısı | Koridordaki nesneler |
|---|---|---|
| `box_left_chair_far_*` | 6 | sol kenarda karton kutu, uzakta turuncu sandalye |
| `chair_near_*` | 2 | yakın mesafede turuncu sandalye |
| `chair_far_*` | 4 | uzak mesafede turuncu sandalye; sağ odada karton kutu |
| `box_near_*` | 9 | yakın mesafede (~1-2 m) karton kutu, uzakta turuncu sandalye |
| `box_mid_*` | 5 | orta mesafede (~3 m) karton kutu |
| `box_far_*` | 6 | uzak mesafede (~6 m) karton kutu |

İkinci oturumda (`box_near` ve sonrası) kamera açısı ilk oturumdan biraz farklıdır.
Yan odadan geçen kişilerin göründüğü kareler test setine alınmamıştır.

Not: Bazı karelerde yan odada mobilya görülebilir; karelerde kimliklendirilebilir kişi veya kişisel veri yoktur.

## Etiketleme kapsamı

- Sınıf sırası `siniflar.txt` dosyasındadır (0-13) ve modelin sınıf sırasıyla aynıdır.
- Etiketler YOLO biçimindedir: `<sinif_no> <cx> <cy> <genislik> <yukseklik>`,
  koordinatlar 0-1 aralığında normalize edilmiştir.
- Karelerde açıkça görünen sandalye (2) ve karton kutu (12) nesneleri, yan odanın kapısından görünenler dahil, etiketlenmiştir. Değerlendirme
  yalnızca etiketi bulunan sınıflar üzerinden yapılır (mAP bu iki sınıfın ortalamasıdır). Sırt çantası (13) sınıfı model listesinde
  durur ancak güvenilir algılanmadığı için test kapsamı dışında bırakılmıştır.
- Arka planda çok küçük kalan veya büyük ölçüde örtülen eşyalar (ör. yan odadaki ofis
  sandalyelerinin tekerlekleri, sol odadaki küçük kutular) etiketlenmemiştir.
- Karelerdeki kutu ve sandalyelerin tüm görünen gövdesi kutulanmış, kare
  kenarından taşan kısımlar kenarda kırpılmıştır.
