# test-seti/

Jüri Heyeti modeli bu veriyle test edecek. Biçim, [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) sayfasındaki nesne tespiti biçimi. Plaka metinleri için ayrıca bir klasör ekledik; "Diğer" maddesi gereği bunu burada açıklıyoruz.

```text
test-seti/
├── siniflar.txt              tek sınıf: plaka
├── goruntuler/sentetik_001.jpg … sentetik_240.jpg    1280×720
├── etiketler/sentetik_001.txt                         YOLO: 0 x_merkez y_merkez genislik yukseklik
├── metinler/sentetik_001.txt                          etiket dosyasıyla satır satır eşleşir; her satır o kutudaki plakanın metni (boşluksuz, ör. 34ABC123)
└── kosullar.csv                                       her plakanın üretim koşulu (genişlik, uzaklık, açılar, bulanıklık, ışık, gürültü, JPEG kalitesi)
```

Plakasız görüntülerin `etiketler/` ve `metinler/` dosyaları boş.

## İçerik

| | |
|---|---|
| Görüntü | 240 (199'unda plaka var, 41'i plakasız) |
| Plaka | 253 (149 görüntüde 1, 46 görüntüde 2, 4 görüntüde 3) |
| Plaka kutusu genişliği | 52–309 piksel: 16 plaka 60 pikselin altında, 103 plaka 60–100, 94 plaka 100–180, 40 plaka 180 ve üstü |
| Uzaklık | 2,3–13,2 m (yatay görüş açısı 46,8° olan kamera için) |
| Bakış açısı | yatay ±38°, düşey −6…+24°, dönme ±6° |
| Kamera etkileri | odak bulanıklığı σ 0–1,2 px, hareket bulanıklığı 0–7 px, ışık kazancı 0,5–1,2, algılayıcı gürültüsü σ 0,5–7, JPEG kalitesi 72–95; 51 plakada kısmi gölge |
| Çeldiriciler | plakaya benzeyen yazılı tabelalar, plakasız araçlar |

## Neden sentetik

Şartnamenin 8. maddesi açık kaynak repoda kişisel veri bulunmasını yasaklıyor; gerçek araç plakası ve yüz de bu kapsamda. Bu yüzden test setinde gerçek araç, gerçek plaka, kişi ya da konum yok:

- Plaka numaralarını rastgele ürettik; hiçbiri gerçek bir araçtan alınmadı.
- Araçları, zemini ve tabelaları program çiziyor; hiç fotoğraf kullanmadık.
- Yazı tipi Barlow Semi Condensed (SIL OFL 1.1).

Seti `training/test_seti/uret.py` sabit bir tohumdan (20261220) üretiyor; aynı tohum aynı görüntüleri bayt bayt veriyor. Üretim değişkenlerini kameranın ölçülen değerlerinden aldık (odak uzaklığı, 8 ms pozlama sınırı). Bunları modelin sonucuna bakarak ayarlamadık, zor örnekleri de ayıklamadık.

## Eğitim verisinden ayrılığı

Eğitimde yalnız gerçek fotoğraflar ve video kareleri kullanıldı (ana README, "Model"). Bu setteki görüntülerin hiçbiri eğitimde yok; eğitimde hiç sentetik görüntü kullanmadık. Demo videosunda da kameraya o an üretilmiş yeni plakalar gösteriyoruz. Model test setindeki plakaları ezberlemiş olsaydı bile bu yeni plakaları okuyamazdı.

## Sınırı

Sentetik görüntü gerçek sahnenin yerini tutmuyor; gerçek araç gövdesi, yansıma, kir ve hava koşulları burada yok. Gerçek ortamdaki başarımı demo videosunda ve ana README'deki saha ölçümlerinde gösteriyoruz. Kameradan çekilmiş, kurmaca plakalı kareler eklemek için bkz. `training/README.md` → "Gerçek çekimle test verisi".
