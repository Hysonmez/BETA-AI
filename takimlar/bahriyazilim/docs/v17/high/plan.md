# Altı eksenle tam hazırlık süresini koruyan ek deney

Keşif amaçlı H2OmniX çalışması. V1.7'nin dondurulmuş ana ağı, kör deneyleri ve ayrı kısa hazırlıklı teyit modeli değişmez. Hedef bir blok sonra başlayan on örnek üzerindeki RMS hareketin 1,5 °/s altında olup olmayacağını tahmin etmek. 80 adet bitmiş altı eksenli ölçüm giriş, 10 boş ölçüm hazırlık süresi. Dokuz karar anında yalnız o anda tamamlanmış girdiler verilir.

Farklı konumlara takılmış üç IMU'nun her biri ayrı örnek olarak kullanılır. Üç sensörün aynı anda olmasını istemiyoruz. Eğitim DMIAN 06–09'un ilk %80'inde, doğrulama sonraki %20 ile 10–11'in ilk yarısında. Ayrımda her sensör için aynı fiziksel kesim zamanı kullanılır. Deneme 01–05 ve 12–13'te bir tek IMU ile yapılır. Bu iki grup daha önce görüldüğü için kör değerlendirme sayılamaz.

İki başlangıçla geçmişe göre ölçeklenmiş jiroskop, ivme ve türevler. Öğrenilen 0,9 üst kantili 1,50 °/s altında ve olasılığı en az 0,90 olan ilk adayı bağımsız öner. Buna ek olarak, doğrulama grubunda en az 30 kabul, en çok %3 hata, 06–09 son kesitinde en az 5 kabul ve en çok %5 hata sağlayan en fazla kapsamalı olasılık sınırını dene. İkinci kipte de ortanca tahminin sınırı aşmasına izin verme. Başarısızsa ilk kuralı koru. Geç doğrulamayı, sensörler arası eşlemeyi, hareket sınırını veya hazırlık süresini değiştirerek erken isabet üretme.
