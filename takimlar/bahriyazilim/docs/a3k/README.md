# A3 kısa kesit · İki aşamalı gerçek dolum

![Zaman içinde ölçümler ve 42 görsel etiket](dolum.svg)

**Soru** — Kamera sabitken sistem, arada duran dolumu izleyip suyun 12 cm çizgisine yaklaşmasını haber verebiliyor mu?

Mac üzerinde ONNX CPU ile ilk ön uyarı 40,0 sn’de geldi. Cetveldeki geçişi 49–51 sn aralığında gözledik. Ön uyarı yaklaşık **9–11 sn önce**, eşik bildirimi ise 53,6 sn’de, yaklaşık **2,6–4,6 sn sonra** geldi. İlk uyarıdaki kalan süre tahminiyle gerçekleşen süre farklı olabilir. 21–31 sn duraklamasında 51 karenin hiçbirinde uyarı oluşmadı.

## Tekrar çalıştırma

Takım klasöründe Python, NumPy ve ONNX Runtime yeterli. İnternet, video çözücü veya kamera gerekmiyor. CPU için şu iki komutu kullanın.

```bash
python3 -B src/saha.py --motor cpu --out sonuclar-a3k
python3 -B training/saha_stres.py --out sonuclar-a3k/stres.json
```

İlk komutun çıktısı her yöntem için zaman, yükseklik, durum, süre tahmini ve optik düzeltmeyi içeren CSV dosyaları ile saha.json özetidir. O1’de TIDL ortamı hazırsa ilk komutta `--motor tidl8` kullanılabilir. Bu kesitteki yeni sonuçlar Mac CPU ölçümüdür. Önceki O1 ölçümleri ayrı sürümlere aittir.

Normal `bash degerlendir.sh` çalıştırması da standart testten sonra V5.7’yi aynı ağ oturumuyla yürütür. Sonuç dizininde `gercek/saha.json` ve `gercek/v57.csv` oluşur. Ana `sonuc.json` içindeki 500 yapay karenin paydasına, zaman ölçümüne ve başarı oranına bu kayıt karışmaz.

## Aynı karelerde yöntem karşılaştırması

| Yöntem | ±0,5 cm | ±0,3 cm | Ortalama mutlak hata | Hatanın 95. yüzdeliği | Duraklamada uyarılı kare |
|---|---:|---:|---:|---:|---:|
| En güçlü yatay kenar + takip | 17/42 | 13/42 | 2,197 cm | 8,864 cm | 51/51 |
| Önceki boş kap algoritması, aynı hızlı başlangıç | 39/42 | 35/42 | 0,181 cm | 0,551 cm | 0/51 |
| V5.7, ağ katkısı kapalı | 42/42 | 39/42 | 0,129 cm | 0,308 cm | 0/51 |
| V5.7, AQUA-Net açık | 42/42 | 39/42 | 0,138 cm | 0,309 cm | 0/51 |

[Ölçüm çıktısı](saha.json) · [Karşılaştırma kodu](../../src/saha.py) · [Optik düzeltme](../../src/serit.py)

Ham kenar yöntemi sabit kabın kenarını seviye sanarak ilk ölçümde eşik bildirimi veriyor. Diğer üç yöntemde ilk uyarı ve eşik zamanı aynı. V5.7, benekli fonda su sabit parlak bir şeridi örttüğünde şeridin kaybolduğu bölgeyi kontrol ediyor. En az yedi dikey şeritte üç ardışık satırda kararma ve karşılık gelen bir kenar gerekiyor. Düzeltme yalnız mevcut çizgiyi konumlandırıyor. Bu koşuda 16 kareye uygulandı. Okuma sayısı 323/349 olarak kaldı. Bu oran başlangıçtaki kuru anları ve şiddetli çalkantıyı da içeriyor.

Bu kesitte iyileşme optik düzeltmeden geliyor. Ağ kapalıyken ortalama hata biraz daha düşük. [Uzun kaydın yeniden işlenmesinde](onceki.json) aynı V5.7 yönteminde ağ açıkken eşik 63,6 sn’de, kapalıyken 66,6 sn’de bildirildi. Bunlar uzun videonun saatidir. İki kesit aynı fiziksel doluma aittir. Beyaz fonda A2 ilk uyarısı 62,8 sn’de kaldı. Kuru kontrol A1’de 257 karede sıfır seviye okuması vardı. Bu üç tam kayıt yayımlanmadığı için özetleri dışarıdan yeniden üretilemez.

## Görsel etiketlerin denetimi

[Anonim kap verisi](../../test-seti/gercek/a3k.npz) · [Etiketler ve olay aralıkları](../../test-seti/gercek/cetvel.json)

70,78 sn’lik kesit uzun A3’ün yaklaşık 13,4. saniyesinden başlıyor. Kamera görüntüsünün yalnızca 15 cm yüksekliğe karşılık gelen kap bölgesi 160 × 192 RGB olarak saklandı. Üst 12 satır mahremiyet için sabit gri. Ses, tam kareler, cihaz ve konum bilgileri yok. İlk saniyede 10 Hz ile gerçek 10 kare kullanıldı. Sonrasında 5 Hz ile 349 kare ölçüme ayrıldı. Yalnız 5 Hz ile başlatıldığında su dökülmeden önce 10 sabit kare bulunamıyor ve referans reddediliyor. Karşılaştırma tablosundaki tüm yöntemler aynı hızlı başlangıcı kullanıyor.

Aşağıda her satırda soldan sağa altı zaman noktası var. İlk satır 21, 23, 25, 27, 29 ve 31. saniyeleri gösteriyor. Diğer satırlar 35–70 sn arasını birer saniye arayla kapsıyor. Cetvel yanında suyun görünen üst sınırı, tekil sıçramalar dışarıda bırakılarak görsel olarak yaklaşık 0,1 cm’ye yuvarlandı. Etiketleri Codex görüntülerden çıkardı. Kamera açısı, su hareketi ve köpük belirsizlik yaratıyor. Bunlar ikinci bir sensörle doğrulanmış ölçümler değil. Çalkantılı ilk dökme ve 32–34 sn’deki köpük için cetvel etiketi yok. Bu anlar takipten çıkarılmadı. Etiketsiz kareler doğruluk hesabına katılmıyor. Etiketli olup okunamayan kare isabetsiz sayılıyor. Ortalama hata yalnızca okunan etiketlerde hesaplanıyor.

![Sıralı cetvel kesitleri](cetvel.png)

## Dayanıklılık

Aynı görüntü üzerinde kalibrasyon sonrası tek değişkenli yazılım sınamaları yapıldı. [Tüm sonuçlar](stres.json) ve [üretim kodu](../../training/saha_stres.py) erişime açık.

| Koşul | Önceki yöntem ±0,5 cm | V5.7 ±0,5 cm |
|---|---:|---:|
| RGB değerlerine 12 ekleme | 39/42 | 42/42 |
| RGB değerlerinden 12 çıkarma | 39/42 | 39/42 |
| İki piksel yukarı veya aşağı kayma | Her yönde 39/42 | Her yönde 42/42 |
| Saniyede bir kare kaybı | 37/42 | 42/42 |
| Dikey bulanıklık | 39/42 | 42/42 |

Karanlıklaştırmada kazanım kayboluyor. Bulanıklıkta eşik bildirimi 50,8 sn’ye kayıyor. Gerçek ölçümün görüntü koşullarına duyarlılığı sürüyor.

**Kapsam** — A3 geliştirme sırasında görüldü. Optik düzeltme bu örnek incelenerek tasarlandı. 42 etiket aynı çekimden geliyor. Farklı ışık ve kayma koşulları bağımsız deney sayısını artırmaz. Gerçek sintinede yağ, hareket, titreşim ve başka kap geometrileri henüz sınanmadı.
