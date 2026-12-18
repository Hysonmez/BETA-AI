# O1-03 · Bahrirota AQUA V5.1

Bu belge V5.1 ölçümlerini saklar. [Güncel V5.2 optik sınamaları](../o1-03-v52/README.md).

18 Aralık 2026 · T3 Gemstone O1 Obsidian · TI AM67A · Linux aarch64 · NumPy 1.26.4 · TI ONNX Runtime 1.15.0

## Hangi sayı neyi ölçüyor?

| Sınama | Kaynak | Çıktı |
|---|---|---|
| [Yarışma betiği](resmi-durum.json) | 7 yapay dizi · 500 kare | Standart modda konum isabeti ve süre |
| [Referanslı karşılaştırma](kiyas.json) | 5 dosya · 4 fiziksel deney | İki motorun karar uyumu, alarm zamanı, süre |
| [Kesintisiz çalışma](kararlilik.json) | B1, A1, A2, A3 döngüsü | 30 dakika CPU takibi, sıcaklık ve bellek |

### 1. Çevrimdışı ölçüm

Referans depo [4b76cf7](https://github.com/t3gemstone/challenge-01/tree/4b76cf77bb9aae4140ffec2facc717f4a0ac3b27) üzerinden alındı. Şablon kontrolünün ardından orijinal `olcum/calistir.py` betiği ağ yalıtımı açıkken çalıştı. Ayrı çalışma kopyasındaki ölçümde Git geçmişi bulunmadığı için commit bilgisi boştur. [Adayın dosya listesi](aday.sha256) ve [koşu ortamı](resmi-ortam.json) aynı SHA-256 özetini taşır. Aday sonrası raporlar ve akış çıktısı eklenmiştir. Ölçüm kodu, model, ağırlıklar ve test dizileri aynıdır.

[Sonuç](resmi-sonuc.json) başarılı. Kurulum 0,42 sn, betik 7,81 sn. Girdiler bellekteyken ortalama 7,55 ms, p95 8,58 ms, 132,45 kare/sn. TIDL8 çalışma sayacı 500 kez doğrulandı. CPU’ya dönüş olmadı. Standart modda veri hazırlama, CNN, çizgi seçimi ve takip ölçülür. Dosya açma ve CSV yazma kare süresine girmez.

| Yapay dizi | Görünür | CPU isabet | TIDL8 isabet | Gözlem |
|---|---:|---:|---:|---|
| Durgun, dolum, dalga, kesinti | 310 | 310 | 310 | Ek 10 kapalı karede ölçüm yok |
| Eğimli dolum | 60 | 60 | 60 | Eğim ve parlak bant |
| Yansıma | 60 | 0 | 0 | CPU 40, TIDL8 30 kez okudu. Hiçbiri tolerans içinde değil. |
| Susuz gölge | 0 | — | — | Her iki motor 60 sahte ölçüm ve bir yanlış alarm olayı üretti. |

Toplam 370/430. İki geçiş de önceden işaretlendi. Hata ortalaması yalnız okunan görünür karelere aittir. TIDL8’in yansımada daha fazla kareyi atlaması, mutlak hata ortalamasını düşürüyor. Bu fark tek başına doğruluk artışı anlamına gelmez. [Ayrı CPU denemesi](cpu-yapay.json) · [Ayrı TIDL8 denemesi](tidl8-yapay.json) · [Girdi üretimi](../../test-seti/README.md)

### 2. Gerçek kap kayıtlarında işlem süresi

Her turda A1–A3 için kuru, B1–B2 için kısmi başlangıç seçildi. Aynı RGB alanı, zaman, ölçek ve eşik özetleri kontrol edildi. Model ısınması için kare çıkarılmadı. Dosya okuma, model açma, referans toplama, video çözme, aktarım ve ekran işleme süreye dahil değil. Her iki yolda da referans işleme, ağ, konum ve durum hesabı dahildir. Sıra TIDL8–CPU, CPU–TIDL8, TIDL8–CPU. Arka planda 5 Hz CPU kararlılık testi sürdü. Birinci turda resmî betik CPU koşusuyla kısmen çakıştı. Süreler bu yüke özgüdür.

| Motor | 1. tur | 2. tur | 3. tur | Toplam ortalama | Birleşik p95 | En uzun |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 31,98 | 31,14 | 30,85 | 31,32 | 38,23 | 50,97 |
| TIDL8 | 18,92 | 18,96 | 19,14 | 19,01 | 23,75 | 33,89 |

Birim ms/kare. Her motor 5.085 ölçüm yaptı. TIDL8 için 5.085 donanım sayacı doğrulandı. 200 ms üstünde ölçüm yoktu. Ağ çağrısı 13,99 ms’den 1,60 ms’ye indi. Diğer adımlar CPU’da kaldığından toplam hız oranı 1,65 oldu. Her motorun kendi karar izi üç turda da aynıydı.

| Dosya | Ölçüm üretilen / değerlendirilen | İlk ön uyarı | Cetvel geçişi | İlk eşik CPU / TIDL8 |
|---|---:|---:|---:|---:|
| A1 · Susuz | 0 / 257 | Yok | Yok | Yok |
| A2 · Beyaz fon | 441 / 501 | 62,8 | 77–78 | 78,0 / 78,0 |
| A3 · Benekli fon | 358 / 446 | 53,4 | 62–64 | 63,6 / 63,4 |
| B1 · Aralıklı dolum | 299 / 303 | 50,4 | 57,4–58,4 | 58,8 / 58,8 |
| B2 · B1’in kısa kurgusu | 185 / 188 | 28,6 | 35,2–36,2 | 36,8 / 36,6 |

Zamanlar kaydın başlangıcından itibaren saniyedir. Cetvel geçişi elle okunmuş yaklaşık aralıktır. Perspektif ve köpük belirsizlik yaratır. Ön uyarı geçişe kadar zaman kazandırabilir, ancak geri sayım kesin değildir. A3’te ilk tahmin 3,8 sn iken gerçek aralık yaklaşık 8,6–10,6 sn idi. B1’de ön uyarı yaklaşık 7–8 sn önce, eşik bildirimi ise 0,4–1,4 sn sonra geldi.

1.695 ölçümde iki motorun durumları 1.690 kez aynıydı. A3’te üç yükselme/sabit kararı ile bir eşik kararı, B2’de bir eşik kararı farklıydı. Her ikisinin de seviye verdiği 1.283 karede ortalama mutlak motor farkı 0,0048 cm ve en büyük fark 0,414 cm oldu. Bunlar iki yöntemin farkıdır. Gerçek yüksekliğe göre ölçüm hatası ayrı bir deney gerektirir.

B2, B1 ile aynı su dolumunu içerir. Tüm gerçek kayıtlar geliştirmede görüldü. Fiziksel örnek sayısı üç dolum ve bir susuz kontroldür. B2 ve tekrarları yeni deney saymadık. Kuru başlangıçtaki A1 sonucu ile referanssız yapay gölge sonucu farklı koşullara aittir.

### 3. Kararlılık ve sıcaklık

CPU ile 1800,00 saniyede 9.000 planlı kare işlendi. Referans toplama dışında 8724 ağ çağrısı yapıldı. Planlanan kare zamanından işlem bitimine kadar 200 ms’yi aşan kare sayısı **0**. En uzun süre 130,35 ms. Yalnız referans sonrası ölçüm süresi ortalama 32,15 ms, p95 38,61 ms.

| Kaynak | Başlangıç | En yüksek | Son |
|---|---:|---:|---:|
| main0-thermal · bölge 0 (°C) | 40,84 | 42,69 | 40,15 |
| main1-thermal · bölge 1 (°C) | 41,54 | 43,15 | 40,38 |
| main2-thermal · bölge 2 (°C) | 41,54 | 43,15 | 40,84 |
| Süreç belleği (MiB) | 185,04 | 190,79 | 190,79 |

Ortalama süreç CPU kullanımı %15,78. Tam tekrar sayıları B1 × 6 · A1 × 6 · A2 × 6 · A3 × 5. Tamamlanan döngülerin karar izleri aynı kaldı.

![Sıcaklık ve süreç yükü](sure.svg)


[Zaman serisi](izleme.json) · [Özet](kararlilik.json) · [Test kodu](../../training/kararlilik51.py)

Süreyi monotonik saatle ölçtük. 10 saniyede bir süreç CPU’sunu, RSS belleğini ve Linux termal bölgelerini okuduk. Son iki satır son kare ile 1.800 saniye sınırına aittir. Yüzde değerleri tek mantıksal çekirdek bazında süreç tüketimidir. Sıcaklıklar tüm kartın çalışma koşullarından etkilenir. Yaklaşık ilk sekiz dakikada Edge AI kuruldu. Sonraki bölümde motor karşılaştırması, kayıt tekrarları, referans betiği ve birim testleri aynı kartta çalıştı. TIDL8 için kesintisiz 30 dakika ölçüm yapılmadı. Bu deney daha uzun çalışma garantisi vermez.

### 4. Doğrulanabilirlik

Takım dizininde `python3 -B training/rapor_dogrula.py` çalıştırın. Yalnızca NumPy gerektirir. Dosya özetlerini, gecikme dağılımını, ilk uyarı zamanlarını, motorlar arası durum farklarını ve sıcaklık özetini kontrol eder. [Kare izleri](izler.json) satır sırasıyla zaman, seviye, durum, tahmin ve her tur için işlem ile ağ süresi çiftlerini saklar. Aynı motorun karar izi her turda aynı çıktığı için ilk dört alan yalnız bir kez tutulur. [Toplu ölçüm](toplu.json) her iki motorun p95 değerini tüm karelerden hesaplar.

[Kurulum ve komutlar](../../KART.md) · [Geliştirme deneyleri](../v51.md) · [Eğitim ve derleme](../deney.md) · [Önceki V3 ölçümleri](../o1-15/README.md)

Yerel testlerde 85 senaryodan 81’i geçti. Koyu çizgi, ani gölge, dalgalı dolum ve aralıklı dolumun eski sürümdeki dört bilinen başarısızlığı beklendiği gibi yeniden oluştu. O1-03’te 80 test geçti. Dört beklenen hata görüldü. FFmpeg araçları gerektiren bir test atlandı.
