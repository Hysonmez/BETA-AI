# Fiziksel sensörün kararlılığı

Sabit ICM-20948 üzerindeki [uzun koşu](../../../training/live16.py) ve [süre korumalı uygulama](../../../training/guarded_live16.py) farklı testlerdir. Kayıtlı tekne akışlarıyla karıştırılmaz. Canlı sensörün sabit olması, denizdeki hata oranının ölçülmesine yetmez. Kaynak ve süre istatistiklerinin üretimi [health16](../../../training/health16.py) içindedir.

## O1-14 · 90 dakika

20 Aralık 2026, 04.44.59–06.14.59 TSİ. Kart sabitti. Her iki model aynı ICM-20948 akışını gördü. İki saniye başlangıç kalibrasyonundan sonra 10 okumalık bloklar oluşturuldu. Her 5 saniyede bir istek üretildi. Motor sırası her istekte değişti. Her model 540 kez birinci, 540 kez ikinci sırada çalıştı.

| Gösterge | Sonuç |
|---|---:|
| Süre | 5.399,991 s |
| Fiziksel örnek | 539.994 / 540.000 |
| Kalibrasyon sonrası tamamlanan blok | 53.979 |
| Kaçırılan 10 ms örnekleme aralığı | 6 |
| Yeniden başlatma | 0 |
| İşlemci kullanımı, uygulama / bir çekirdek | %11,97 |
| Sistemin tüm çekirdeklerinde ortalama meşguliyet | %13,87 |
| Ölçülen en yüksek sıcaklık | 40,613 °C |
| Başlangıç ve bitişte en yüksek yerleşik bellek | 51,25 → 58,37 MiB |

Sıcaklık sistemin termal bölgelerinin yaklaşık 10 saniyede bir alınan örneklerindeki en yüksek değerdir. İlk okumada en sıcak bölge 38,515 °C, sonda 36,633 °C. Bellek sütunu süreç için o zamana kadarki en yüksek RSS değeridir. Özet için saklanan olaylar da buna dahildir. Bu kayıt tek başına bellek sızıntısı olmadığını kanıtlamaz.

| Zaman / sonuç | V1.4 GRU | V1.6 |
|---|---:|---:|
| Tamamlanmış istek | 1.080 | 1.080 |
| Olumlu öneri | 1.080 | 1.080 |
| Hedefte 1,50 °/s üstü | 0 | 0 |
| Seçim adımındaki işlem, p95 | 4,47 ms | 5,52 ms |
| Son SPI örneğini okumaya başlamadan karara, p95 | 11,47 ms | 7,65 ms |
| Aynı süre, en yüksek | 17,54 ms | 11,91 ms |
| Blok başından itibaren 100 ms’yi geçen karar | 150 | 9 |

Son okuma süresi, modelin sırasından ve diğer modelin o blokta iş yapıp yapmadığından etkilenir. İki model yalnız 30 istekte aynı anda seçim yaptı. Doğrudan model hızı karşılaştırması için bu satırlar kullanılmamalı. Yaklaşık 90 ms süren 10 örneklik veri toplama da ölçüme dahil edildiğinde bazı ilk örnek süreleri 100 ms’yi geçti. Son okumadan kararın sonuna hiçbirinde 100 ms aşılmadı.

Altı örnekleme aralığı koşunun 16, 18, 31, 32 ve 36. dakikalarında kaçtı. 32. dakikada iki aralık kaçtı. Bir olay V1.4’ün seçimine, ikisi V1.4 hedefinin doğrulama bloğuna rastladı. Kaybedilen okumaları eksiksizmiş gibi doldurmadık. Uzun denemede on gerçek okuma kullanıldığı için o bloklar yaklaşık 110 ms sürdü. Ayrı uygulama denemesinde kaçan aralık birikmiş bloğu düşürür ve yeniden kalibrasyon başlatır.

Koşunun bazı bölümlerinde aynı kartta TIDL denetimi, dört seyirli kayıt oynatma, yerel demo akışı ve yarışma ölçümü de vardı. Sistem yüzdesi yalnız STABIL’in tüketimini temsil etmez. İki demo kaydının 750’şer telemetri bloğu ve seçilen hedefleri bu günlük ile karşılaştırıldı. Demo aralıklarında kaçan örnek yok.

[Orijinal özet](long16/summary.json) · [Dakika dökümü](minutes.csv) · [Olay denetimi](audit.json) · [Sıkıştırılmış olay günlüğü](long16/events.jsonl.gz) · [Kaynak kullanımı](long16/load.json) · [V1.4 demo denetimi](../demo/release14.json) · [V1.6 demo denetimi](../demo/pair16.json)

## O1-14 · 120 saniyelik süre denetimi

90 dakikalık deneyden sonra yalnız V1.6'yı aynı sabit kartta çalıştırdık. İki saniyelik kalibrasyon dahil 12.000 fiziksel örnek alındı. Tek bir örnekleme aralığı bile kaçmadı. Kalibrasyon sonrasında 1.180 blok oluştu.

24 istek kabul edildi. Model 24 kez olumlu öneri üretti. Uygulama 24 öneriyi de süresi içinde teslim aldı ve daha sonra 24 hedefin tamamında ölçülen açısal hız sınır içindeydi. İstekten yazılımın teslim kontrolüne kadar geçen süre ortancada 805,59 ms, p95'te 806,09 ms, en yüksek 806,35 ms idi. Son SPI okumasının başlangıcından bu kontrole kadar süre p95'te 6,90 ms ve en yüksek 8,22 ms idi. İlk süre, modelin yeni veri beklediği zamanı da içerir.

Teslim, yazılımın öneriyi bir defa kabul etmesi anlamına gelir. Harici bir cihaz tetiklenmedi. Bu kısa ve sabit deneyde süresi dolan öneri olmadı. İptal davranışı için [dört kayıtlı seyirle yürütülen deneye](../pace/README.md) bakın.

[Özet](liveguard/summary.json) · [Olay günlüğü](liveguard/events.jsonl.gz) · [Kaynak doğrulaması](liveguard/source.json) · [Teslim kontrolü](../../../src/guard16.py)
