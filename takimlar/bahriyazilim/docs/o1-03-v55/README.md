# AQUA V5.5 · Gölge geçişinin genişliği

T3 Gemstone O1-03 · 18 Aralık 2026 · [V5.4 arşivi](../o1-03-v54/README.md)

**Hedeflenen 96 gölge karesinde hatalı okuma TIDL8 ile 20 → 0, CPU ile 19 → 0 oldu.** CPU’da bulanık su isabeti 60 → 61 oldu. 22. örnek yeniden ±0,5 cm içinde okundu. TIDL8 aynı kareyi iki sürümde de doğru okudu. TIDL8’de bulanık su isabeti 59 → 59, parlak su isabeti 86 → 86 oldu. Bu sonuç, geliştirmede incelenen yapay gruba ait.

## Çizgi nasıl değerlendiriliyor?

[Geçiş kontrolü](../../src/gecis.py) ağın bulduğu çizginin iki yanında 23’er satır inceler. En az beş şeritte yeterli alan yoksa V5.4 kararını korur. Şeritleri çizginin yerel eğimine göre hizalar. Yavaş değişen arka plan ışığını ve çizginin yakınındaki dar koyu bandı ayrı hesaplar.

Aynı renk ve parlaklık profiline iki eğri uydurur. Birinde değişim kenardan uzaklaştıkça yavaşça söner, diğerinde kısa mesafede sabitlenir. İlk eğri yeterince iyi uyduğunda ölçümden kaçınır. İki tarafı sabit olan keskin sınırlar korunur. Kısa geçiş çok daha iyi açıklanıyorsa, renk sınırı koyu kenardan ayrılıyorsa ve V5.3 adayı kabul etmişse V5.4’te elenen okuma geri gelebilir. Yeni bir seviye üretilmez. Ağ ve iki referanslı mod korunur.

## Aynı görüntüde karar karşılaştırması

[CPU](gecis-cpu.json) · [TIDL8](gecis-tidl8.json) · [Görüntü üretimi ve ölçüm](../../training/gecis_kiyas.py)

Her motor 3.008 kare işledi. Bir kare için tek ağ çıkışı iki farklı karar yöntemine verildi. Sütunlarda solda V5.4, sağda V5.5 var. Kuru karede verilen herhangi bir seviye hata sayılır. Suda ±0,5 cm içindeki ölçümler isabettir. Okunamayan kareler de paydaya dahildir. Bunlar tek kare kararlarıdır. Alarm için zaman takibi gerekir.

### Tüm ek kareler

| Motor | Kuru karede hatalı seviye | Suda isabet | Suda okuma yok | Suda tolerans dışı |
|---|---:|---:|---:|---:|
| CPU | 149 → 55 / 1216 | 1385 → 1387 / 1792 | 406 → 404 / 1792 | 1 → 1 / 1792 |
| TIDL8 | 146 → 53 / 1216 | 1373 → 1374 / 1792 | 417 → 416 / 1792 | 2 → 2 / 1792 |

Bu toplam, farklı zorluktaki yapay grupları kare sayılarıyla ağırlıklandırır. Gerçek kullanımda bu durumların hangi sıklıkla görüleceği bilinmiyor.

### Grup ayrıntıları

| Grup | Kare | Ölçüt | CPU | TIDL8 |
|---|---:|---|---:|---:|
| 1 · İnce iz | 64 | Hata | 2 → 2 | 2 → 2 |
| 1 · Gölge kenarı | 64 | Hata | 0 → 0 | 0 → 0 |
| 1 · Renkli gölge | 64 | Hata | 0 → 0 | 0 → 0 |
| 1 · Parlama | 64 | İsabet | 61 → 61 | 61 → 61 |
| 1 · Parlama ve iz | 64 | İsabet | 58 → 58 | 57 → 57 |
| 1 · Düşük kontrast | 64 | İsabet | 57 → 57 | 57 → 57 |
| 2 · Gölge | 64 | Hata | 3 → 3 | 3 → 3 |
| 2 · Yansıma | 64 | İsabet | 60 → 60 | 60 → 60 |
| 2 · Normal su | 64 | İsabet | 64 → 64 | 64 → 64 |
| 2 · Renkli gölge | 64 | Hata | 0 → 0 | 0 → 0 |
| 3 · Sıcak tonlu gölge | 64 | Hata | 8 → 2 | 8 → 1 |
| 3 · Soğuk tonlu gölge | 64 | Hata | 12 → 1 | 11 → 1 |
| 3 · Bulanık su | 64 | İsabet | 48 → 48 | 47 → 47 |
| 3 · Parlak su | 64 | İsabet | 64 → 64 | 64 → 64 |
| 4 · Eşleştirilmiş gölge | 96 | Hata | 13 → 13 | 12 → 12 |
| 4 · Eşleştirilmiş su | 96 | İsabet | 67 → 67 | 65 → 65 |
| 5 · Gölge | 96 | Hata | 11 → 2 | 10 → 2 |
| 5 · Bulanık su | 96 | İsabet | 62 → 62 | 62 → 62 |
| 5 · Parlak su | 96 | İsabet | 84 → 84 | 81 → 81 |
| 6 · Gölge | 96 | Hata | 19 → 0 | 20 → 0 |
| 6 · Bulanık su | 96 | İsabet | 60 → 61 | 59 → 59 |
| 6 · Parlak su | 96 | İsabet | 86 → 86 | 86 → 86 |
| 7 · Gölge | 96 | Hata | 19 → 7 | 20 → 7 |
| 7 · Bulanık su | 96 | İsabet | 65 → 65 | 65 → 65 |
| 7 · Parlak su | 96 | İsabet | 89 → 89 | 88 → 88 |
| 8 · Gölge | 96 | Hata | 12 → 12 | 12 → 12 |
| 8 · Su | 96 | İsabet | 33 → 33 | 33 → 33 |
| 9 · Gölge | 96 | Hata | 15 → 4 | 14 → 4 |
| 9 · Bulanık su | 96 | İsabet | 63 → 63 | 62 → 62 |
| 9 · Parlak su | 96 | İsabet | 83 → 83 | 83 → 83 |
| 10 · Gölge | 96 | Hata | 19 → 5 | 18 → 5 |
| 10 · Bulanık su | 96 | İsabet | 52 → 52 | 52 → 52 |
| 10 · Parlak su | 96 | İsabet | 86 → 86 | 86 → 86 |
| 11 · Gölge | 96 | Hata | 16 → 4 | 16 → 4 |
| 11 · Bulanık su | 96 | İsabet | 61 → 62 | 59 → 60 |
| 11 · Parlak su | 96 | İsabet | 82 → 82 | 82 → 82 |

Önceki altı grubun görüntü özetleri ve 1.664 karedeki V5.4 kararları arşivle karşılaştırıldı. Altıncı grup bu sürüm için geliştirme verisidir. Yedinci ve sekizinci gruplar ilk denemeden sonra kontrol edildi.

Durgun su korumasını ekledikten sonra dokuzuncu grupta bir bulanık su kaybı gördük. Hızlandırıcı ile CPU bazı çizgilerde bir satır farklı tepe seçiyordu. Yerel parlaklığı 1–2–1 ağırlıklarıyla yumuşatıp yalnız optik kontrolün merkezini yakınındaki en koyu satıra hizaladık. Seviye için ağın koordinatı korunuyor. Bu işlem dokuzuncu gruptaki 77. bulanık kareyi kurtardı ancak altıncı gruptaki 13. gölgeyi su olarak yorumladı. Şeritlerin tamamında koyu bant aynı yöne kayıyorsa artık bu mesafeyi koruyoruz. Yalnızca şeritlerin kayma yönü farklıysa veya bir kısmı sabitse yerel hizalama yapıyoruz. Onuncu grup da geliştirme sırasında incelendi. Son değişiklikten sonra on birinci grubu yeni bir rastgele çekilişle oluşturduk.

Son çekilişte TIDL8 ile 96 gölgede hata 16 → 4, 96 bulanık suda isabet 59 → 60, 96 parlak suda isabet 82 → 82 oldu.

**Önemli sınırlama.** Beşinci, altıncı, yedinci, dokuzuncu, onuncu ve on birinci grupların üreticisinde gölge için arktanjant, sıvı için hiperbolik tanjant kullanılıyor. Filtrenin karşılaştırdığı eğriler bu varsayımla örtüşüyor. Yeni rastgele örnekler de bu ortak varsayımı taşıyor. Sekizinci grupta her iki etiket için aynı bulanıklaştırma yöntemi kullanıldı. TIDL8’de 96 kuru karede 12 → 12 hata, 96 su karesinde 33 → 33 isabet görüldü. Gerçek ortamda renkli gölgeyi güvenilir şekilde ayırt ettiğimizi gösteren bağımsız bir deney yok.

## Değişen kararların izi

Altıncı grupta kareler her sınıf içinde 1’den başlayarak numaralandırıldı. JSON dosyalarındaki her çift V5.4 ve V5.5 kararını içerir. 0 ölçüm yok, 1 isabet, 2 kuru karede hatalı okuma, 3 tolerans dışında seviye anlamına gelir.

- TIDL8 ile elenen gölge okumaları — 2, 3, 4, 11, 12, 13, 23, 25, 29, 41, 43, 47, 50, 51, 55, 66, 78, 86, 91, 95
- CPU ile elenen gölge okumaları — 2, 3, 4, 11, 12, 13, 23, 25, 29, 41, 43, 47, 50, 51, 66, 78, 86, 91, 95
- CPU ile geri alınan bulanık su isabetleri — 22
- Tüm ek gruplarda kaybedilen / kazanılan su isabetleri — TIDL8 0 / 1, CPU 0 / 2

## İşlem süresi

[Resmî betik](durum.json) ile yedi yapay dizide 500 TIDL8 çağrısı doğrulandı. [TIDL8](sonuc.json) ortalaması 28,46 ms, p95 60,53 ms. [CPU](cpu.json) ortalaması 40,06 ms. Görünen 430 karede 430 isabet, 60 kuru ve 10 kapalı karede sıfır hatalı okuma, iki geçişten önce iki uyarı ve sıfır yanlış alarm görüldü. V5.4 TIDL8 ortalaması 15,08 ms idi. Yeni süre aynı 5 Hz örnekleme aralığının (200 ms) altında kaldı. Bu karşılaştırma ortalamalara dayanıyor. Ek eğri hesapları CPU’da çalışır.

Ek 3.008 karede görüntü hazırlama, ağ ve V5.5 çizgi seçimi ölçüldü. Eski karar hesabı, aktarım, kamera ve zamansal takip bu süreye dahil edilmedi.

| Motor | En yüksek grup p95 (ms) | En uzun kare (ms) | 200 ms üzeri |
|---|---:|---:|---:|
| CPU | 164,19 | 183,11 | 0 |
| TIDL8 | 151,37 | 185,53 | 0 |

5 Hz için bir kareye 200 ms ayrılır. Bu süreyi aşan kare sayısı CPU’da 0, TIDL8’de 0. Önceki hizalama denemesinin dördüncü grubunda TIDL8’de 225 ms ve CPU’da 218 ms görüldü. Tek bir çalıştırmadan her kare için 5 Hz garantisi çıkarılamaz.

Kartta [en küçük çalışma paketi](aday.sha256) kullanıldı. [Kart açıklaması](kart-README.txt), [TIDL8 ortamı](ortam.json) ve [CPU ortamı](cpu-ortam.json) arşivdedir. Çalışma kodu, ağ, yapay görüntü üreticileri ve kartta çalıştırılan testler teslimle aynıdır. Teslimde ek belgeler ve diğer birim testleri de vardır.

## Gerçek kayıtlar ve tekrar

Mac’te [standart modun](mac-standart.json) kuru A1 kaydında takip sonrası 273 karenin 5’inde hatalı seviye görüldü. Bu sayı değişmedi. Alarm oluşmadı. Dolumlarda okuma sayıları A2’de 19/511, A3’te 0/456, B1’de 14/313, B2’de 9/198 olarak kaldı. Gerçek düzenekte referanslı başlangıç gerekli. [Kuru](mac-kuru.json) ve [kısmi başlangıç](mac-kismi.json) kararları önceki kart CPU’sundaki 1.695 kararla eşleşti. Beş dosya dört fiziksel çekimden geliyor. Videolar ve gerçek kayıt raporları V5.5 için karta aktarılmadı.

Kartta dört geçiş testi ve bir hizalama testi geçti. Mac’te 111 testin 109’u geçti. [Hizalama testi](../../tests/test_hizalama.py) üç sorunlu örnekte seviye koordinatını sabit tuttu. Her seferinde on şeritten birinin ağ çıktısını bir satır yukarı veya aşağı kaydırdık. Optik karar 60 denemenin tamamında korundu. Bu deney yeni bir sahne veya fiziksel kamera hareketi içermiyor. T1 ve T5 zamanlama testleri beklenen başarısızlık olarak kaldı. Takım klasöründe uygun ortamla tekrar çalıştırmak için aşağıdaki komutlar kullanılabilir.

```bash
python3 -B training/rapor_dogrula.py
python3 -B -m unittest discover -s tests -p 'test_gecis.py'
python3 -B -m unittest discover -s tests -p 'test_hizalama.py'
python3 -B training/gecis_kiyas.py /tmp/gecis-cpu.json
python3 -B training/gecis_kiyas.py /tmp/gecis-ti.json --motor tidl8
```
