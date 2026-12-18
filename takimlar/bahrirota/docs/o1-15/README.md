# Bahrirota AQUA V3 · O1-15 ölçümleri

Bu sayfadaki tüm kayıtlar V3 arşividir. V4 sonuçları ayrı tutulur.

18 Aralık 2026 · T3 Gemstone O1-15 · Ubuntu 22.04.5 · Python 3.10.12 · ONNX Runtime 1.15.0 · NumPy 1.26.4

**AQUA, kartta TIDL8 ile çevrimdışı çalıştı.** Üç tekrarda kare işleme hızı CPU'ya göre 2,01 katına çıktı. Tüm görüntüler yapaydır. En önemli açık, boş kaptaki koyu yatay çizginin su seviyesi gibi okunmasıdır.

## Yarışma betiği

[Ölçüm çıktısı](juri.json) · [Motor ve veri kaydı](juri-ortam.json) · [Şablon denetimi](sablon.txt) · [Donanım günlüğü](tidl.txt)

Referans depodaki `olcum/calistir.py` internet erişimi kapalıyken başarıyla tamamlandı. Otomatik seçim TIDL8 kullandı. Modelin 9 düğümü tek alt grafa aktarıldı. 320 çağrıda donanım doğrulandı, CPU'ya geri dönüş olmadı. Çalıştırma 6,8 sn sürdü. Kare işlemede ortalama 11,48 ms, 95. yüzdelik 12,00 ms ve hesaplanan hız 87,09 kare/sn oldu. Bu hız kamera kare hızını veya kurulum süresini içermez. Projenin kendi verisiyle yapılan prova jüri puanı vermez.

## Aynı kartta iki motor

| Ölçüm | CPU | TIDL INT8 |
|---|---:|---:|
| Tek tur ortalama süre | 23,56 ms | 11,55 ms |
| Isınma sonrası üç turun ortalaması | 23,12 ms | 11,49 ms |
| Yalnız CNN, üç turun ortalaması | 13,34 ms | 1,50 ms |
| Ortalama mutlak hata | 0,1348 cm | 0,1339 cm |
| Görünür çizgide ±0,5 cm içinde | 310/310 | 310/310 |
| Görüş kapalıyken hatalı ölçüm | 0/10 | 0/10 |

Her motor önce 25 kare işledi. Ardından aynı dört klip üç kez oynatıldı. Her turda 320 kare vardı. Girdi bellekte hazırken görüntü işleme ve takip birlikte ölçüldü. Yalnız CNN için hız oranı 8,91 kat. Tekrarlar zamanlama kararlılığını gösterir. Aynı görüntüleri tekrar kullanmak bağımsız örnek sayısını artırmaz.

[Tek tur CPU](cpu-sonuc.json) · [Tek tur TIDL8](tidl8-sonuc.json) · [Tekrarlar CPU](cpu-tekrar.json) · [Tekrarlar TIDL8](tidl8-tekrar.json) · [Motor uyumu](esdeger.json)

İki motor standart sette 320/320, zorlayıcı sette 491/500 karede seviye verip vermeme konusunda aynı kararı verdi. Birlikte ölçüm yaptıkları tüm karelerde fark en çok bir görüntü satırıydı. Motorlar aynı hatayı da yapabilir.

## Zorlayıcı tek kareler

[Bağımsız üreteç](../../training/holdout.py) her koşul için 50 görüntü oluşturdu. Takipçi devre dışıydı. Su olan karelerde ±0,3 cm içindeki ölçümler isabet sayıldı. Su olmayan karelerde sayısal seviye üretilmesi hata sayıldı. Bir karedeki yanlış ölçüm tek başına alarm anlamına gelmez.

| Koşul | Sayılan sonuç | CPU | TIDL INT8 |
|---|---|---:|---:|
| Yumuşak gölge | Yanlış ölçüm | 0/50 | 0/50 |
| Keskin gölge kenarı | Yanlış ölçüm | 48/50 | 47/50 |
| Koyu çizgi | Yanlış ölçüm | 50/50 | 50/50 |
| Parlama | İsabet | 0/50 | 0/50 |
| Loş ışık | İsabet | 50/50 | 49/50 |
| Kırılma | İsabet | 7/50 | 1/50 |
| Eski seviye izi | İsabet | 4/50 | 3/50 |
| Etiket | Yanlış ölçüm | 0/50 | 0/50 |
| Köpük | İsabet | 0/50 | 0/50 |
| İnce çizgi | İsabet | 31/50 | 31/50 |

300 su görüntüsünde CPU 92, TIDL8 84 isabet sağladı. 200 susuz görüntüde CPU 98, TIDL8 97 hatalı seviye üretti. Tüm yanlış okumalar keskin gölge kenarı ve koyu çizgide toplandı. Parlama ve köpükte iki motor da seviye okuyamadı. 48 yazılım testinde 44 geçiş ve 4 beklenen başarısızlık kaydedildi. [Bilinen sınırlamalar](../v3.md) gölge, koyu çizgi, çalkantı ve aralıklı dolumu kapsar.

## Akış ve uyarı

Kartın kendi HTTP sunucusuna saniyede 5 kare hızla standart dolum klibi verildi. [CPU](cpu-akis.json) ve [TIDL8](tidl8-akis.json) 80/80 karede ±0,5 cm hedefini tuttu. İstek ve yanıt sürelerinin 95. yüzdelikleri sırasıyla 31,78 ve 19,99 ms oldu. İki motor da 9,2 saniye sonra uyardı. Referans seviye 12 cm eşiğini 13. saniyede geçti. **3,8 sn erken uyarı** tek yapay doluma aittir. Fiziksel kamera, Mac ile kart arasındaki ağ ve gerçek su bu deneyde yer almadı.

## Gerçek çekim planı

Önce boş kabı sabit kamerayla kaydedip yatay çizgi ve hareketli gölge ekleyin. Aynı kadrajda berrak su, yavaş dolum, durma, parlama ve dalga çekin. Cetvel değerleri ile eşik geçiş zamanını kaydedin. Ayrı bir çekimi son değerlendirmeye saklayın. Hatalı ölçüm, ölçüm kaybı ve yanlış alarmı ayrı sayın.

Kartta çalıştırılan özgün ZIP dosyasının SHA-256 değeri `a146bfefe6bb25ad17276fffe6b8ad0bb225dd6f916fb9d3751db67e1cf10619`. V4 bu ölçümlerden sonra geliştirildi.
