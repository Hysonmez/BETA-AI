# Bloklardan karar verirken belirsizlik payı

**85 km seyirde aynı ölçüm anları için doğru öneriler 8’den 20’ye çıktı.** Her iki yöntemde de hatalı veya geç öneri yoktu. 1.910 isteğin 143’ünde en az bir uygun hedef vardı. Zamanlayıcı bunların 90’ında uygun bir an seçti. Yeni kural bu 90 anın 20’sini önceden onayladı. Sistem kalan 70 uygun anda çekimserdi.

## Karar neden değişti?

Yalnız blok ortalamalarının kullanıldığı dört grupta aynı kuralı sınadık. V1.9’un `no_risk` seçeneği ayrı aşım skorunu karar dışında bırakır. Karışımın nokta tahmini korunur. Öğrenilen hata payı yerine Wave modelinin aynı hedefe ait üst tahminiyle nokta tahmini arasındaki fark kullanılır. En az pay 0,025 + 0,05 × Wave tahminidir. Bu pay, yalnız sonuçlanmış önceki 48 isteğe kadar uzanan geçmişle güncellenir. Geçmiş sekiz isteğe ulaşana kadar çarpan 1,0’dır. Aynı anda verilen çelişkili önerilerin engellenmesi, 1,50 °/s sınırı ve en çok sekiz ek bekleme adımı aynıdır.

| Kayıt | İstek | V1.9 doğru / hata | Yalnız risk engeli kalkınca | Yalnız pay değişince | İkisi birlikte |
|---|---:|---:|---:|---:|---:|
| 85 km | 1.910 | 8 / 0 | 12 / 0 | 9 / 0 | **20 / 0** |
| MITO 31 | 535 | 1 / 0 | 2 / 0 | 1 / 0 | **7 / 0** |
| Valkyrie VI | 1.106 | 49 / 2 | 50 / 2 | 51 / 2 | **52 / 2** |
| Seafar | 2.852 | 2.849 / 0 | 2.849 / 0 | 2.849 / 0 | **2.849 / 0** |

[Değişen 21 kararın](changes.csv) tümü zamanında doğruydu. 85 km’deki 12 ek önerinin dördünü önceki aşım skoru, birini önceki üst tahmin, yedisini ikisi birlikte engellemişti. Kalibrasyonun etkisini görmek için yeni payın çarpanını ayrıca sabitledik. Sabit çarpan 15 doğru ve bir hatalı öneri verdi. Geçmişe göre ayarlamak beş doğru öneri kazandırdı ve o hatayı önledi. [Eşlenmiş sayımlar](paired.csv) ve [tanı sonuçları](diagnosis.json) tüm denemeleri içerir.

Örneğin ilk değişen istekte başlangıç bloğu 969, karar bloğu 977, hazırlık bloğu 978 ve hedef 979’du. Geçmişte 19 tamamlanmış istek vardı. Eski üst tahmin 1,596 °/s, yenisi 1,481 °/s ve sonradan ölçülen RMS 1,013 °/s oldu. İlk adaydan itibaren ek bekleme 800 ms’ydi.

## 40 Hz akışını 100 Hz modelinde sınama

85 km kaydındaki gerçek jiroskop verisinden her istek için yalnız 47–111. örnekleri sakladık. Her karar adımında son gözlenen örneğe sabitlenmiş doğrusal ara değerlerle 80 giriş üretildi. İlk karar 79. örnekte kapanır. 80–83. örnekler hazırlıktır. Hedef 84. örnekte başlar. Kaynakta saat damgası bulunmadığından 125 ms hazırlık aralığı nominaldir. Ara değerler ek sensör bilgisi sağlamaz. Hedef RMS her zaman özgün dört örnekten ölçülür.

Bu ayrı yöntem **13 doğru ve bir hatalı** öneri verdi. V1.9’a göre yedi doğru öneri ekledi, iki doğru öneriyi kaybetti ve bir hata ekledi. 100 Hz modelinin nokta tahmininde ortalama mutlak hata 1,888 °/s, blok karışımında 1,694 °/s idi. Bu uyarlamayı ana karar yoluna eklemeyi önermiyoruz.

## Sınırlar ve tekrar

Önceden incelenmiş kayıtlarda sabit V1.9 bileşenlerini yerel CPU üzerinde karşılaştırdık. Bu değerlendirme yeni bir tekneye uyum garantisi vermez. Model eğitimi ve eşik araması yapılmadı. Her yöntemde istek dizini, seçilen blok, gerçek hedef ve bekleme süresi birebir denetlendi. [Deney betiği](../../../training/ablate_ext110.py) ve [ham kesitlerin kaynak bilgileri](../../../data/ext110/manifest.json) depodadır.

```sh
python -m unittest tests.test_ext110 -v
python -m training.ablate_ext110 --out run/ext110
```

40 Hz kesitlerinin kaynağı E. Shami ve M. Namvar’ın [85 km yüzey aracı seyri](https://doi.org/10.5281/zenodo.18390431), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Yalnız jiroskop sütunları derece/saniyeye dönüştürüldü ve kırpıldı. Mutlak zaman ve konum dağıtılmıyor. Diğer verilerin kaynakları [bildirimlerde](../../../NOTICE.md) yer alır. Kaynak sahiplerinin onayı ima edilmez.
