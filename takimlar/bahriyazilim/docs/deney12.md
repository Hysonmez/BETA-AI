# V1.2 · Tekneye özgü çevrimiçi kalibrasyon

[Karar ekranı](../STABIL-V12.html) · [Deney planı](plan12.md) · [Tüm sayımlar](results12.json) · [Diğer IMU’lar](cross12.json) · [Uygulama](../src/adapt12.py)

**Amaç.** Hareketli H2OmniX üzerinde GRU'nun öneri vermediği bir istekte, kalan sürede ölçüme hazırlanmak için bir fırsat bulunabilir mi? İzin verilen bileşke açısal hız RMS değeri her teknede 1,50 °/s. Bu profilin bir çıktısı önce hazırlık, ardından son kontrol gerektiren ek bir operatör önerisidir. Ana GRU'nun zaman seçimi, kalibrasyonu ve yarışma metriği aynen korunur.

## Nasıl çalışır?

1. Her 100 ms için 10 jiroskop örneğinden beş tane 20 ms vektör ortalaması, iki 50 ms ortalama vektörü ve iki yarının RMS değerleri çıkarılır. Girdi birimi °/s. Konum ve tekne kimliği yoktur.
2. Her yeni seyirde durum sıfırlanır. En az 100 blok ısınmadan ek öneri verilmez. Son 200 tamamlanmış eğitim çifti ile düzenlenmiş en küçük kareler hesabı yapılır. On adet 20 ms vektöründen arada bir tam blok bırakarak sonraki beş vektör tahmin edilir. Üç eksen aynı katsayı matrisini kullanır. X ve Y yalnız sonuç bloğu tamamlanmış çiftlerden kurulur. Katsayı matrisi (XᵀX + 10 I) W = XᵀY çözümüdür. Etkin hesaplama 10 × 10 doğrusal sistemdir. Yeni modele sinir ağı ya da TIDL hızlandırma iddiası atfedilmez.
3. Her beş saniyede bir ana GRU çağrılır. Ana öneri varsa ek yol kapalıdır. Temkinli yanıt gelirse aynı isteğin kalan bekleme süresinde ilk uygun ek aday aranır. Son 10 saniye ortanca hareketi sınırı aşmış olmalı. Son blok ve yarıları yavaşlamalı. İki yarının vektörleri arasındaki açı en fazla 45° olmalı. Kısa doğrusal uzatma da sınır içinde kalmalı. Dalgalanma payı, son yarının vektör saçılımı ile son 20 saniyede görülen saçılımın alt çeyreğinden büyük olanıdır. Kestirim ve son yarı RMS değerinden büyük olanına pay eklenir. Toplam 1,50 °/s altında veya eşitse koşullu hazırlık önerilir. Bu sayı istatistiksel bir güven sınırı değildir.
4. **Zaman sırası önemli.** Aday t bloğu tamamlanınca çıkar. Hazırlık için t+1 ayrılır. Bu bloktaki RMS 0,75 °/s, son yarısı 1,00 °/s ve iki yarıdan ileri yansıtılan hızın RMS değeri 1,50 °/s sınırını geçmiyorsa öneri korunur. Aksi halde iptal edilir. Ölçülen hedef t+2 bloğudur, puanlama bundan sonra yapılır. Son kontrol ile ölçüm başlangıcı arasında tam 100 ms bulunmaz. Cihazın önceden hazır olması, iptal edilebilir hazırlık desteklemesi veya sürekli ölçmesi gerekir. Tek komutla önceden tetikleme gereken görevlerde mevcut GRU kullanılmalıdır. Fiziksel bir cihaz tetiklenmez.
5. Eksik blok veya model hatası ek yolu kapatır ve yeniden ısınma gerektirir. Farklı tekneye geçişte yeni oturum başlatılır. Bir cihazın kalibrasyonunu diğerine taşımayın.

## Sonuçlar

Yerel CPU'da gerçek seyirlerin yeniden oynatılması. Sonuçların hiçbiri yeni O1 donanım ölçümü değildir.

| Seyirler | Görev | Uygun an var | Ana öneri / hatalı | İlk aday / hatalı | İptal | Ek öneri / hatalı | Toplam öneri / hatalı |
|---|---:|---:|---:|---:|---:|---:|---:|
| 01–05 geliştirme | 173 | 21 | 0 / 0 | 4 / 1 | 1 | 3 / 0 | 3 / 0 |
| 06–11 geliştirme | 459 | 143 | 64 / 2 | 17 / 4 | 10 | 7 / 0 | 71 / 2 |
| 12–13 ayar dışı | 182 | 147 | 76 / 3 | 17 / 1 | 11 | 6 / 0 | 82 / 3 |

İlk 173 isteğin 152'sinde hiçbir uygun an yoktu. 21 olası isteğin 3’ü yakalandı (%14,29), 18’i kaçtı. İlk aday ölçüm günlüğünde gerçekten 8,279 °/s olacaktı. Son kontrol bu adayı iptal etti. Korunan üç öneride aynı ana yakın diğer IMU’ların değerleri de sınırın altındaydı. Tüm 16 ek önerinin 13’ünde her iki doğrulama IMU’su sınır içinde kaldı. Diğer sensörler seçimde kullanılmadı. Referans, IMU 1 üzerindeki hareket sınırıdır. Bu değer bir Doppler doğruluk testi veya tam tekne güvenliği ölçümü değildir.

| Seyir ve görev | Ek bekleme adımı | IMU 1 | IMU 2 | IMU 3 |
|---|---:|---:|---:|---:|
| 02 · 9 | 7 | 0,886 | 0,935 | 0,956 |
| 03 · 12 | 8 | 1,317 | 1,468 | 1,272 |
| 04 · 24 | 6 | 1,429 | 1,257 | 1,345 |

### Basit alternatifler

Aynı GRU, başlangıç, hedef ve son kontrol ile karşılaştırıldı. Sabit sürümde tekneye özel doğrusal kestirim yerine mevcut RMS, yerel taban yerine 0,30 kullanılır. Eşik sürümü ısınma sonrasında ilk 1,50 °/s altı veya eşit bloğu aday gösterir. Her sürüm bir kez hazırlanabilir. Hücreler ilk aday → son öneri sayılarıdır.

| İlk aşama | 01–05 | 06–11 | 12–13 |
|---|---:|---:|---:|
| Uyarlamalı | 4 → 3 | 17 → 7 | 17 → 6 |
| Sabit | 4 → 3 | 16 → 4 | 14 → 6 |
| Basit eşik | 19 → 3 | 73 → 16 | 63 → 9 |

İlk 173 istekte sıfırdan üçe çıkışın tamamını kalibrasyona bağlayamayız. Aynı son kontrolle basit eşik de üç doğru ek öneri çıkarır. Üç grupta toplam 155 yerine 38 hazırlık gerekir, ancak eşik yöntemi 28 ek öneriye, uyarlamalı yol 16'ya ulaşır. Normal başlangıçlarda her üç yol da son kontrolden sonra ek hataya yol açmadı. Hazırlık maliyeti düşükse basit yöntem daha fazla fırsat sunabilir. Gerçek enerji maliyeti ölçülmedi.

**Zaman kaydırma kontrolü.** İstekleri aynı 13 seyirde 1, 2, 3 ve 4 saniye kaydırdık. 3.227 tekrar isteğinde 46 ek öneriden biri 1,618 °/s oldu. Ek aday zamanı için 900 ms sınırı korundu. Örnekleme aralıklarındaki değişkenlik nedeniyle üç hedefin tamamlanma zamanı ilk hedefe kıyasla 911–929 ms sonraya denk geldi. Tam 900 ms teslim güvencesi verilmez. Bunlar ayrı tekne veya bağımsız örnekler değildir.

## Yeniden üretme

Takım klasöründe NumPy ve ONNX Runtime kurulu ortamla çalıştırın. Ek testler mevcut O1 paketinde CPU kullanır. Tam deneme tüm zaman kaydırmalarını ve karşılaştırma yöntemlerini çalıştırır. Komutların kartta internet gereksinimi yoktur.

```bash
python3 -B -m unittest discover -s tests
python3 -B -m training.check12 --full
```

Her grubun kararları dosyadaki V1.0 girdileriyle eşleştirilir. Beklenen karar sayıları ve H2OmniX görev kimlikleri karşılaştırılır. Yeni sonuçlar run/uyum12 altına yazılır. 12–13 seyirleri bu ayar seçiminde kullanılmadı ancak önceki V1.1 testlerinden biliniyor. Deney kayıtları ve karşılaştırmalar tekrar kullanılmıştır. Yeni bir platformda doğrulama gerekir.

**Kaynak.** DMIAN veri lisansı ve kaynak sürümü [NOTICE.md](../NOTICE.md) içinde yer alır. Ham dosyaları önceden edinilmiş bir geliştirme kopyasında `python3 -B -m training.prepare12 run/dmian` ile özetleri yeniden üretmek mümkündür. Dağıtımdaki testler için tüm gerekli özetler data/cal12-*.npz içinde yer alır. Kullanıcı, GPS veya mutlak zaman bilgisi içermez. Panel, docs/results12.json ve motion11 kesitlerinden `python3 -B -m training.panel12` ile tekrar oluşturulabilir. Yeniden paketleme sırasında dosya özetlerini yenileyin.
