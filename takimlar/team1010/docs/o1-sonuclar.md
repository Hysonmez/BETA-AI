# Kayıp Pencere | İlk O1 ölçümü

**En düşük ortalama hata, son değeri koruyan yöntemdeydi.** Model 10
pencerenin tamamında 30 saniye sonraki nemi yüksek tahmin etti. Bu sonuç tek
rezervasyona ve kartın yakın çevresine aittir. Sera koşulları sınanmadı.

## Kontrollü maskeleme

19 Aralık 2026'da T3 Gemstone O1 Obsidian üzerindeki HDC2010, Linux IIO
üzerinden okundu. Ön kontrol 10/10 geçti. Ardından tek kesintisiz turda
**900/900 okuma, 10 geçerli ve 0 geçersiz pencere** kaydedildi. Sensörün
bağlantısı kesilmedi. Gerçek okuma kaybı için ayrı `kart.py --izle` modu
bu deneyde kullanılmadı.

Her 90 saniyelik blokta ilk 60 okuma geçmişi oluşturdu. Modelin tahmini,
son nem ve son 30 okumaya en küçük karelerle uydurulan doğrunun +30 s
değeri gelecek ölçümler alınmadan sabitlendi. Karşılaştırma hedefi son
girdiden 30 saniye sonraki sensör okumasıdır. Pencereler örtüşmez;
uyarılı olanlar da hesaba dahildir.

**İmzalı hata = tahmin − ölçüm.** Ölçüm ve model tahmini %RH, üç hata
bağıl nem yüzde puanıdır. Artı değer yüksek tahmini gösterir. En yakın
yöntem, mutlak hatası en küçük olandır. Yalnız gösterimde yuvarlama yapıldı.

| Pencere | Ölçüm | Model tahmini | Model hatası | Son değer hatası | Trend hatası | En yakın |
|---:|---:|---:|---:|---:|---:|:---|
| 1 | 17,9672 | 18,3906 | +0,4234 | +0,4547 | +0,3320 | Trend |
| 2 | 16,6306 | 17,0817 | +0,4511 | +0,5005 | +0,4416 | Trend |
| 3 | 17,0975 | 17,2938 | +0,1964 | -0,2563 | -0,0090 | Trend |
| 4 | 17,5552 | 17,7749 | +0,2197 | -0,0610 | -0,0512 | Trend |
| 5 | 17,8665 | 18,2298 | +0,3633 | -0,0031 | +0,4815 | Son değer |
| 6 | 16,6367 | 18,5399 | +1,9032 | +1,4465 | +1,5001 | Son değer |
| 7 | 18,6417 | 18,9684 | +0,3268 | -0,1373 | +0,0794 | Trend |
| 8 | 19,0384 | 19,1036 | +0,0652 | +0,0458 | -0,1705 | Son değer |
| 9 | 18,7088 | 18,9106 | +0,2018 | +0,2167 | +0,2112 | Model |
| 10 | 18,5471 | 18,6716 | +0,1245 | +0,0610 | -0,0331 | Trend |

**MAE / P95** (mutlak hata ortalaması / 95. yüzdelik, yüzde puanı):

- Son değer: **0,3183 / 1,0208** · 3 kez en yakın.
- Trend: **0,3310 / 1,0418** · 6 kez en yakın.
- Model: **0,4275 / 1,2498** · 1 kez en yakın. Eşitlik yok.

**Trend daha sık kazandı, son değerin toplam hatası daha küçüktü.**
Örneğin 5. pencerede trendin mutlak hatası 0,4815, son değerin 0,0031
puandı. On mutlak hatanın toplamı trendde 3,3097, son değerde 3,1830
puandır. MAE bu toplamı 10'a böler. P95 için küçükten büyüğe sıralanan
mutlak hataların 9. ve 10. değerleri sırasıyla %45 ve %55 ağırlıkla alındı.

## Ölçüm sınırları

- Sıcaklık **35,44–36,39 °C**, nem **%16,46–19,25 RH**. Eğitimde son
  ölçümler 10,23–23,76 °C ve %48,22–84,53 RH aralığındaydı. **10/10**
  pencerede hem eğitim aralığı hem HDC2010 tipik doğruluk bölgesi uyarısı
  çıktı. Bu koşullarda modelin üstünlüğü gösterilemedi.
- 900,06 saniyelik turda okuma aralığı 0,9988–1,0012 s, en büyük hedef
  sapması 5,52 ms. CPU'da 30 tahmini birlikte hesaplama süresi ortalama
  26,734 ms, P95 27,890 ms. Bunlar sensörün mutlak doğruluğunu ölçmez.
- Deneysel aralık kapsaması: +30 s **9/10**, tek tek noktalar **261/300**,
  eğrinin tamamı **6/10**. Bunlar yalnız bu turun gözlenen oranlarıdır.

## Sürüm ve doğrulama

Ölçülen sürüm: `62b952e74390884b0b095a9994cb81050cb6ea12`.
[Model](../model/nem.json) SHA256:
`e6e486ebb505c964892fec1f125994599f7e7ddf9833b360fa43a7f5d98800c6`.

Yerel kanıt arşivi ve dokuz dosyanın SHA256 değerleri eşleşti.
921 olay denetlendi: başlangıç ve her pencere için 60 okuma,
sabit tahminler, 30 okuma ve sonuç. 900 hedef saniye ardışıktı. Tahminler
ilk gelecek hedefinden en az 966,84 ms önce hazırdı. Kayıtlı geçmişten
300 model tahmini ve üç yöntemin +30 hataları doğrulandı. Ham kayıtlar
paylaşım dışında tutuldu. [Prova adımları](../src/README.md) aynı yöntemi
yeni ölçümlere uygular.

## Hazır verinin O1'de tekrarı

Aynı sürümde resmî `olcum/calistir.py` betiği çevrimdışı çalıştırıldı.
[SHT35 testinin](test.json) önceden seçilen 480 örneğinde çıkış kodu
0, durum `basarili`, MAE **0,20018708983554218**. Yerel tekrar ile mutlak
MAE farkı 0; 14.400 tahmin bire bir aynı. CPU çıkarımı ortalama 22,497 ms,
P95 26,183 ms. Bu değerler takımın teslim öncesi provasına aittir.

Kartta Ubuntu 22.04.5 LTS, aarch64 ve Python 3.10.12 vardı. Edge AI paketi
ve `/opt/t3-edgeai-env` bulunamadı. Referans imajla tam eşdeğerlik
doğrulanmadı. TIDL kullanılmadı. [Üç sonuç grubunun özeti](../README.md#sonuçlar).
