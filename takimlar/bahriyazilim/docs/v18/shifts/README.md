# Ani hareket değişimlerinde model seçimi

**Bu bir yapay geçiş deneyidir.** Yedi ayrı kaynaktan 960 gerçek jiroskop penceresi kullandık. Hiçbir pencereyi tekrar etmedik. Farklı kayıtları arka arkaya dizerek 28 ani geçiş kurduk. Geçişlerin kendisi denizde kaydedilmiş olaylar değildir. Bu gruplar geliştirme sürecinde daha önce görüldü. Sonuçlar bağımsız tekne doğrulaması veya yeni bir fiziksel deney sayılmaz.

[Geçiş sonuçları ve hata dökümü](results.md) · [Ön plan](plan.md) · [İstek bazında iz](trace.csv) · [Bölüm ve geçiş özetleri](summary.csv) · [Deney betiği](../../../training/shifts18.py)

## Ne karşılaştırıldı?

- **V1.7** her istekte aynı GRU topluluğunu kullanır.
- **V1.8, sıfırlı** her bölümün başlangıcını bilir ve yönlendiricinin belleğini temizler. Bu bilgi uygulamada kendiliğinden mevcut olmayabilir.
- **V1.8, sürekli** yeni bölümü bildiren bir işaret almaz. Sadece her isteğin son iki saniyesindeki üç eksenli jiroskop geçmişi ile tamamlanmış eski isteklerin sonuçlarını görür.

İki V1.8 yolu da aynı üç modelin aynı karar izlerine erişir. Model seçildikten sonra o isteğin üç hedefi değerlendirilir, bu sonuçlar yalnız sonraki seçimleri etkiler. V1.7 ve V1.6'nın önceki O1 işlemci kayıtlarını ve V1.4'ün sekiz adım sınırıyla yerel tekrarını kullandık. Alt modeller kendi özgün seyirlerindeki kalibrasyonlarını korur. Değişen tek bellek yönlendiricininki olduğundan deney tüm modellerin yeniden başlatılmasının etkisini ölçmez. Sadece sabit kalibrasyon geçmişleri üzerinde model seçimini karşılaştırır.

A sırası nispeten sakin CANOE ile başlar ve 40'ar istekte bir 85 km'lik yüzey teknesi kaydıyla dönüşümlü ilerler. B sırası H2OmniX ile başlar ve 20'şer istekte bir başka bir CANOE seyrine geçer. Koşul adları tek tek görevler yerine kaynaklara göre verilmiştir.

| Sıra | Geçiş | Her koşuldaki görev | Daha sakin geçmiş | Daha hareketli geçmiş |
|---|---:|---:|---:|---:|
| A | 17 | 360 | 1,026 °/s | 4,514 °/s |
| B | 11 | 120 | 1,061 °/s | 13,597 °/s |

Geçmiş hareketi her istek öncesindeki 20 tamamlanmış bloğun üç eksenli ortalama hız vektörlerinden hesaplanan RMS değerinin grup ortancasıdır. Ölçüm hedefi için kullanılan gerçek RMS ayrı tutulur.


## İlk ölçüm ve sonradan eklenen kontrol

İlk 960 görevlik koşuda, 85 km kaydındaki 1369 numaralı istekte iki V1.8 seçeneği de aynı hatayı yaptı. V1.7 ve sekiz adımla sınırlandırılmış V1.4 aynı hedefi seçti. V1.4 ölçüm önerdi, V1.7 çekimser kaldı. Hedefte 1,739 °/s gözlendi.

**Bu sonucu gördükten sonra** aynı hedefte görüş ayrılığı kontrolü ekledik. Seçilen alternatif olumlu öneri verdiğinde V1.7 de tam o adımda aynı hedefi seçip çekimser kaldıysa öneri durdurulur. V1.7 ileride karar verecekse bu bilgiye başvurulmaz. V1.7'nin daha erken seçtiği farklı hedef de kararı engellemez. Yönlendirici sonraki adımı güncellerken her modelin özgün önerisini kullanır. Böylece engellenmiş bir hatanın, o modelin geçmişinden silinmesi önlenir.

| Kapsam | Sürüm | İlk doğru / hatalı | Son doğru / hatalı | Geç |
|---|---|---:|---:|---:|
| 900 geçiş isteği | V1.7 | 437 / 0 | 437 / 0 | 0 |
| 900 geçiş isteği | V1.8 sıfırlı | 439 / 1 | 437 / 0 | 0 |
| 900 geçiş isteği | V1.8 sürekli | 438 / 1 | 438 / 0 | 0 |
| 960 istek, başlangıç dahil | V1.7 | 477 / 0 | 477 / 0 | 0 |
| 960 istek, başlangıç dahil | V1.8 sıfırlı | 479 / 1 | 477 / 0 | 0 |
| 960 istek, başlangıç dahil | V1.8 sürekli | 478 / 1 | 478 / 0 | 0 |

Bu değişikliğin bedeli sıfırlı yöntemde 769 ve 869 numaralı iki doğru önerinin de durdurulması oldu. Hedef ve bekleme süresi hiçbir istekte değişmedi. Önceden gözlenen bir hatadan türetilen bu kuralın aynı kayıttaki sonucu başka bir teknede sıfır hata vaat etmez.

[İlk ölçüm](pre_veto.csv) ve [son ölçüm](summary.csv) aynı sıradadır. Her çalıştırmada tüm ilk satırlar ham önerilerden yeniden hesaplanıp ilk dosyayla doğrulanır. İz dosyasındaki `raw_yes` ham öneriyi, `veto` durdurma kararını ve `yes` son öneriyi gösterir.

## Yeniden üretim

Takım klasöründe `python -B -m training.shifts18` komutu paketlenmiş tabloları ve raporu doğrular. `python -B -m training.shifts18 --out docs/v18/shifts` bu üç dosyayı baştan üretir. Hesaplama çevrimdışı yapılır. `trace.csv` dosyasındaki `leg` alanı sıfırdan, bölüm içi `position` birden başlar. `sequence` A ve B sıralarını ayırır. Özetlerde `whole` başlangıç dahil tüm sırayı, `changes` ise ilk bölüm dışındaki istekleri kapsar. Sıfırlama işlemi model değişimi sayılmaz.
