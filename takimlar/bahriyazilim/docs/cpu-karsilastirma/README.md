# Bahrirota STABIL · Dört CPU uygulamasının karşılaştırması

Birleşik sürüm O1-11’de önceki hızlı GRU’ya göre istek başına hesap süresini **%15,34** kısalttı. Dört turun tamamında daha hızlıydı. Ana testte seçim anları ve öneriler korundu. Model ağırlıkları ve eşikler sabit kaldı.

**20 Aralık 2026 · Tek model, dört uygulama.** Jiroskop verilerinden her istekte en fazla on aday an değerlendiriliyor. Modelin belirlediği ölçüm anı ile işlemcinin harcadığı süreyi ayrı tuttuk. Bu çalışma kayıtlı veriyi işledi. Yeni bir canlı IMU, TIDL veya resmî jüri ölçümü yapılmadı.

## O1-11 işlemcisi

Linux aarch64, Python 3.10.12, NumPy 1.26.4, ONNX Runtime 1.15.0. Tek işlemci iş parçacığı, tek pencere. Her sürüm aynı turda aynı 3.286 isteği kronolojik sırayla işledi. 32 ısınma çağrısı süreye dahil edilmedi.

| CPU uygulaması | Tek çağrı, µs | İstek ortalaması, ms | İstek p95, ms | Tüm set, s |
|---|---:|---:|---:|---:|
| Özgün GRU | 2396,85 | 11,89 | 31,21 | 43,17 |
| Önceki hızlı GRU | 1325,96 | 8,07 | 21,08 | 30,56 |
| Claude adayı | 901,62 | 7,00 | 18,22 | 27,04 |
| Birleşik GRU | 911,14 | 6,83 | 17,78 | 26,47 |

Her sütunda tur sonuçlarının ortancası var. Tek çağrı sütunu, 8 turda 300 yapay ve 200 kayıtlı pencereyle ölçülen `scores()` ortancasını gösteriyor. İstek zamanı, `src.evaluate10.measure` içinde bekleme kararları dahil `choose()` hesap süresini kapsar. p95, isteklerin %95’inin altında tamamlandığı süreyi gösterir. Son sütun veri okuma, geçmiş hatayla kalibrasyon, özet çıkarma ve dosya yazmayı da içerir. Modeli yüklemeyi ve fiziksel beklemeyi içermez.

### Dört turda istek başına ortalama süre (ms)

| Tur | Özgün | Önceki hızlı | Claude | Birleşik |
|---|---:|---:|---:|---:|
| 1 | 11,806 | 8,048 | 6,901 | 6,900 |
| 2 | 11,989 | 8,086 | 6,971 | 6,795 |
| 3 | 11,840 | 8,067 | 7,055 | 6,842 |
| 4 | 11,950 | 8,065 | 7,023 | 6,815 |

Yüzdeleri her turda aynı turdaki süreleri oranlayıp dört sonucun ortancasını alarak hesapladık. Birleşik sürümün önceki hızlı sürüme göre kazancı turlar arasında %14,27 ile %15,97 arasında değişti. p95 süresi %15,46 kısaldı. Özgün GRU’ya göre ortalama istek süresindeki azalma %42,59. Her yöntem her sırada bir kez yer aldı. Claude adayına göre eşlenmiş kazanç %2,74 oldu. İlk turdaki fark 0,001 ms’den bile küçük. Dört tekrar, farklı kartlara veya farklı yük koşullarına genelleme yapmaya yetmez. Tercihte hatalı model yanıtını yakalamak da belirleyici oldu.

## Ne değişti?

- **Özgün GRU** dört gecikme için özellikleri ayrı ayrı hesaplıyor.
- **Önceki hızlı GRU** dört gecikmeyi birlikte hesaplıyor. Kilit altında ayrılmış ONNX giriş ve çıkış dizilerini tekrar kullanıyor.
- **Claude adayı** yalnızca geçerli 65 satır çiftini işleyip ONNX Runtime’ın standart çağrısını kullanıyor. Başlangıç özdenetiminin açık olduğu doğrulandı.
- **Birleşik sürüm** Claude’un 65 çift hesabını önceki sürümün kilitli giriş ve çıkış tamponlarıyla birleştiriyor. Başlarken beş yapay pencerede özgün yolun sonuçlarını birebir kontrol ediyor. Ayrı istekleri topluca işlemiyor, eski tahminleri saklamıyor.

**Arıza deneyi.** İlk model yanıtını yapay olarak NaN yaptık. Claude’un gönderdiği kod ikinci bir çıkarım çalıştırdı ve sakin örnekte öneri verdi. Birleşik yolda çıktı tamponu önce geçersiz değerle dolduruluyor. Boş veya eksik yazılan yanıt geçersiz sayılıyor. Planlayıcı bu durumda yeniden tahmin yapmadan öneriyi durduruyor. Bu kontrollü deney, gerçek kartın arıza sıklığını ölçmüyor. O1-11’de 30 sınama geçti. Bunlardan biri, gelen kodun ikinci kez çalıştığını özellikle doğrulayan tanı testidir.

## Karar ve ölçüm kalitesi

- Her cihazda ana 3.286, ileriki zaman kesitlerinde 481 ve H2OmniX’te 173 olmak üzere 3.940 isteğin tümünde süre dışındaki kayıtlı alanlar eşleşti. Her ana test geçişinde 12.409 model çağrısı yapıldı.
- Her istek için on olası karar anının tümünü ayrıca taradık. Her cihazın kendi içinde dört sürüm 39.400 pencerede aynı on tahmini ve ölçeği bayt düzeyinde üretti. Aynı isteğin pencereleri örtüşür. Bu sayı yeni bağımsız görev sayısını ifade etmez.
- Ana testte ilk fırsata göre RMS açısal hız **%9,72** azaldı. Ortalama ek bekleme **277,80 ms**. 1.675 olumlu önerinin 1.625’i hareket sınırı içindeydi, 50’si sınırı aştı. Kayıt zamanına göre 900 ms sınırını da uygularsak iki koşulu birden sağlayan 1.550 öneri kalıyor.
- H2OmniX’te ana üç eksenli GRU 173 istekte öneri vermedi. Altı eksenli V2.1 ayrı bir yürütme yolu kullanıyor. Yerel referans testinde o yolun 19 fırsatta 5 doğru ve 1 hatalı önerisi var. Bu optimizasyon tekneye uyumu değiştirmiyor.

**Cihazlar arası karşılaştırma.** O1-11 ve Mac’te 3.286 isteğin tamamında karar anı ve öneri aynı. Tahmin değerlerinin 215’inde küçük kayan nokta farkı var. En büyük mutlak fark 0,00000382 °/s. Üst sınırda en büyük fark 0,00000471 °/s’nin altında kaldı. Bu karşılaştırmada kayıtlı kart satırlarının süre dışındaki içerik özeti yeni O1-11 turunun özetiyle eşleşti. Bayt eşitliği yalnız aynı cihaz içindeki dört uygulama için geçerli.

## Yerel karşı kontrol

Mac arm64, Python 3.12.14, NumPy 1.26.4, ONNX Runtime 1.21.0. İstek ölçümünde sekiz tur kullandık.

| CPU uygulaması | Tek çağrı, µs | İstek ortalaması, ms | İstek p95, ms | Tüm set, s |
|---|---:|---:|---:|---:|
| Özgün GRU | 45,83 | 0,236 | 0,606 | 0,888 |
| Önceki hızlı GRU | 25,83 | 0,154 | 0,394 | 0,615 |
| Claude adayı | 18,98 | 0,127 | 0,325 | 0,527 |
| Birleşik GRU | 18,96 | 0,126 | 0,322 | 0,525 |

Gelen arşivdeki altı turluk x86 kaydında Claude adayı özgün işlevin tek çağrısına göre 2,93 kat hızlandı. Aynı dar kapsamda Mac’te 2,40 kat, O1-11’de 2,66 kat ölçtük. Farklı karşılaştırma tabanları ve işlem süreleri nedeniyle katsayıları üst üste eklemedik. Gelen pakette 72 tur ve 55.910 pencereye ait tüm ham kayıtlar bulunmuyordu. Kendi ölçümlerimizi kullandık.

## Tekrar ve denetim

Takım klasöründen çalıştırın. Son iki komut için daha önce kullanılmamış çıktı yolları seçin. Takım paketinde ölçüm betiği kendi kaynak dosyalarını `hizli/` altında arar. Kart testinde kullanılan düz klasörlü kopyadan tek farkı bu yol düzeltmesidir. Tahmin, karar ve zaman ölçüm kodu aynıdır.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:hizli
python3 -B -m unittest test_hizli test_aday test_birlesik
python3 -B hizli/csv_denetle.py docs/cpu-karsilastirma/mac docs/cpu-karsilastirma/o111
python3 -B hizli/karsilastir.py --out run/dort-yol
python3 -B hizli/pencere.py run/dort-yol/pencere.json
```

[O1-11 ölçüm özeti](o111/summary.json) · [İstek süreleri](o111/requests.csv) · [Tek çağrı süreleri](o111/scores.csv) · [Pencere eşitliği](o111/pencere.json) · [Mac özeti](mac/summary.json)

Kartta kullanılan kopyada yalnız gerekli hareket alanları tutuldu. Konum, ham video ve ses aktarılmadı. Bu nedenle paketlenmiş NPZ dosyalarının özetleri yereldekilerden farklı. Kalan dizilerin türleri ve baytları aktarım öncesi doğrulandı.
