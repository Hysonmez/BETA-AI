> Bu belge bir önceki hızlı sürümün deneylerini açıklar. [Yeni CPU karşılaştırması](../cpu-karsilastirma/README.md) ayrı bir çalışmadır.

# Bahrirota STABIL · O1-11 karşılaştırma raporu

**Hızlı GRU’yu öneriyoruz.** O1-11 üzerinde üç turda aynı 3.286 isteğin tamamında seçimler, güven sınırları ve öneriler korundu. Ortalama hesap süresi %31,62 düştü. Teknenin sakinleşmesi için bekleme süresi ve ölçülen hareket azalması değişmedi. Bu paket ayrı bir çalışma kopyasıdır. Jüri puanını ya da yarışma sıralamasını tahmin etmez.

20 Aralık 2026 · T3 Gemstone O1 Obsidian · Linux aarch64 · Python 3.10.12 · NumPy 1.26.4 · ONNX Runtime 1.15.0 · CPU. Bu oturumda T3 Edge AI 11.0 kuruldu. Tam videolar, konum bilgileri ve kişisel sensör kayıtları kullanılmadı.

## Yarışma betiğiyle ölçüm

| Aynı girdiler | Önceki GRU | Hızlı GRU |
|---|---:|---:|
| İlk fırsata göre RMS açısal hız azalması | %9,72 | %9,72 |
| Ek bekleme | 277,80 ms | 277,80 ms |
| Hareket sınırına uyan / uymayan öneri | 1.625 / 50 | 1.625 / 50 |
| Tek çalıştırmada ortalama işlem | 12,13 ms | 8,06 ms |
| Tek çalıştırmada p95 | 31,22 ms | 20,95 ms |
| Komutun çalışması | 46,01 s | 32,29 s |

Yarışmanın `olcum/calistir.py` betiği önce özgün girişte, sonra ayrı bir kopyadaki hızlı girişte çalıştı. İki durum kaydı da başarılı. Kartta yalnız çalışma dosyaları bulunduğundan commit alanı boş. Bu ölçümler ekip denemesidir. O1-05’teki canlı demo daha önce çekildi. Hızlı yolun gerçek sensörden aldığı süre bu deneyden çıkarılamaz.

**Aynı koşullarda ikinci kontrol.** Betik çalıştırmaları farklı zamanlarda ve farklı arka plan yükleriyle yapıldığı için doğrudan hız oranını onlardan hesaplamadık. Ayrı üç turda sırayı özgün/hızlı, hızlı/özgün ve özgün/hızlı olarak değiştirdik. Bir görev için birden çok aday anın bütün model çağrıları dahil. Altı geçişte 19.716 karar kaydı var. Bunlar 3.286 benzersiz istek.

| Tur istatistiklerinin ortancası | Özgün | Hızlı | Azalma |
|---|---:|---:|---:|
| Ortalama | 11,91 ms | 8,14 ms | %31,62 |
| p95 | 31,15 ms | 21,01 ms | %32,56 |
| p99 | 31,62 ms | 21,60 ms | %31,68 |

Dört geçmiş gecikmesinin özelliklerini birlikte hesapladık. ONNX Runtime giriş ve çıkışları için ayrılan bellek tek akışta tekrar kullanılıyor. Her çağrıda çıktı temizleniyor ve sonuç ayrı bir dizide döndürülüyor. Gelecek örnekler, önceden kaydedilmiş tahminler ve istekler arası toplu işlem yok. 1.387 ilk karar geçmişinde beş seçeneği ayrıca sınadık. İlk adımın p95 süresi tek başına tüm istek süresini temsil etmez.

## Aynı süre beklemek tek başına yeterli mi?

Yerel CPU’da bir önceki tamamlanan isteğin bekleme adımını tekrarladık. Ortalama bekleme 277,52 ms, hareket azalması %2,47 oldu. Güncel hareketten an seçen GRU’nun farkı **+7,25 yüzde puan**. Eşleştirilmiş blok örneklemesinde %95 aralık +5,87 ile +8,71 puan. Ek 481 istekte fark +6,59 puan. Bu kontrol, güncel hareketten yararlanmanın etkisini ölçer. Önceki zaman da GRU’dan geldiği için ayrıca ağ kullanmayan basit kuralları karşılaştırdık.

Anlık eşikle ana sette hareket azalması %7,32, bekleme 460 ms. V0.8 hareketi %10,23 azaltırken yaklaşık 126 ms daha uzun bekliyor. Ek 481 istekte doğrusal kural 299 sakin an, GRU 284 sakin an seçti. Tüm yöntemlerde en iyi model aynı değil. Ek seyir kesitleri bilinen kaynaklardandır.

## Altı eksenli ek yöntem

Bu deneylerin kararları kayıt saatinde hesaplandı. Gerçek zamanında teslim ayrıca aşağıda ölçüldü. Aynı 2.655 istekte şu sonuçlara ulaştık.

| Yöntem | Doğru öneri | Hatalı öneri |
|---|---:|---:|
| V2.0 | 755 | 10 |
| V2.1 normal, öğrenme kapalı | 871 | 19 |
| V2.1 normal | 873 | 17 |
| V2.1 temkinli, öğrenme kapalı | 772 | 10 |
| V2.1 temkinli | 772 | 10 |
| Erken mutabakat deneyi | 779 | 10 |

Temkinli seçime göre yedi doğru ek öneri, normal seçime göre 94 daha az doğru öneri var. İlk H2OmniX grubunda 173 istekte 19 uygun fırsat bulundu. Temkinli, normal ve erken mutabakat aynı 5 doğru, 1 hatalı öneriyi verdi. İlk grup 2.655’e zaten dahildir. 601 istekli Beach Pond kaydında basit eşik 499 doğru ve 30 hata, Kalman 497 ve 32, normal V2.1 418 ve 8, temkinli 384 ve 8. Yeni bağımsız bir tekne eklenmedi.

**Ölçüm kalitesi.** Aynı 87 Doppler isteğinde erken mutabakat, temkinli seçime göre ortalama 13,11 ms erken ölçtü. Yatay hız farkı %2,17 azaldı ama yalnız beş paket farklıydı. En etkili isteği çıkarınca kazanç %0,008’e düştü. Sabit dört adımla karşılaştırıldığında fark %7,33 yükseldi. 293 ortak sonar isteğinde tek paket değişti ve sapma biraz arttı. Varsayılan kuralı koruduk.

**Sinyal bozulması.** Gerçek kayıtlarda yapay donma, gürültü, dönüş ve paket kaybı sınandı. 131 arızalı girişin serpiştirildiği kart deneyinde mevcut kontrol 772 doğru ve 19 hatalı öneri üretti. Tekrarlanan örneklerde yenilik kontrolü 745 doğru ve 12 hata verdi. Yerel ek deneyde donma anında öğrenmeyi geçici durdurma 729 doğru ve 9 hata verdi. Bu seçenekler doğru önerileri de azalttığı için ana yola alınmadı. Bu sayılar fiziksel sensör arıza oranı vermez.

## Zamanında teslim ve kaynak tüketimi

O1-11’de ICM-20948 kimliği beklenen 0xEA değerini vermedi. Üç kontrolde iki SPI modu ve üç hızda toplam 105 okumada 0x00 döndü. Sensörü ve kartı yeniden başlatmadık. Canlı IMU veya fiziksel sensör gecikmesi doğrulanamadı. Kayıtlı H2OmniX kesitlerinin saat aralıklarıyla gerçek kartta temkinli V2.1 çalıştırıldı. Aynı anda başka CPU sınamaları yürüdü. Kayıtlar tekrar oynatıldığı için sayılar yeni bağımsız deniz deneyleri oluşturmaz.

- **1.803,0 saniyede** 18.030 blok, 365 istek. 42 seçim süresinde tamamlandı, 323 iptal ve 0 sıfırlama görüldü. Alıcıya ulaşan olumlu öneri sayısı 1.
- Son bloktan karara p95 70,59 ms. Sıcaklığın en yüksek değeri 47,47 °C, süreç belleğinin en yüksek değeri 70,16 MiB. Sistem CPU ortancası %82,13. Arka plan testleri bu değere dahil. Tek çekirdek cinsinden sürecin CPU ortancası %3,20.
- Farklı bir akış deneyinde tek GRU’ya dokuz aday verildi. 173 isteğin 172 tanesi zamanında tamamlandı. Bu kesitte GRU hiç olumlu öneri çıkarmadı. Bu takvim yarışma betiğindeki on adaydan farklıdır.
- Kayıt saatini hızlandıran ve işlem birikimini koruyan V2.1 deneyi 1441 istekte 2 teslim ve 999 iptal gösterdi. Bu deney duvar saatinde uzun süreli ölçüm yerine geçmez.

**20 ms sınırı.** Uygulama, bir sonraki geçerli bloğun en erken 40 ms sonra gelebileceğini varsayıyor ve 20 ms hazırlık payı bırakıyor. 900 ms toplam sınır ayrıca korunuyor. Seçim tek başına olumlu onay anlamına gelmez. Aşağıdaki iki koşuda kayıt saati hızlandırıldı. Her yöntemin henüz bitmemiş işi bir sonraki bloğa aktarılıyor. Üç yöntem sırayla işlendi. Aynı adımda aynı girdinin tekrar hesaplanmasını önleyen iki uyarlama da asıl seçimleri korudu.

| Yük | Yöntem | Süresinde | İptal | Olumlu teslim | Hatalı teslim | p95 |
|---|---|---:|---:|---:|---:|---:|
| Ek yük | V2.1 | 37 | 136 | 2 | 0 | 35,26 ms |
| Ek yük | Paylaşımlı hesap | 70 | 103 | 2 | 0 | 32,88 ms |
| Ek yük | Üç çalışan | 46 | 127 | 0 | 0 | 33,28 ms |
| Diğer deneyler bittikten sonra | V2.1 | 148 | 25 | 2 | 0 | 27,23 ms |
| Diğer deneyler bittikten sonra | Paylaşımlı hesap | 148 | 25 | 2 | 0 | 25,36 ms |
| Diğer deneyler bittikten sonra | Üç çalışan | 144 | 29 | 2 | 0 | 22,20 ms |

Yarışma betiği bütün adayların hesap süresini toplar. Buradaki sınır son bloğun kapanması ile kararın tüketiciye teslimi arasındadır. Bir ölçümü diğerinin yerine kullanmadık.

**900 ms sınırının ayrı kontrolü.** Çevrimdışı ana testte dokuz geçişe izin verildiğinde 240 seçim kayıttaki 900 ms’yi geçti. Bunların 75’i olumlu öneriydi. Zaman koşulu da arandığında 1.625 yerine 1.550 öneri iki sınırı birlikte karşılıyor. Bir adım daha erken bitiren yerel deneyde aşım görülmedi ve hareket azalması %9,31’e düştü. Özgün metriği yeniden tanımlamadık.

## Hızlandırıcı

TIDL deneyi V2.1 geçiş ağındaki iki çok katmanlı algılayıcıyı kapsar. Ana yarışma GRU’su CPU’da kaldı. CPU önişleme ve son işlemleri dahil tek pencere ortancası 2,46 ms. INT8’in ilk koşusundaki 865 satırda ortanca 3,45 ms. Aynı 173 girdinin 171’inde beş tekrar arasındaki hız farkı 0,00001 °/s’yi aştı. En büyük aralık 22,96 °/s. Bu nedenle güvenilir bir hız karşılaştırması olarak kabul etmedik.

Ayrı işlemlerde iki hassasiyette de beşer TIDL çekirdek çağrısı profille doğrulandı. INT16’nın ilk 150 ham değeri emülasyonla birebir aynıydı. Uzun kart koşusunda sağlayıcı yanıt vermedi. 956 isteğin iki profille uçtan uca karşılaştırması yerel x86 emülasyonunda tamamlandı. CPU’ya göre INT16 aynı önerileri ve anları seçti. İki INT8 ayarı da bir seçim anını değiştirdi. Bunlar fiziksel kartta tam INT16 hızlanması veya çift DSP kanıtı sunmuyor.

İki bağımsız CPU oturumuyla arşiv işleme hızı 419’dan 739 pencere/s düzeyine çıktı. Bu sonuç tek bir canlı isteğin bekleme süresine genellenemez.

## Tekrar

Takım dizininden boş çıktı dizinleriyle çalıştırın. Bağımlılıklar ve resmî denetim komutları ana README’de yer alır.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CIKTI_DIZINI=run/referans bash degerlendir-referans.sh
CIKTI_DIZINI=run/hizli bash degerlendir-hizli.sh
PYTHONPATH=.:hizli python3 -B hizli/test_hizli.py
python3 -B hizli/gru_tam.py --out run/uc-tur
python3 -B hizli/kontrol.py docs/o111/step
python3 -B docs/o111/katki/katki.py --root . --out run/katki
```

Aday içindeki `docs/o111` dizininde iki ayrı betik çıktısı, tur süreleri, sensör kimlik denetimi, kaynak tüketimi, ek deneyler ve dosya karşılaştırmaları yer alır. Daha geniş deney arşivinde başarısız sonuçlar da tutuldu.
