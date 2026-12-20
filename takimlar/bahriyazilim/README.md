# Bahrirota STABIL · Ölçüm zamanı seçimi

**İnsansız deniz aracı ölçümü şimdi mi yapmalı, kısa bir süre beklemeli mi?** STABIL son iki saniyelik jiroskop verisinden daha sakin bir an seçer. Seçtiği anı değiştirmeden, hareket tahmininin ölçüm önermek için yeterince güvenilir olup olmadığını denetler. Tüm hesaplar T3 Gemstone O1 üzerinde çalışır.

[**76 saniyelik demo**](https://youtu.be/mQza_kA8VuE) · [Kurulum](#kurulum-ve-çalıştırma) · [O1-11 sonucu](docs/onay/o111/durum.json) · [Deney raporu](docs/onay/README.md) · [Takım ve lisans](#takım-ve-lisans)

**3.286 istekte ilk fırsata göre ortalama RMS açısal hız %9,72 azaldı.** [Yarışma betiği](degerlendir.sh) her iki yöntemde de aynı zamanlama GRU’sunu kullanıyor. Ek bekleme ortalama 278 ms. Yeni denetim sayesinde aynı ölçüm anlarında **292 ek doğru öneri** aldık ve hatalı öneri sayısı **50’den 41’e** indi.

| Seçilen anda öneri | Önceki kural | Yeni denetim |
|---|---:|---:|
| Doğru öneri | 1.625 | **1.917** |
| Hatalı öneri | 50 | **41** |
| Uygun olduğu halde önerilmeyen | 923 | **631** |
| Kesinlik | %97,01 | **%97,91** |
| Duyarlılık | %63,78 | **%75,24** |
| F1 | 0,7696 | **0,8509** |
| O1-11 ortalama hesap süresi, eşleştirilmiş deney | 6,81 ms | 14,44 ms |

F1 burada **seçilen 100 ms içinde gerçek RMS açısal hız 1,50 °/s veya altındayken ölçüm önermeyi** değerlendiriyor. Yarışma için bildirdiğimiz ana metrik tüm isteklerdeki hareket azalması. F1 ek ölçüttür. [Ayrıntılı ölçüm](docs/onay/README.md) iki soruyu ayrı ele alıyor.

**Kanıtın sınırı** · Ana kayıtları geliştirmede gördük. Aynı dört seyrin sonradan ayrılan 370 isteğinde yanlış öneri 12’den 3’e, doğru öneri 213’ten 208’e indi. F1 0,7904’ten 0,7924’e çıktı. Zorlu 561 istekte F1 düştü. H2OmniX’in 173 isteğinde iki yöntem de öneri vermedi. Daha sakin bir an seçmenin sensör hatasını mutlaka azaltacağını gösteremedik.

[Demo](#demo-videosu) V1.0’da O1-05’in canlı IMU’su ve kayıtlı tekne hareketiyle çekildi. Son O1-11 deneyi kayıtlı seyirleri kullanır. [Ayrı teknede 50 dakikalık deney](docs/final21/README.md) ve [3B karar ekranı](demo-final/README.md) altı eksenli araştırma sürümüne aittir.

## Problem ve kullanım senaryosu

Bahrirota’nın gelecek İDA çalışmalarında ve benzer araç geliştiren ekiplerde, kısa bir ölçüm için uygun an seçimini araştırıyoruz. Deniz bağlantısı kopsa da O1, kendi jiroskobundan veri alıp yerel olarak karar verebilir. Sistem herhangi bir sensörü, motoru veya dümeni tetiklemez.

**Aynı seyirden iki karar.** [O1-11 karar dökümünde](docs/onay/o111/pairs.csv) `main` grubunda `later-20-16-07` satırlarını seçin. Her iki yöntemde de ölçüm zamanı aynı.

- `ix=219` için sistem 300 ms bekledi. Eski üst tahmin 1,830 °/s iken yeni üst tahmin 1,438 °/s oldu. Sistem bu kez ölçümü önerdi. Gerçek hız ilk fırsatta 1,550 °/s, seçilen anda **1,299 °/s** idi.
- `ix=19219` için 200 ms sonra hareket artıyordu. Üst tahmin 1,257’den 1,592 °/s’ye çıktı. Yeni yöntem öneriden kaçındı. Seçilen anda **2,282 °/s** ölçüldü.

<details>
<summary>Önceki V1.0 karar ekranını göster</summary>

![İlk fırsat ile 100 ms sonraki seçimi, güven payını ve diğer adayları gösteren STABIL paneli](docs/panel10.png)

</details>

[STABIL-V10.html](STABIL-V10.html) dosyasını indirip tarayıcıda açın. İnternet gerekmez. İlk görünüm dört seyrin yeni 481 isteğini özetler. Karar inceleyicisi ana testin son 1.600 isteğini gösterir. Filtrelerden yanlış önerileri ve kaçırılan fırsatları da inceleyebilirsiniz.

## Donanım düzeneği

T3 Gemstone O1, dahili ICM-20948, SPI /dev/spidev0.3. Yayımlanmış demo sabit O1-05’te çekildi. Ek gecikme testleri ve V1.6 paketinin yerel kayıtları sabit O1-14 üzerinde alındı. Kartı başta iki saniye düz ve hareketsiz tutun. Nominal 100 Hz okumalar onarlı bloklara ayrılır. Her blokta üç eksen ortalaması ve RMS hız hesaplanır. İki saniyelik geçmiş biriktikten sonra her beş saniyede bir istek oluşur.

O1-05’te jiroskop kapalı başladı. Sürücü, tanıdığı 0x07 eksen durumunda jiroskobu ölçüm süresince açıp normal çıkışta ve Python istisnasında eski durumunu geri yazar. Bilinmeyen ayarlarda durur. Aynı SPI aygıtını başka bir uygulamayla paylaşmayın. [Sürücü](src/icm.py) · [TDK DS-000189, bölüm 8.5](https://invensense.tdk.com/wp-content/uploads/2021/07/DS-000189-ICM-20948-v1.4.pdf#page=38)

## Kurulum ve çalıştırma

### Bilgisayarda tekrar

Depo kökünden başlayın. Aşağıdaki örnek Python 3.12 ve ayrı bir sanal ortam kullanır. Kurulumdan sonra değerlendirme çevrimdışı çalışır.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 onnxruntime==1.21.0
python -B olcum/kontrol.py --takim bahriyazilim
cd takimlar/bahriyazilim
python -B -m unittest discover -s tests
bash degerlendir.sh
```

`run/approval/sonuc.json` dosyasındaki ana sonuç yaklaşık %9,72 hareket azalmasıdır. `ek_metrikler.chosen_f1` değeri yaklaşık 0,8509 olmalı. [O1-11 kayıtlarını](docs/onay/o111/summary.json) kontrol etmek için ilk komut yeterli. Sonraki üç komut modeli tekrar çalıştırıp sekiz gruptaki 7.868 kararı ve iki kesintisiz akışı karşılaştırır. Son komut için yeni bir çıktı klasörü adı seçin.

```bash
python -B -m training.approval_verify
python -B -m training.approval_audit --main-result run/approval/kararlar.json
python -B -m training.approval_verify --audit run/approval-audit
python -B hizli/akis_onay.py --replay --check docs/onay/o111/pairs.csv --out run/akis01
```

<details>
<summary>Önceki güven kuralını ve araştırma sonuçlarını tekrar üret</summary>

```bash
bash degerlendir-birlesik.sh
python -B -m training.validate10
python -B -m training.external10
python -B -m training.report10
python -B -m training.baselines10
python -B -m training.quality10
python -B -m training.faults10
python -B -m training.check_live10
```

Linux’ta `sha256sum -c dosyalar.sha256`, macOS’ta `shasum -a 256 -c dosyalar.sha256` ile dosyaları doğrulayabilirsiniz. [Eski kart koşusunun arşiv listesi](docs/card10/runtime.sha256) önceki deneylerden gelen 16 TIDL dosyasını da içerir. Bu ikililer dağıtılmıyor. Linux’ta ortak dosyaları denetlemek için `grep -v 'model/.*-tidl' docs/card10/runtime.sha256 | sha256sum -c -` çalıştırın.

</details>

### O1 üzerinde yarışma ölçümü

Referans ortam T3 Gemstone OS Minimal v2026.1, Ubuntu 22.04, Python 3.10 ve t3-gem-o1-edgeai 11.0. Önceden kurulmadıysa resmî paket kaynağı bulunan O1’de kurulum sırasında `sudo apt install t3-gem-o1-edgeai` çalıştırılır. Dağıtımın NumPy ve ONNX Runtime paketlerini koruyun. Çıkarım sırasında internet gerekmez.

**Jüri ölçümü** için referans repo kökünden çalıştırın.

```bash
python3 olcum/kontrol.py --takim bahriyazilim
sudo python3 olcum/calistir.py --takim bahriyazilim
```

### Canlı sensör

Takım dizininde çalıştırın. **Canlı IMU** için O1’de yetkili SPI kullanıcısı ve python-periphery gerekir. Aşağıdaki ilk kurulum adımı paket yoksa internet gerektirir. Her çalıştırmada yeni bir günlük adı kullanın.

```bash
python3 -m pip install --target "$HOME/stabil-deps" python-periphery==2.4.1
export PYTHONPATH="$HOME/stabil-deps"
source /opt/t3-edgeai-env
python3 -B hizli/akis_onay.py --live 90 --out run/canli01
```

Bu komut, kart kimliği doğrulanırsa her beş saniyede bir istek üreten [izleme uygulamasını](hizli/akis_onay.py) açar. `slot` beklenen ek blok sayısını, `decision` yeni öneriyi, `reference` önceki kararı gösterir. Geri bildirim, seçilen blok tamamlandığında işlenir. IMU doğrulanamazsa uygulama durur. O1-11’de son oturumda bu nedenle yalnız kayıtlı jiroskop akışını sınadık. Kart olmadan aynı karar yolunu denemek için yukarıdaki `--replay` komutunu kullanın.

## Model

- **Zamanlama** · 2.842 parametreli [GRU](model/gru09.onnx), 20 × 10 girdi, 24 gizli birim, on ileri hız tahmini. Hazır ağırlık kullanılmadı. V1.0, V0.9’daki ağırlıkları aynen korur. Üç eksenin normu, hareket ölçeği ve gecikmeli iç çarpım ile farklar kullanılır.
- **Eğitim** · Pohang 00–02 üzerinde 71.787 örtüşen pencere. Hedefler gelecekteki on seçeneğin 100 ms’lik üç eksen RMS hızlarından üretilir. 03 kaydının ilk yarısı model seçimine, ikinci yarısı başlangıç kalibrasyonuna ayrıldı. PyTorch ile 18 eğitim turu yapıldı. Toplam eğitim süresi kaydedilmedi. [Eğitim deneyi](docs/fit09.json) · [Betik](training/fit09.py)
- **Test** · 192 Pohang ve sekiz CANOE seyrinden 3.094 istek. Takımın sağladığı [test verisi](test-seti/README.md) ile toplam 3.286 karar. CANOE dosyaları birden fazla istek içerir. Ayrıca 481 ileri zaman isteği ve ayrı teknede 173 görev var. Bu kayıtları geliştirmede gördük. Son denetim kuralı sabitlendikten sonra aynı dört CANOE seyrinin 370 ek isteğini ayırdık.
- **Zaman** · En fazla dokuz ek blok, nominal 900 ms, ayrıca bir blok hazırlık ve bir blok ölçüm. Kayıt zamanları değişken olduğundan ana sette en uzun ek bekleme 943,29 ms. Bu süre katı bir son tarih değildir.
- **Öneri kararı** · Seçim kesinleştiğinde [üç yardımcı GRU](model/v17/) aynı geçmişten hareketin üst tahminini üretir. Her biri 29.898 parametredir. [Eğitim betiği](training/fit17.py) ve [eğitim kayıtları](docs/v17/fit-1711.json) açıktır. [Yeni karar kuralı](src/approval.py) yardımcı üst tahmini son 40 tamamlanmış göreve göre düzeltir. Ana tahmin ile düzeltilmiş üst tahminin ikisi de 1,50 °/s sınırına uyarsa öneri verir. [Eğitim ayrımı ve sınırlamalar](docs/onay/README.md)
- **CPU ve TIDL** · Ana yolun öznitelikleri, GRU, doğrusal başlık, Softplus, seçim ve kalibrasyon bütünüyle O1 CPU’da çalışır. O1-14 üzerinde ayrıca eğitilen öğrenci ağında üç evrişim ve iki ReLU TIDL’e devredildi. Girdi hazırlığı, çıktı dönüşümü ve karar CPU’da kaldı. Öğrencinin tek ağ p95 süresi CPU’da 0,96 ms, INT16'da 1,44 ms, INT8'de 1,52 ms. Öğrenci CPU’ya göre 33 ve 634 zaman seçimi değişti. Bu deney üretim GRU’sundan ayrıdır. [Önceki donanım kıyası](docs/hardware09.json) · [Derleme betiği](training/tidl09.sh)

## Sonuçlar

[Yarışmanın ölçüm betiği O1-11’de tamamlandı](docs/onay/o111/durum.json). 3.286 istekte 1.958 önerinin 1.917’si sınır içinde kaldı. 41 hatalı öneri ve 631 kaçırılan sakin seçim var. Bütün istekler için ortalama ek bekleme 277,8 ms. İstek boyunca harcanan toplam hesap süresi ortalama 14,48 ms, p95 25,45 ms. Süreye fiziksel bekleme dahil değil.

[İki kayıtlı kesiti O1-11’de özgün zamanla tekrar oynattık](docs/onay/README.md#kayıtlı-hareketin-özgün-hızda-tekrarı). 142 isteğin 116’sında ölçüm önerildi ve bu önerilerin tümü hareket sınırına uydu. 548 bekleme ve seçim adımında en uzun hazır olma süresi 11,27 ms idi. Bu 142 istek yukarıdaki 370 isteğin alt kümesidir.

[F1 tanımı, zorlu seyirlerdeki gerilemeler ve tüm karşılaştırmalar](docs/onay/README.md) · [Karar dökümü](docs/onay/o111/pairs.csv) · [Önceden kaydedilen deney planı](docs/onay/plan.md)

Birincil ölçüt, ilk fırsata göre ortalama RMS açısal hızın yüzde azalması. Doğrudan hedef daha sakin bir an bulmaktır. Tüm istekler, temkinli kalanlar dahil, hesaba girer. Hız azalması sensör doğruluğuna eşit değildir.

<details>
<summary>Önceki sürümlerde O1-05 ve O1-14 ölçümleri</summary>

O1-14 üzerindeki [V1.4 koşusunda](docs/v14/board/durum.json) istek başına ortalama hesap süresi 12,06 ms, p95 süre 31,27 ms oldu. Aşağıda aynı GRU yönteminin O1-05 üzerindeki önceki üç koşusu yer alıyor.

| O1-05 · çevrimdışı ölçüm | [1. koşu](docs/card10/first/ozet.json) | [2. koşu](docs/card10/ozet.json) | [3. koşu](docs/card10/isolated/ozet.json) |
|---|---:|---:|---:|
| Resmî betik | Başarılı | Başarılı | Başarılı |
| 3.286 istekte hareket azalması | %9,72 | %9,72 | %9,72 |
| Tam isteğin ortalama hesap süresi | 12,29 ms | 12,36 ms | 11,81 ms |
| Tam isteğin p95 hesap süresi | 31,20 ms | 32,38 ms | 31,01 ms |
| Ortalama fiziksel ek bekleme | 278 ms | 278 ms | 278 ms |

Görüntü işlenmediği için hız ölçümünde sensör örnekleme ve karar sürelerini raporluyoruz. Sensör yaklaşık 100 Hz okunur, 10 Hz bloklar oluşturulur ve her beş saniyede bir ölçüm isteği başlatılır.

Üç koşuda da seçimler ve öneriler aynı. İlk koşudan sonra sensör başlatma kodu ve testler güncellendi. İkinci koşu canlı dayanıklılık testiyle eşzamanlı, üçüncü koşu tek başına yapıldı. Betik arşivden çalıştığı için commit alanı boş. [42 test](docs/card10/tests2.txt) · [Tüm kararlar](docs/card10/kararlar.json) · [Canlı kayıt denetimi](docs/live10.json)

[Sabit kartta beş dakikada](docs/card10/live.json) 2.980 bloktan 60 karar üretildi. Karar hesap süresinin p95 değeri 4,11 ms idi. Hiçbir hesap 100 ms’yi geçmedi. [100 yapay arıza denemesinde](docs/card10/isolated/faults10.json) uygulama bozuk geçmişi temizledi. Bu testler hareketli teknede doğrulama sağlamaz.

| Görev grubu | V0.9 doğru öneri | V1.0 doğru öneri | Hatalı öneri |
|---|---:|---:|---:|
| Ana test 3.286 | 1.490 | **1.625** | 50 → 50 |
| Yeni zaman kesitleri 481 | 100 | **120** | 5 → 6 |
| H2OmniX 173 | 0 | 0 | 0 → 0 |

Yeni kesitlerde öneri başına hata iki sürümde de %4,76. Bir seyirde 7 önerinin 3’ü sınırı aştı. Dış teknede tüm istekler temkinli kaldı. İki yöntem arasında ortak 142 Doppler ölçümünde hata %0,57 arttı. Dört yöntemde ortak 132 ölçümde %1,37 azaldı. Bu farklar kesin doğruluk kazanımı göstermiyor. [Seyir kırılımı ve belirsizlik](docs/deney10.md)

[Yedi yöntemin karşılaştırmasında](docs/deney10.md#yapay-zekânın-katkısı) yeni 481 istekte GRU ortalama hareketi %6,70, anlık hız eşiği %2,67 azalttı. Doğrusal yöntem 299, GRU 284 uygun an seçti. GRU’nun bu anların 120’sini kullanmayı önermesi, zaman seçimi ile güven kararının ayrı sonuçları olduğunu gösteriyor. Tabloyu yerelde `python3 -B -m training.baselines10` ile yeniden üretebilirsiniz.

</details>

<details>
<summary>Ek deneyler ve önceki modeller · CPU, ayrı teknede V2.1, gerçek Doppler ve sonar karşılaştırması</summary>

**O1-11 · Dört CPU uygulaması** · [Ölçümler ve tekrar komutları](docs/cpu-karsilastirma/README.md) · [İlk hız deneyi](docs/o111/README.md) · [Aynı bekleme süresinde model katkısı](docs/o111/katki/README.md)

Birleşik sürüm O1-11’de önceki hızlı GRU’ya göre istek başına hesap süresini **%15,34** kısalttı. Dört turun tamamında daha hızlıydı. Ana testte seçim anları ve öneriler korundu. Model ağırlıkları ve eşikler sabit kaldı. İstek ortalamalarının ortancası 8,07 ms’den 6,83 ms’ye indi. `bash degerlendir-birlesik.sh` ek güven denetimi olmayan birleşik sürümü, `bash degerlendir-hizli.sh` bir önceki hızlı sürümü, `bash degerlendir-referans.sh` özgün sürümü başlatır. Bu son dört yönlü CPU deneyi ekip ölçümüdür. Önceki resmî betik kayıtları kendi sürümlerine aittir.

**V2.1 ek deneyleri** · O1-11’de kayıtlı hareket kesitlerini işledik. Kartın IMU kimliği doğrulanamadı. Bu oturumda canlı sensör sonucu yok. TIDL deneyi altı eksenli yöntemin geçiş ağına aittir. INT8 tekrarlanabilirlik sorunları ve eksik INT16 süreleri nedeniyle hızlandırıcıyı varsayılan yapmadık. [Önceki deneyler](ARASTIRMA-GECMISI.md)

### V2.1 · Yeni teknede 50 dakikalık sınama

[**3B karar ekranı**](demo-final/STABIL-FINAL.html) · [**Karşılaştırma paneli**](STABIL-KARSILASTIRMA.html) · [Deney planı ve rapor](docs/final21/README.md) · [Doppler ve sonar](docs/final21/quality/README.md) · [TIDL](docs/final21/ti/README.md)

Modeli ve kuralları sabitledikten sonra ilk kez kullandığımız Pontoon of Science teknesinin 300.479 IMU örneğini işledik. Beach Pond’daki **601 isteğin 534’ünde** zamanında ulaşılabilen en az bir sakin an vardı.

| Yöntem | Doğru öneri | Hatalı öneri | Çekimser | Kaçan fırsat |
|---|---:|---:|---:|---:|
| Basit eşik | 499 | 30 | 72 | 35 |
| V2.1 temkinli, önceden seçilen profil | 384 | 8 | 209 | 150 |
| Normal profil, sabit ayarlar | 406 | 8 | 187 | 128 |
| Normal profil, çevrimiçi öğrenme | 418 | 8 | 175 | 116 |

Temkinli profil basit eşiğe göre **22 daha az hatalı öneri** verdi ve **115 daha az doğru öneri** yakaladı. Normal profilde öğrenme 12 ek doğru öneri sağladı. Temkinli profilde öğrenmeyi kapatınca toplamlar aynı kaldı. Hız tahmininde en düşük ortalama mutlak hatayı hareketli ortalama verdi. Tek bir tatlı su seyri açık denize genellenemez.

**Ölçüm kalitesi** · Eski H2OmniX seyirlerinde Doppler ile referans hız arasındaki fark ilk fırsata göre %13,72 azaldı (89 eşleşme), sabit beklemeye göre %9,71 arttı (87 eşleşme). Yeni teknedeki 293 sonar eşleşmesinde saçılım ilk fırsata göre %1,17 arttı. Her iki deneyde de genel bir doğruluk artışı gösteremedik. [Eşleştirme ve sınırlamalar](docs/final21/quality/README.md)

3B ekranı ve karşılaştırma panelini kullanmak için depoyu indirip ilgili HTML dosyasını tarayıcıda açın. [3B görselleştirme](demo-final/README.md) kayıtları ve simülasyonu gösterir.

### V2.1 · Tekneye özgü çevrimiçi kalibrasyon

[**Karar paneli**](STABIL-V21.html) · [Yöntem ve sonuçlar](docs/v21/README.md) · [Beş profil](docs/v21/comparison.csv) · [İstek kayıtları](docs/v21/replay/adaptive/requests.csv)

Altı eksenli araştırma sürümü son 48 tamamlanmış istekteki hatalardan öğreniyor. Hafif ve sert hareket için ayrı düzeltmeler tutuyor. Tekne değişiminde uygulama belleği sıfırlıyor. Fiziksel hareket sınırı 1,50 °/s olarak kalıyor.

**Altı eksenli 2.655 istekte** V2.0 ile 755 doğru ve 10 hatalı, V2.1 ile 873 doğru ve 17 hatalı erken öneri aldık. Aynı aramayı sabit ayarlarla çalıştırdığımızda 871 doğru ve 19 hatalı öneri geldi. Öğrenmenin net katkısı iki ek doğru ve iki daha az hatalı öneri. Kazancın çoğu hafif harekette ek fırsat aramaktan geldi.

Temkinli profil 772 doğru ve 10 hata verdi. Öğrenmeyi kapatınca temkinli profilde toplamlar aynı kaldı. H2OmniX 01–05’te 173 isteğin 19’unda uygun hedef vardı. Her profil 5 doğru ve 1 hatalı öneri verdi.

Bu karşılaştırmadaki seyirleri daha önce geliştirmede kullandık. İlk komut altı eksenli kayıtları tekrar oynatır. İkincisi üç eksenli veriyle ek değerlendirmeyi çalıştırır. Yarışma ölçümünün komutu `bash degerlendir.sh`.

```sh
python3 -B -m training.check21 --full
bash degerlendir-v21.sh
```

### O1 üzerinde V1.4 ile ne değişti?

[Resmî değerlendirme betiğini O1-14 üzerinde çalıştırdık](docs/v14/board/durum.json). Ana yöntem, CPU’da çalışan GRU modeli. **3.286 istekte, ilk ölçüm fırsatına göre ortalama RMS açısal hız %9,72 azaldı.** Ortalama 278 ms bekledik. 1.675 önerinin 1.625’inde hareket sınır içinde kaldı, 50’sinde sınırı aştı. Sistem kalan 1.611 istekte öneri vermedi. Ortalama hareket hesabına bütün istekler giriyor.

Aşağıdaki yüzdeler daha sakin bir an seçmenin sağladığı hareket azalmasını gösterir. Yüksek değer daha iyi. Bu ölçüm, fiziksel sensör doğruluğundaki değişimi göstermez.

| Kayıt grubu | İstek | Ana GRU | Deneysel hibrit |
|---|---:|---:|---:|
| Ana test | 3.286 | **%9,72** | %9,02 |
| H2OmniX 01–05 | 173 | %12,01 | **%14,93** |
| H2OmniX 12–13 | 182 | %7,74 | **%7,83** |
| CANOE, aynı dört seyrin yeni bölümleri | 859 | **%11,46** | %9,55 |
| MITO 31, yönelim açılarından türetilen hız | 535 | **%18,11** | %17,42 |

**Neden GRU’yu seçtik?** Hibrit yöntem GRU, yeni evrişimli ağ ve basit eğim tahminini birleştiriyor. H2OmniX’in ilk beş seyrinde hareketi daha çok azalttı. Ancak iki yöntem de bu 173 istekte erken öneri veremedi. Hibrit ana testte 52 hatalı öneri verdi ve yeni CANOE kesitlerinin dördünde de GRU’nun gerisinde kaldı. [Önceden belirlenen ölçütler](docs/v14/kurallar.md) · [Tüm karşılaştırmalar](docs/v14/README.md)

**Canlı kart denemesi** · Sabit O1-14’te hibrit yöntemi 180 saniye çalıştırdık. 1.780 blok ve 36 karar kaydettik. Son SPI okumasının başlangıcından karara p95 süre 9,03 ms, bloğun ilk okumasından itibaren 99,04 ms oldu. Sıfırlama veya 100 ms aşımı gözlemedik. Deniz hareketlerini ayrı olarak seyir kayıtlarından değerlendirdik. [Canlı test özeti](docs/v14/board/summary.json)

**Doppler arşivi** · Tamamlanmış 182 ölçüm penceresindeki 816 paketi toplu hazırlayarak aynı 182 seçimi koruduk. O1-14 CPU’da grubun ortanca işlem süresi 363,46 ms’den 14,37 ms’ye indi. Yaklaşık 25 katlık hızlanma arşiv analizine ait. Ek 60 tekrarda toplu işlem CPU’da 14,44 ms, TIDL16’da 14,02 ms sürdü. Yeni hareket ağında ise TIDL8 ve TIDL16 farklı girdilere sabit çıktı verdi. Bu nedenle hareket tahmininde hızlandırıcıyı devreye almadık. [Süreler](docs/v14/board/fast14.json) · [Çıktı denetimi](docs/v14/board/timing.json)

**Kendiniz inceleyin** · Depoyu indirdikten sonra [STABIL-V14.html](STABIL-V14.html) dosyasını tarayıcıda açın. 5.035 isteği, seçilen anları ve gerçekleşen hızları internet bağlantısı olmadan inceleyebilirsiniz. Takım dizininde `python3 -B -m training.check14` komutu kayıtlı O1 kararlarını yerel CPU sonuçlarıyla karşılaştırır.

[Demo](#demo-videosu) V1.0’da çekildi. Sabit O1-05’in canlı IMU akışını ve aynı kartta işlenen kayıtlı tekne hareketini gösterir. Yarışma betiği V1.4’te de aynı GRU’yu kullanır.

</details>

## Demo videosu

[**Bahrirota STABIL V1.0’ı YouTube’da izle**](https://youtu.be/mQza_kA8VuE) · O1-05 · 76 saniyelik kesintisiz uygulama kaydı

- **Sol panel** sabit O1-05’in ICM-20948 sensöründen canlı jiroskop verisini gösterir.
- **Sağ panel** CANOE 20-16-07 seyrinin ilk 15 test isteğini aynı kartta sırayla işler. Tekne çizimi jiroskobun bağıl dönüşünü gösterir.
- **İşlem** iki akışta da O1 CPU üzerinde gerçekleşir. Bilgisayar ekranı çizer ve kaydeder. Gerçekleşen değerler ölçüm zamanı geçtikten sonra görünür.

Video V1.0 zamanlama GRU’sunu gösterir. Sonradan eklenen üç ağlı öneri denetimini kart kayıtlarıyla ayrıca belgeledik. Bu kısa kesitte anlık hız eşiği GRU’dan daha sakin anlar seçti. Tüm test sonuçları ve karşılaştırma yukarıda yer alıyor.

[Kayıt yöntemi](docs/demo10.md) · [Canlı veri günlüğü](docs/card10/take.jsonl) · [Karar doğrulaması](docs/live10.json) · [Video dosyası özetleri](docs/video10.json)

## Bu yarışmadaki katkı

Bahrirota'nın gelecek İDA projelerinde ve başka ekiplerin araçlarında kullanılabilecek bir zamanlama modülü geliştirmek istedik. GRU ve TCN eğitimi, zaman seçimi, güven kalibrasyonu, cihaz denemeleri, karşılaştırma ve arayüz bu yarışma kapsamında geliştirildi. Önceki IMU sürücüsü uyarlandı.

## Kullanılan yapay zekâ araçları

Codex yazılım, model deneyleri, test, arayüz ve belgelendirmede, Claude teknik inceleme, deney önerileri, 65 satır çiftinin birlikte işlenmesi ve ilgili testlerde kullanıldı. Codex ayrıca öneri denetimi, tekrar testleri ve seyir bazlı karşılaştırmaları hazırladı. Önceden eğittiğimiz dört GRU’nun ağırlıklarını koruduk.

## Takım ve lisans

**bahriyazılım** · Kaptan @ysfaymz · Üyeler @batuhanmuyltlu-prog, @fratyaldiz, @MCD-33, @nckra · Danışman yok.

| Bileşen | Kaynak ve koşullar |
|---|---|
| Ekip yazılımı ve ICM sürücüsü | [MIT](LICENSE) · [Sürücü bildirimi](docs/ICM-LICENSE.txt) |
| Eğitim ve ölçüm verileri | [Pohang](https://github.com/dhchung/pohang_canal_dataset) CC BY-NC 4.0 · [CANOE](https://github.com/utiasASRL/pycanoe/blob/main/DATA_LICENSE.md) CC BY 4.0 · [DMIAN](https://huggingface.co/datasets/matkodu/dmian-dataset) Apache-2.0 · [MITO 31](https://data.mendeley.com/datasets/pz37h8vtjt/1) CC BY 4.0 |
| Ek dış kayıt | E. Shami ve M. Namvar, [Zenodo 18390431](https://doi.org/10.5281/zenodo.18390431), CC BY 4.0 · [Dönüşümler](docs/v16/extra/extra16.md) |
| Çıkarım | [NumPy 1.26.4](https://github.com/numpy/numpy/blob/v1.26.4/LICENSE.txt) BSD-3-Clause · [ONNX Runtime 1.15.0](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) MIT · [python-periphery 2.4.1](https://pypi.org/project/python-periphery/2.4.1/) MIT |
| Eğitim araçları | [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) BSD türü · [ONNX](https://github.com/onnx/onnx/blob/main/LICENSE) Apache-2.0 · [Sürümler](training/requirements.txt) |
| İsteğe bağlı kayıt | [Playwright](https://github.com/microsoft/playwright/blob/main/LICENSE) Apache-2.0 · [FFmpeg](https://ffmpeg.org/legal.html) derleme seçeneklerine bağlı LGPL/GPL |
| Hızlandırıcı | TI Edge AI 11.0 ve TIDL sağlayıcısı üreticinin kendi koşullarına tabidir. SDK ve sürücüler bu klasörde dağıtılmaz. |

[Atıflar, dönüşümler ve veri hakları](NOTICE.md). Ekip kodunun MIT lisansı veri kaynaklarına, model ağırlıklarına ve üretici araçlarına otomatik olarak uygulanmaz. Modelleri ekip eğitti. Pohang kaynaklı verilerde [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) geçerlidir. Bu çalışma ticari olmayan araştırma ve tekrarlanabilirlik amacıyla paylaşılıyor. Ağırlıklar için ayrıca ticari kullanım izni verilmiyor.
