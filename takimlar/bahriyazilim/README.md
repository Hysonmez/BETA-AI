# Bahrirota STABIL 1.4

**İnsansız deniz aracı ölçümü hemen mi yapmalı, biraz beklemeli mi?** STABIL, teknenin son iki saniyedeki dönüş hareketini izler. T3 Gemstone O1 üzerinde çalışan yapay zekâ modeli, önündeki on kısa zaman aralığı için hareketi tahmin eder. Sistem daha sakin bir an bekleyebilir. Seçtiği anda tahmin ve güven payı birlikte 1,50 °/s sınırını aşarsa ölçüm önermekten kaçınır.

[**76 saniyelik demo**](https://youtu.be/mQza_kA8VuE) · [Kurulum](#kurulum-ve-çalıştırma) · [Kart sonuçları](#sonuçlar) · [Teknik rapor](docs/v14/README.md) · [Karşılaştırma paneli](STABIL-V14.html)

## O1 üzerinde ne değişti?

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

<details>
<summary>Önceki sürümün kart testleri ve 11 seyirlik Doppler karşılaştırması</summary>

### V1.3 · Önceki sürümün kontrolleri

| Soru | Sonuç |
|---|---|
| Kart yetişiyor mu? | O1-14’te 180 saniye, 1.780 blok, 36 karar. Son SPI okumasının başlangıcından karara p95 **7,21 ms**. On örneğin toplanması dahil p95 **97,19 ms**. Aşım yok. Kart sabit. |
| Farklı teknede ne oldu? | 173 isteğin **152**’sinde uygun an yoktu. **17**’sinde GRU o anı kaçırdı. **4**’ünde doğru anı seçti ama ham tahmin yüksek kaldı. Ana yöntem hiç öneri vermedi. Daha erken onay deneyleri yanlışları artırdı. |
| Hızlandırıcıyı neden seçmedik? | Ayrı Doppler arşiv ağında TIDL16, 182 seçimin hepsini korudu. Ön işleme ve seçimle p95 CPU’da 3,44 ms, TIDL16’da 4,76 ms. TIDL8’in 32 seçimi değişti. [Donanım kanıtı](docs/denetim13/board.json) |

**Doppler araştırması** · 11 seyirde 629 kayıt için eşik seçimini dış seyirden ayırdık. Seçici ağ, en düşük hız kuralının 72 kararına müdahale etti. 63 seçim iyileşti, 9 seçim kötüleşti. Tüm isteklerde hata %7,12 azaldı. Aynı teknenin daha önce incelenmiş kayıtlarında yapıldı. Ayrı sabit ağın 12–13 karşılaştırmasında en düşük hızla 99/182 seçim aynıydı. Aykırı hızları eleyen basit kural, ortalama hatada sabit ağı geçti. [Deney, karşılaştırmalar ve sınırlar](docs/denetim13/README.md)

Takım klasöründe çevrimdışı denetim için aşağıdaki komutu kullanın. Tekrar eğitim gerekmez.

```bash
python3 -B -m training.check13
```

[Ayrıntılı V1.3 raporu](docs/denetim13/README.md)

</details>

<details>
<summary>İptal edilebilir hazırlık, 3B dijital ikiz ve arşiv deneyleri</summary>

### V1.2 · Tekneye özgü kalibrasyon

[**Karar panelini aç**](STABIL-V12.html) · [Yöntem ve tüm karşılaştırmalar](docs/deney12.md) · [Deney planı](docs/plan12.md)

H2OmniX'in daha önce incelenen 173 isteğinde ana GRU hiç öneri vermedi. İptal edilebilir hazırlık kullanan isteğe bağlı ek yöntem **4 koşullu adaydan 3'ünü korudu**. Üçü de hedef ölçümde 1,50 °/s altında kaldı. Uygun an bulunan 21 isteğin 18'i kaçtı. Aynı son kontrolle basit eşik de 19 adaydan 3'ünü korudu. Ayar seçiminden ayrılan 182 istekte toplam öneri 76'dan 82'ye çıktı. Hatalı öneri sayısı üçte kaldı. İstek zamanı kaydırılınca bir ek hatalı öneri görüldü.

O1-14 üzerinde normal başlangıçta 814 görev yerel sonuçlarla eşleşti. Beş başlangıcın toplamında basit eşik 731 hazırlıktan 111 ek öneri, uyarlamalı yöntem 176 hazırlıktan 62 ek öneri verdi. Her ikisinde birer ek hata görüldü. Ek kontrol hazırlık bloğunun sonuna kadar sürdüğü için tek aşamalı erken tetikleme gereken görevlerde ana GRU geçerlidir. Yarışma betiği ve ana ölçüt değişmedi. Tek komutla yeniden deneyin.

```bash
python3 -B -m training.check12 --full
```

### Üç boyutlu İDA gösterimi

[Tek dosyalık dijital ikizi indirip tarayıcıda açın](web/ikiz/build/STABIL-3D.html) · [Kontroller, veri kapsamı ve canlı bağlantı](web/ikiz/README.md)

Seyir 12 açıldığında **GRU · Neden?** düğmesi ilk ölçüm fırsatını ve seçilen andaki hareketi karşılaştırır. Önceki karara giderek beklemenin hareketi artırdığı örneği de görebilirsiniz. **Doppler seçimi** ayrı bir modelin paket tercihlerini gösterir. Bu ekran kayıt modunda üç gerçek tekne seyri ile bir sabit O1-05 kaydını oynatır. Gövde ve çevre temsilidir. Yönelim bağıl bir kestirimdir. Canlı kip ayrı bir kart bağlantısı gerektirir. Bu sürümde canlı bağlantı yalnızca yerel sinyal ve arşiv şemasıyla sınanmıştır.

**Dalga simülasyonu** ayrı bir inceleme ekranıdır. Tarayıcıda Simülasyon düğmesinden açılır. 24 noktada kaldırma kuvveti hesaplanarak düşey hareket, yalpa ve yunuslama gösterilir. Kütle ve boyutlar varsayımdır. Simülasyon çıktıları sensör, eğitim, değerlendirme ya da canlı demo verisi olarak kullanılmaz. Bu isteğe bağlı ekran yarışma betiği tarafından çalıştırılmaz. Çıkarımın tamamı O1 üzerinde yürütülür ve tarayıcı gerektirmez. [Three.js lisansı MIT](web/ikiz/THREE-LICENSE.txt) ve [DMIAN lisansı Apache 2.0](web/ikiz/DMIAN-APACHE.txt) kapsamında kullanılmıştır. [Model, birimler ve sınırlamalar](web/ikiz/README.md#dalga-simülasyonu) açıklanmıştır.

### Sonuçları yeniden üretin

Takım klasöründe NumPy ve ONNX Runtime kurulu Python ile çevrimdışı kontrolü başlatın.

```bash
python3 -B -m training.jury11
```

[11 seyir, 629 karşılaştırma ve 2.172 yapay hata deneyi](docs/juri/README.md) · [Sonuç tabloları](docs/juri/oof11.json)

Her seferinde bir seyri dışarıda bırakarak eğittiğimiz ağlar, en düşük hızı seçen kurala göre sekiz seyirde daha düşük, üçünde daha yüksek hata verdi. Tüm ortak isteklerde ortalama hata %9,42 azaldı. Bu geriye dönük çapraz kontrol ayrı eğitilmiş modeller kullanır. Aşağıdaki V1.1 deneyi tek bir sabit modele aittir.

### V1.1 · Sürekli kayıt yapan araçlar için iki ek seçenek

**Hangi hız kaydını saklamalıyız?** H2OmniX teknesinin eğitimden ayrılan iki seyrinde 816 gerçek Doppler paketi içeren 182 isteği karşılaştırdık. Yeni modelin seçtiği kayıtlarda referans hıza göre ortalama hata ilk pakete göre **%29,88 azaldı**. En düşük hız kuralına kıyasla fark %1,26 ve istatistiksel belirsizlik sürüyor. Karar için 900 ms veri birikir. İkinci seçenek, tamamlanmış IMU bloklarını 1,5 °/s sınırına göre denetler. Bu sabit ağ sonradan O1-14 üzerinde de denendi.

[**182 kararı tek tek incele**](STABIL-V11.html) · [Deney ve yeniden üretim](docs/deney11.md) · [Sabitlenen plan](docs/plan11.md)

</details>

## Problem ve kullanım senaryosu

Bahrirota’nın gelecek İDA çalışmalarında ve benzer araç geliştiren ekiplerde, kısa bir ölçüm için uygun an seçimini araştırıyoruz. Deniz bağlantısı kopsa da O1, kendi jiroskobundan veri alıp yerel olarak karar verebilir. Sistem herhangi bir sensörü, motoru veya dümeni tetiklemez.

**Örnek karar** · CANOE 20-16-07 seyrinin ileri bölümündeki 14. istekte STABIL 100 ms bekledi. Tahmin 1,123 °/s, güven payı 0,349 °/s idi. Toplam 1,472 °/s, deneyde kullanılan 1,5 °/s sınırının altında kaldığı için ölçümü önerdi. Sonradan okunan hız ilk fırsatta 1,12 °/s, seçilen anda 0,82 °/s çıktı. [Kart kaydında](docs/card10/kararlar.json) bu örneği `later-20-16-07` ve `ix=669` ile bulabilirsiniz.

<details>
<summary>Karar panelini ve örneğin grafiğini göster</summary>

![İlk fırsat ile 100 ms sonraki seçimi, güven payını ve diğer adayları gösteren STABIL paneli](docs/panel10.png)

</details>

[STABIL-V10.html](STABIL-V10.html) dosyasını indirip tarayıcıda açın. İnternet gerekmez. İlk görünüm dört seyrin yeni 481 isteğini özetler. Karar inceleyicisi ana testin son 1.600 isteğini gösterir. Filtrelerden yanlış önerileri ve kaçırılan fırsatları da inceleyebilirsiniz.

## Donanım düzeneği

T3 Gemstone O1, dahili ICM-20948, SPI /dev/spidev0.3. Canlı demo sabit O1-05’te, ek gecikme testi sabit O1-14’te yapıldı. Kartı başta iki saniye düz ve hareketsiz tutun. Nominal 100 Hz okumalar onarlı bloklara ayrılır. Her blokta üç eksen ortalaması ve RMS hız hesaplanır. İki saniyelik geçmiş biriktikten sonra her beş saniyede bir istek oluşur.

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

`run/results10/sonuc.json` içinde 3.286 istek ve yaklaşık %9,72 hareket azalması beklenir. Bilgisayardaki süreler donanıma göre değişir. Kartla kararları karşılaştırmak için aynı dizinde devam edin.

```bash
python -B -m training.validate10
python -B -m training.external10
python -B -m training.report10
```

<details>
<summary>Ek deneyler ve dosya doğrulaması</summary>

```bash
python -B -m training.baselines10
python -B -m training.quality10
python -B -m training.faults10
python -B -m training.check_live10
```

Linux’ta `sha256sum -c dosyalar.sha256`, macOS’ta `shasum -a 256 -c dosyalar.sha256` ile dosyaları doğrulayabilirsiniz. [Kartta doğrulanan dosyalar](docs/card10/runtime.sha256) önceki deneylerden gelen 16 TIDL dosyasını da içerir. Bu ikililer dağıtılmıyor. Linux’ta ortak dosyaları denetlemek için `grep -v 'model/.*-tidl' docs/card10/runtime.sha256 | sha256sum -c -` çalıştırın.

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
python3 -B -m src.profile10 --seconds 90 --profile standard --out oturum01.jsonl
```

Olaydaki `slot` ek blok sayısını, `estimate` tahmini hızı, `upper` güven paylı üst tahmini, `decision` öneriyi ve `cause` gerekçeyi gösterir. Özel tolerans için derece cinsinden `--angle` verilirse özel kararı `advice` alanından okuyun. Diğer görev profilleri araştırma amaçlıdır.

## Model

- **Mimari** · 2.842 parametreli [GRU](model/gru09.onnx), 20 × 10 girdi, 24 gizli birim, on ileri hız tahmini. Hazır ağırlık kullanılmadı. V1.0, V0.9’daki ağırlıkları aynen korur. Üç eksenin normu, hareket ölçeği ve gecikmeli iç çarpım ile farklar kullanılır.
- **Eğitim** · Pohang 00–02 üzerinde 71.787 örtüşen pencere. Hedefler gelecekteki on seçeneğin 100 ms’lik üç eksen RMS hızlarından üretilir. 03 kaydının ilk yarısı model seçimine, ikinci yarısı başlangıç kalibrasyonuna ayrıldı. PyTorch ile 18 eğitim turu yapıldı. Toplam eğitim süresi kaydedilmedi. [Eğitim deneyi](docs/fit09.json) · [Betik](training/fit09.py)
- **Test** · 192 Pohang ve sekiz CANOE seyrinden 3.094 istek. Takımın sağladığı [test verisi](test-seti/README.md) ile toplam 3.286 karar. CANOE dosyaları birden fazla istek içerir. Ayrıca 481 ileri zaman isteği ve ayrı teknede 173 görev var. 481 yeni görevdeki veriler güven kuralı sabitlendikten sonra alındı. Diğer kayıtlar önceki sürümlerde görüldü.
- **Zaman** · En fazla dokuz ek blok, nominal 900 ms, ayrıca bir blok hazırlık ve bir blok ölçüm. Kayıt zamanları değişken olduğundan ana sette en uzun ek bekleme 943,29 ms. Bu süre katı bir son tarih değildir.
- **Yeni güven hesabı** · Tamamlanan son 40 görevin tahmin hatasını o andaki hareket değişkenliğine göre ölçekler. Tekneye uyarlanan pay, 1,5 °/s örnek bütçeyi değiştirmez. Ayrıntılar [deney raporunda](docs/deney10.md).
- **CPU ve TIDL** · Ana yolun öznitelikleri, GRU, doğrusal başlık, Softplus, seçim ve kalibrasyon bütünüyle O1 CPU’da çalışır. O1-14 üzerinde ayrıca eğitilen öğrenci ağında üç evrişim ve iki ReLU TIDL’e devredildi. Girdi hazırlığı, çıktı dönüşümü ve karar CPU’da kaldı. Öğrencinin tek ağ p95 süresi CPU’da 0,96 ms, INT16'da 1,44 ms, INT8'de 1,52 ms. Öğrenci CPU’ya göre 33 ve 634 zaman seçimi değişti. Bu deney üretim GRU’sundan ayrıdır. [Önceki donanım kıyası](docs/hardware09.json) · [Derleme betiği](training/tidl09.sh)

## Sonuçlar

Birincil ölçüt, ilk fırsata göre ortalama RMS açısal hızın yüzde azalması. Doğrudan hedef daha sakin bir an bulmaktır. Tüm istekler, temkinli kalanlar dahil, hesaba girer. Hız azalması sensör doğruluğuna eşit değildir.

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

## Demo videosu

[**Bahrirota STABIL V1.0’ı YouTube’da izle**](https://youtu.be/mQza_kA8VuE) · O1-05 · 76 saniyelik kesintisiz uygulama kaydı

- **Sol panel** sabit O1-05’in ICM-20948 sensöründen canlı jiroskop verisini gösterir.
- **Sağ panel** CANOE 20-16-07 seyrinin ilk 15 test isteğini aynı kartta sırayla işler. Tekne çizimi jiroskobun bağıl dönüşünü gösterir.
- **İşlem** iki akışta da O1 CPU üzerinde gerçekleşir. Bilgisayar ekranı çizer ve kaydeder. Gerçekleşen değerler ölçüm zamanı geçtikten sonra görünür.

Bu kısa kesitte anlık hız eşiği GRU’dan daha sakin anlar seçti. Tüm test sonuçları ve karşılaştırma yukarıda yer alıyor.

[Kayıt yöntemi](docs/demo10.md) · [Canlı veri günlüğü](docs/card10/take.jsonl) · [Karar doğrulaması](docs/live10.json) · [Video dosyası özetleri](docs/video10.json)

## Bu yarışmadaki katkı

Bahrirota'nın gelecek İDA projelerinde ve başka ekiplerin araçlarında kullanılabilecek bir zamanlama modülü geliştirmek istedik. GRU ve TCN eğitimi, zaman seçimi, güven kalibrasyonu, cihaz denemeleri, karşılaştırma ve arayüz bu yarışma kapsamında geliştirildi. Önceki IMU sürücüsü uyarlandı.

## Kullanılan yapay zekâ araçları

Codex yazılım, model deneyleri, test, arayüz ve belgelendirmede, Claude teknik inceleme ve deney önerilerinde kullanıldı.

## Takım ve lisans

**bahriyazılım** · Kaptan @ysfaymz · Üyeler @batuhanmuyltlu-prog, @fratyaldiz, @MCD-33, @nckra · Danışman yok.

| Bileşen | Kaynak ve koşullar |
|---|---|
| Ekip yazılımı ve ICM sürücüsü | [MIT](LICENSE) · [Sürücü bildirimi](docs/ICM-LICENSE.txt) |
| Eğitim ve ölçüm verileri | [Pohang](https://github.com/dhchung/pohang_canal_dataset) CC BY-NC 4.0 · [CANOE](https://github.com/utiasASRL/pycanoe/blob/main/DATA_LICENSE.md) CC BY 4.0 · [DMIAN](https://huggingface.co/datasets/matkodu/dmian-dataset) Apache-2.0 · [MITO 31](https://data.mendeley.com/datasets/pz37h8vtjt/1) CC BY 4.0 |
| Çıkarım | [NumPy 1.26.4](https://github.com/numpy/numpy/blob/v1.26.4/LICENSE.txt) BSD-3-Clause · [ONNX Runtime 1.15.0](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) MIT · [python-periphery 2.4.1](https://pypi.org/project/python-periphery/2.4.1/) MIT |
| Eğitim araçları | [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) BSD türü · [ONNX](https://github.com/onnx/onnx/blob/main/LICENSE) Apache-2.0 · [Sürümler](training/requirements.txt) |
| İsteğe bağlı kayıt | [Playwright](https://github.com/microsoft/playwright/blob/main/LICENSE) Apache-2.0 · [FFmpeg](https://ffmpeg.org/legal.html) derleme seçeneklerine bağlı LGPL/GPL |
| Hızlandırıcı | TI Edge AI 11.0 ve TIDL sağlayıcısı üreticinin kendi koşullarına tabidir. SDK ve sürücüler bu klasörde dağıtılmaz. |

[Atıflar, dönüşümler ve veri hakları](NOTICE.md). Ekip kodunun MIT lisansı veri kaynaklarına, model ağırlıklarına ve üretici araçlarına otomatik olarak uygulanmaz. Modelleri ekip eğitti. Pohang kaynaklı verilerde [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) geçerlidir. Bu çalışma ticari olmayan araştırma ve tekrarlanabilirlik amacıyla paylaşılıyor. Ağırlıklar için ayrıca ticari kullanım izni verilmiyor.
