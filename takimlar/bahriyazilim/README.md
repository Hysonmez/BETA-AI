# Bahrirota STABIL 1.0

**Bir insansız deniz aracı ölçümü hemen mi yapmalı, yoksa biraz beklemeli mi?** STABIL, son iki saniyenin jiroskop verisinden on kısa ölçüm aralığındaki dönüş hızını tahmin eder. O1 kartında bir zaman seçer ve tahmindeki belirsizliği hesaba katarak o anı kullanmayı önerir veya kararı operatöre bırakır.

[**STABIL demosunu izle · 76 sn**](https://youtu.be/mQza_kA8VuE) · [Karar paneli](STABIL-V10.html) · [Kurulum](#kurulum-ve-çalıştırma) · [Kart sonuçları](#sonuçlar) · [Yedi yöntemin karşılaştırması](docs/deney10.md#yapay-zekânın-katkısı)

| Deney | Bulgular |
|---|---|
| O1-05 üzerinde 3.286 kayıtlı istek | İlk fırsata göre ortalama RMS açısal hız **%9,72 azaldı**. Ek bekleme ortalama 278 ms oldu. |
| Güven hesabı değişince | V0.9 ve V1.0 aynı anları seçti. Doğru öneri sayısı **1.490’dan 1.625’e** yükseldi. Her sürümde 50 hatalı öneri vardı. |
| Aynı teknenin daha sonraki 481 isteği | Doğru öneriler 100’den 120’ye, hatalı öneriler 5’ten 6’ya çıktı. Öneri başına hata iki sürümde de %4,76 oldu. |
| Sabit O1-05 üzerinde canlı IMU | Beş dakikada 60 karar, sıfırlama yok. Karar adımlarının %95’i 4,11 ms içinde tamamlandı. |

**Saha sınırı** · Fiziksel kart sabitken denendi. Hareketli tekne verileri kayıttan işlendi. Daha az dönüşün sensör doğruluğunu artırdığını henüz gösteremedik.

## Problem ve kullanım senaryosu

Bahrirota’nın gelecek İDA çalışmalarında ve benzer araç geliştiren ekiplerde, kısa bir ölçüm için uygun an seçimini araştırıyoruz. Deniz bağlantısı kopsa da O1, kendi jiroskobundan veri alıp yerel olarak karar verebilir. Sistem herhangi bir sensörü, motoru veya dümeni tetiklemez.

**Örnek karar** · CANOE 20-16-07 seyrinin ileri bölümündeki 14. istekte STABIL 100 ms bekledi. Tahmin 1,123 °/s, güven payı 0,349 °/s idi. Toplam 1,472 °/s, deneyde kullanılan 1,5 °/s sınırının altında kaldığı için ölçümü önerdi. Sonradan okunan hız ilk fırsatta 1,12 °/s, seçilen anda 0,82 °/s çıktı. [Kart kaydında](docs/card10/kararlar.json) bu örneği `later-20-16-07` ve `ix=669` ile bulabilirsiniz.

<details>
<summary>Karar panelini ve örneğin grafiğini göster</summary>

![İlk fırsat ile 100 ms sonraki seçimi, güven payını ve diğer adayları gösteren STABIL paneli](docs/panel10.png)

</details>

[STABIL-V10.html](STABIL-V10.html) dosyasını indirip tarayıcıda açın. İnternet gerekmez. İlk görünüm dört seyrin yeni 481 isteğini özetler. Karar inceleyicisi ana testin son 1.600 isteğini gösterir. Filtrelerden yanlış önerileri ve kaçırılan fırsatları da inceleyebilirsiniz.

## Donanım düzeneği

T3 Gemstone O1, dahili ICM-20948, SPI /dev/spidev0.3. Canlı deney sabit O1-05 üzerinde yapıldı. Kartı başta iki saniye düz ve hareketsiz tutun. Nominal 100 Hz okumalar onarlı bloklara ayrılır. Her blokta üç eksen ortalaması ve RMS hız hesaplanır. İki saniyelik geçmiş biriktikten sonra her beş saniyede bir istek oluşur.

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

[**Bahrirota STABIL’i YouTube’da izle**](https://youtu.be/mQza_kA8VuE) · O1-05 · 76 saniyelik kesintisiz uygulama kaydı

- **Sol panel** sabit O1-05’in ICM-20948 sensöründen canlı jiroskop verisini gösterir.
- **Sağ panel** CANOE 20-16-07 seyrinin ilk 15 test isteğini aynı kartta sırayla işler. Tekne çizimi jiroskobun bağıl dönüşünü gösterir.
- **İşlem** iki akışta da O1 CPU üzerinde gerçekleşir. Bilgisayar ekranı çizer ve kaydeder. Gerçekleşen değerler ölçüm zamanı geçtikten sonra görünür.

Bu kısa kesitte anlık hız eşiği GRU’dan daha sakin anlar seçti. Tüm test sonuçları ve karşılaştırma yukarıda yer alıyor.

[Kayıt yöntemi](docs/demo10.md) · [Canlı veri günlüğü](docs/card10/take.jsonl) · [Karar doğrulaması](docs/live10.json) · [Video dosyası özetleri](docs/video10.json)

## Bu yarışmadaki katkı

Bahrirota'nın gelecek İDA projelerinde ve başka ekiplerin araçlarında kullanılabilecek bir zamanlama modülü geliştirmek istedik. GRU ve TCN eğitimi, zaman seçimi, güven kalibrasyonu, cihaz denemeleri, karşılaştırma ve arayüz bu yarışma kapsamında geliştirildi. Önceki IMU sürücüsü uyarlandı.

## Kullanılan yapay zekâ araçları

Codex yazılım, model deneyleri, test, arayüz ve belgelendirmede, Claude önceki teknik incelemede kullanıldı.

## Takım ve lisans

**bahriyazılım** · Kaptan @ysfaymz · Üyeler @batuhanmuyltlu-prog, @fratyaldiz, @MCD-33, @nckra · Danışman yok.

| Bileşen | Kaynak ve koşullar |
|---|---|
| Ekip yazılımı ve ICM sürücüsü | [MIT](LICENSE) · [Sürücü bildirimi](docs/ICM-LICENSE.txt) |
| Eğitim ve ölçüm verileri | [Pohang](https://github.com/dhchung/pohang_canal_dataset) CC BY-NC 4.0 · [CANOE](https://github.com/utiasASRL/pycanoe/blob/main/DATA_LICENSE.md) CC BY 4.0 · [DMIAN](https://huggingface.co/datasets/matkodu/dmian-dataset) Apache-2.0 |
| Çıkarım | [NumPy 1.26.4](https://github.com/numpy/numpy/blob/v1.26.4/LICENSE.txt) BSD-3-Clause · [ONNX Runtime 1.15.0](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) MIT · [python-periphery 2.4.1](https://pypi.org/project/python-periphery/2.4.1/) MIT |
| Eğitim araçları | [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) BSD türü · [ONNX](https://github.com/onnx/onnx/blob/main/LICENSE) Apache-2.0 · [Sürümler](training/requirements.txt) |
| İsteğe bağlı kayıt | [Playwright](https://github.com/microsoft/playwright/blob/main/LICENSE) Apache-2.0 · [FFmpeg](https://ffmpeg.org/legal.html) derleme seçeneklerine bağlı LGPL/GPL |
| Hızlandırıcı | TI Edge AI 11.0 ve TIDL sağlayıcısı üreticinin kendi koşullarına tabidir. SDK ve sürücüler bu klasörde dağıtılmaz. |

[Atıflar, dönüşümler ve veri hakları](NOTICE.md). Ekip kodunun MIT lisansı veri kaynaklarına, model ağırlıklarına ve üretici araçlarına otomatik olarak uygulanmaz. Modelleri ekip eğitti. Pohang kaynaklı verilerde [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) geçerlidir. Bu çalışma ticari olmayan araştırma ve tekrarlanabilirlik amacıyla paylaşılıyor. Ağırlıklar için ayrıca ticari kullanım izni verilmiyor.
