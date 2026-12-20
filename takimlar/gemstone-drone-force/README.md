# IMU ile pervane hasarı tespiti (T3 Gemstone O1)

O1'in kart üstü IMU'su (ivme ve dönüş sensörü) X500 gövdesinin titreşimini ölçer. Küçük bir evrişimli ağ her saniye,
o anki motor gücünü (gaz) da hesaba katarak, pervanelerin sağlam mı hasarlı mı olduğuna karar verir.

![Sistemin özeti](docs/ozet.png)

## Problem ve kullanım senaryosu

Bir drone'un (İHA) havada kalması doğrudan pervanelerinin sağlam olmasına bağlıdır. Çatlamış, aşınmış ya da üzerine
çamur, buz veya bant gibi bir kütle yapışmış tek bir pervane bile dengesizlik oluşturur: gövde titrer, sensör ölçümleri
bozulur ve hasar büyürse pervane kırılarak drone'un düşmesine yol açabilir. Sahada pervaneler genellikle uçuştan önce
gözle kontrol edilir. Küçük hasarlar gözden kaçabilir, uçuşta oluşan hasar ise fark edilmez. Bu nedenle pervanelerin
drone'un kendi üzerinde izlenmesi ve hasar olduğunda uyarı verilmesi gerekir.

Bu projede konuyla ilgili 143 çalışma tam metinleriyle ve kamuya açık dört veri seti incelenmiştir. İncelenen
çalışmaların hiçbiri PX4 ya da ArduPilot'un (açık kaynak uçuş yazılımları) hazır denetimleriyle karşılaştırma
yapmamıştır. Bu karşılaştırma dört veri setinde yapılmıştır. PX4'ün dengesiz pervane denetimi varsayılan eşikte hiç
uyarı vermemiştir. ArduPilot'un titreşim ölçüsünün başarısı gövdeye göre çok değişmiştir (AUROC 0,58-0,91; AUROC 0,5
rastgele tahmin, 1 kusursuz ayırma demektir). Başka gövdelerin verisiyle eğitilen modeller yeni bir gövdede başarılı
olamamıştır (AUROC 0,27-0,70). İncelenen çalışmalarda drone üzerindeki kartta, ek sensör olmadan ve gerçek zamanlı
çalışan, eğitimden ayrı bir günde test edilmiş bir çözüm bulunmamıştır.

Geliştirilen sistem O1'in kart üstü IMU'sunu kullanan küçük bir evrişimli ağdır. Model önce kamuya açık DronePropA
verisiyle eğitilmiş, ardından Holybro X500 V2 üzerinde takımın aldığı kayıtlarla yeniden eğitilmiştir. Aynı pervane
farklı gazda farklı titreştiği için gaz düzeyi de modelin girdisidir. Karar bulutta ya da yer bilgisayarında değil,
titreşimin ölçüldüğü kartta verilir: IMU saniyede 1125 örnek üretir ve bu verinin bir bağlantıyla dışarı gönderilmesi
gerekmez. Model, O1'in yapay zekâ hızlandırıcısında (C7x/MMA) bir kararı yaklaşık 4 ms'de verir.

Eğitimden ayrı bir günde yapılan testte model, sağlam pervanelerde 216 kararda hiç yanlış alarm vermemiş, bantlı
pervanenin 108 penceresinin hepsinde alarm vermiştir. Sistem bugün drone yerdeyken, motorlar çalıştırılarak kalkış
öncesi test için kullanılmaktadır. Aynı IMU uçuşta da ölçüm yaptığından bir sonraki adım, uçuş sırasında izleme ve
arıza görüldüğünde iniş gibi bir önlemin alınmasıdır. Kod yalnız numpy ve onnxruntime kullanır. O1 taşıyan başka bir
drone'a, o gövdeden alınacak kısa kayıtlarla yeniden eğitilerek uyarlanabilir; kararın bir ROS 2 düğümüyle uçuş
yazılımına iletilmesi de sonraki adımlar arasındadır.

### Literatürle karşılaştırma

İncelenen 143 çalışmanın özeti aşağıdadır; çalışmaların tam listesi bağlantılarıyla [docs/literatur.md](docs/literatur.md)
dosyasındadır. Bir çalışma birden çok test ortamı ya da sensör kullanmış olabilir.

| Özellik | İncelenen 143 çalışma | Bu proje |
|---|---|---|
| Test ortamı | uçuş 81, simülasyon 24, sabit düzenek 32, bağlı uçuş 19 | yerde, motorlar çalışırken |
| Sensör | uçuş kontrolcüsü IMU'su 45, gövde ivmeölçeri 36, mikrofon 35, kol ivmeölçeri 27 | kartın kendi IMU'su, ek sensör yok |
| Motor komutlarını veri olarak kullanma | 23 | evet, gaz modelin girdisi |
| Modelin drone üzerindeki kartta çalışması | 13 (14 çalışmada kısmen) | evet, O1 üzerinde |
| INT8 nicemleme | 5 | evet, C7x/MMA hızlandırıcısında |
| Test verisinin ayrılması | 12 çalışmada kayıt ya da uçuş bazında | eğitimden ayrı bir günde alınan kayıtlar |
| PX4 / ArduPilot denetimleriyle karşılaştırma | 0 | 4 kamuya açık veri setinde |

## Donanım düzeneği

- **Sensör:** O1'in kart üstü ICM-20948 IMU'su (SPI, `/dev/spidev0.3`), 1125 Hz, ivmeölçer ±8 g. Ek sensör kullanılmamıştır.
- **Gövde:** Holybro X500 V2, 4 × 2216 KV880 motor, 4 × BLHeli_S 20A ESC, 4S 5000 mAh pil, siyah 1045 pervane takımı.
- **Motor sürme:** Uçuş kontrolcüsü kullanılmamıştır. O1'in PWM çıkışları (fiziksel pin 32, 33, 36, 12) ESC'leri doğrudan
  sürer (`src/kayit/motor_run.c`). Her gaz komutu IMU ile aynı saatle (CLOCK_MONOTONIC) kaydedilir.
- **Bağlama:** O1 üst plakaya vida ve aralayıcıyla bağlanmıştır. Gövde ağır bir tahtaya kayışla sabitlenmiştir, uçmaz.

![Düzenek: Holybro X500 V2 üzerinde T3 Gemstone O1](docs/duzenek.jpg)

Solda düzenek, sağda O1'in yakın görünümü. Dizüstü bilgisayar yalnız kartın terminaline bağlanmak için kullanılır;
model kartta çalışır.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Ek paket gerekmez: çıkarım yalnız numpy ve onnxruntime kullanır, ikisi de referans ortamda bulunur.
# requirements.txt ve apt.txt boştur. Derlenmiş TIDL dosyaları model/tidl/ altındadır.

# Kayıt araçlarını derleme (yalnız canlı izleme ve yeni kayıt için)
cd takimlar/gemstone-drone-force/src/kayit
gcc -O2 -Wall -I . imu_record.c o1_icm20948.c -lm -o imu_record
gcc -O2 -Wall -I . motor_run.c o1_pwm.c o1_safe.c -lm -o motor_run

# Canlı izleme (gaz yüzdesi elle ya da motor komut kaydından)
sudo python3 src/canli.py --canli --gaz 40
sudo python3 src/canli.py --canli --cmd src/kayit/<kayit>.cmd.csv
# Bitmiş bir kaydı gerçek zaman hızında oynatma
sudo python3 src/canli.py --phr <kayit>.phr --cmd <kayit>.cmd.csv

# test-seti/ ile değerlendirme (repo kök dizininden)
sudo python3 olcum/calistir.py --takim gemstone-drone-force
```

`degerlendir.sh` önce hızlandırıcıyı dener (`model/tidl/` ve onnxruntime'ın `TIDLExecutionProvider`'ı varsa), yoksa
modeli CPU'da çalıştırır. Kullanılan yol `sonuc.json` içinde `ek_metrikler.hizlandirici` (1 = C7x/MMA, 0 = CPU) ve
`yol.txt` dosyasına yazılır. Yalnız CPU için: `YOL=cpu bash degerlendir.sh`.

## Model

- **Mimari:** Dört evrişim bloğu (çekirdek 1×7, 1×5, 1×5, 1×3; ilk üçünde adım 2), global ortalama havuzlama ve tek
  çıkışlı tam bağlı katman; yaklaşık 26 bin parametre. Girdi 4 × 1 × 1000: üç ivme ekseni (1 s, 1000 örneğe yeniden
  örneklenmiş, ortalaması çıkarılmış) ve sabit bir gaz kanalı. TIDL yatay ve dikey adımın eşit olmasını istediği için
  evrişimler Conv2d olarak tanımlanmıştır.
- **Model biçimi:** ONNX (opset 13), FP32. Hızlandırıcıda TIDL'in INT8 derlemesi çalışır. Karşılaştırma için
  onnxruntime ile nicemlenmiş INT8 (QDQ) bir kopya da bulunur.
- **Model dosyaları:** `model/prop_cnn.onnx` (FP32, 105 kB), `model/prop_cnn_int8.onnx`, `model/tidl/` (TIDL derleme
  çıktıları), `model/model.json` (girdi tanımı, eşik, SHA256 özetleri, eğitim ve test kayıtlarının listesi).
- **Görev türü:** İkili sınıflandırma (`saglam` / `arizali`), her 1 s IMU penceresi için.
- **Başarım metriği ve gerekçesi:** Pencere düzeyinde dengeli doğruluk (iki sınıfın duyarlılıklarının ortalaması).
  İzlemede hem kaçırılan arıza hem yanlış alarm önemlidir; dengeli doğruluk ikisini eşit tartar ve sınıf sayıları
  değişse de anlamını korur. Ayrıca AUROC, yanlış alarm oranı ve arızalı sınıfın duyarlılığı verilmiştir.
- **Eğitim verisi:** Holybro X500 V2 üzerinde takımın aldığı kayıtlar (14-15 Aralık 2026). M1-M4 motor
  numarası, S5 ve S6 aşınmış pervane numarasıdır. Her kayıt rölanti, %30,
  %40 ve %50 gazda 20'şer saniyedir. Eğitimde 12 kayıt kullanılmıştır:
  - 6 sağlam (dört sağlam pervane, her kayıttan önce sökülüp yeniden takılmıştır),
  - 4 bant (bir pervanenin ucuna sarılmış yaklaşık 1,1 g elektrik bandı, her motorda bir kayıt),
  - 2 aşınmış pervane (S5: ucu hafif kırık, M3'te; S6: bir ucundan yaklaşık 1,5 cm kopuk, M2'de).

  Etiket dosya adından alınır (`<ayGün>_<durum>_m<motor>_g<adımlar>_r<tekrar>`). Pencereler yalnız sabit gaz
  adımlarından kesilir; rampalar, rölanti ve her adımın ilk saniyesi atılır. Pervanesiz kayıtlar yalnız IMU ile gaz
  kaydının hizasını kontrol etmek için kullanılmıştır. Veri setinin CC BY 4.0 lisansıyla yayımlanması planlanmaktadır.

  Ön eğitim için DronePropA (QDrone 2 uçuşları, 1 kHz, CC BY 4.0, doi:10.17632/ftdyxrr3c5.1) kullanılmıştır. Eğitim
  kayıtları içindeki çapraz doğrulamada ön eğitimli model 0,82, ön eğitimsiz model 0,77 vermiş; ön eğitimli model
  seçilmiştir.
- **Çıkarılan sınıf: gevşek motor.** Her motorda iki vidası gevşetilmiş birer kayıt alınmıştır. Bu kayıtlar sağlamdan
  ayrılmamıştır. Dört kayıt da aynı gün alındığından ve başka günden test kaydı olmadığından bu sınıf modelden
  çıkarılmıştır (`training/veri.py`). Kayıtlar veri setinde durmaktadır.
- **Test verisi:** `test-seti/`, sınıflandırma biçiminde: `siniflar.txt` ve `goruntuler/<sınıf>/<kayıt>_w<sıra>.csv`.
  Her dosya bir 1 s penceredir; sütunlar `t_s` (pencere başından saniye), `ax`, `ay`, `az` (m/s², ham, yerçekimi dahil) ve
  `gaz_yuzde`. Test seti 17 Aralık'ta, eğitimden ayrı bir günde alınan 8 kayıttan oluşur: 4 sağlam, 2 bant (M2, M4),
  2 aşınmış pervane (S5 M3'te, S6 M2'de). Kayıt sırası önceden belirlenmiş, sağlam kayıtlar hasarlıların arasına
  yerleştirilmiştir. Liste eğitimden önce `training/test_kayitlari.txt` dosyasına yazılmış; bu kayıtlar eğitimde ve model
  seçiminde kullanılmamıştır. Aşınmış pervaneler göbek yönü nedeniyle yalnız eğitimdeki motorlarına takılabildiğinden
  aşınma testi başka motora genellemeyi göstermez. Pencereler örtüşmez (1 s kaydırma).
- **Eğitim süreci:** Mac (Apple M1, CPU), Python 3.12, PyTorch 2.15. AdamW, öğrenme oranı 2e-3, 12 epok, sınıf
  ağırlıklı ikili çapraz entropi, ivme kanallarına ±%10 kazanç oynatma. Model seçimi yalnız eğitim kayıtları içinde,
  kayıtlara göre gruplu 5 katlı çapraz doğrulamayla yapılmıştır. Karşılaştırma için spektral öznitelikler + gradyan
  artırmalı karar ağaçları (GBT) da eğitilmiştir. Betikler: `training/veri.py`, `training/egit.py`.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00 (AM67A), x86_64 Linux Docker içinde: `tensor_bits` 8,
  `accuracy_level` 1, eğitim kayıtlarından 50 kalibrasyon penceresi, `c7x_firmware_version` = `11_00_00_00`.
  Betik: `training/tidl_derle.py`.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Ağın 11 düğümünün hepsi tek bir TIDL alt grafiğine girmiştir: dört evrişim
  (ReLU'larla birlikte), global ortalama havuzlama ve tam bağlı katman C7x/MMA'da INT8 çalışır. CPU'da (Cortex-A53)
  kalanlar: CSV okuma, 1000 örneğe yeniden örnekleme, ortalama çıkarma, gaz kanalını ekleme ve karar (logit > 0).
  Kartta (v2026.3 imajı) 17 Aralık kayıtlarında TIDL ve CPU kararları birebir aynıdır. Bu imajda
  TIDL çıktısının işareti doğru ancak ölçeği hatalıdır (yaklaşık ±0,002, CPU'da -32 ile +39). Karar işarete bağlı
  olduğundan etkilenmez; olasılık ve AUROC için CPU değerleri kullanılmıştır. Bu nedenle TIDL yolunda
  `sonuc.json` içindeki AUROC 0,871'den farklı çıkabilir; dengeli doğruluk ve yanlış alarm sayısı değişmez.
- **Hazır model kullanıldıysa:** Kullanılmamıştır, model sıfırdan eğitilmiştir.

## Sonuçlar

17 Aralık test seti (8 kayıt, 432 pencere). Doğruluk değerleri Mac'te onnxruntime ile alınmıştır; FP32 ve INT8 model
her pencerede aynı kararı vermiştir. Gecikme kartta ölçülmüştür.

| | Değer |
|---|---|
| Dengeli doğruluk (pencere) | 0,808 |
| AUROC | 0,871 |
| Yanlış alarm (sağlam pencereler) | 0 / 216 |
| Hasarlı pencerelerde duyarlılık | 133 / 216 |
| Gecikme (kart, TIDL, pencere başına) | yaklaşık 4 ms |
| FPS (1000 / ortalama gecikme) | yaklaşık 250 pencere/s |

Kayıt kayıt alarm veren pencere sayısı (her gaz adımında 18 pencere):

| Kayıt | %30 | %40 | %50 |
|---|---|---|---|
| 4 sağlam kayıt | 0 / 72 | 0 / 72 | 0 / 72 |
| Bant, M2 | 18 / 18 | 18 / 18 | 18 / 18 |
| Bant, M4 | 18 / 18 | 18 / 18 | 18 / 18 |
| Aşınmış S6 (uç kopuk), M2 | 0 / 18 | 7 / 18 | 18 / 18 |
| Aşınmış S5 (uç hafif kırık), M3 | 0 / 18 | 0 / 18 | 0 / 18 |

Bant her gazda ve iki motorda da bulunmuştur. Ağır aşınmış S6 gaz arttıkça bulunmaktadır. Hafif hasarlı S5 bulunamamıştır: titreşimi sağlam pervaneyle aynı düzeydedir (%50 gazda S5 6,0 m/s²,
aynı günün sağlam kayıtları 6,2-9,5 m/s²). Bu tür hasar için ses ya da motor akımı ölçümünün eklenmesi planlanmaktadır.

## Demo videosu

https://youtu.be/MSVDe4ZW_50 (kesintisiz canlı çekim; açıklamalar altyazıyla eklendi)

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Yalnız `src/kayit/o1_*.c` sürücü dosyaları açık kaynak
t3-gemstone-o1-simulink paketinden (MIT) alınmıştır.

## Kullanılan yapay zekâ araçları

Kodun ve belgelerin yazımında Claude (Anthropic) kullanıldı; veri toplama, deneyler ve kararlar ekibe aittir.

## Takım ve lisans

- **Takım:** Gemstone Drone Force
- **Takım Kaptanı:** @Povajaiming
- **Üyeler:** @tugra8005, @Povajaiming, @Baki-B, @planckestein
- **Danışman:** var
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - onnxruntime (MIT) ve numpy (BSD-3-Clause): kartta çıkarım.
  - PyTorch, scikit-learn, SciPy (BSD-3-Clause), onnx (Apache-2.0): yalnız eğitimde, kartta kullanılmaz.
  - TI edgeai-tidl-tools 11_00_06_00 ve tidl_tools (TI lisansı): yalnız derlemede; repoya TI kodu kopyalanmadı.
  - DronePropA (doi:10.17632/ftdyxrr3c5.1, CC BY 4.0): ön eğitim.
  - `src/kayit/o1_*.c`: t3-gemstone-o1-simulink (MIT).
