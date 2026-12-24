# OxiGuard: T3-GEM-O1 üzerinde GNSS spoofing tespiti ve otopilota yanıt

OxiGuard, T3-GEM-O1'de çalışan yapay zekâ ile sahte GNSS sinyallerini yakalayan ve otopilota yanıt verdiren
bir sistemdir. Altyapısını da ekip olarak biz geliştirdik: kartın R5F gerçek zamanlı çekirdeği için
Rust/Embassy desteğini (**[embassy-k3](https://github.com/abcmakine/embassy-k3)**) ve bu çekirdekte çalışan
kendi otopilotumuzu (**[oxipilot](https://github.com/abcmakine/oxipilot)**) sıfırdan yazdık. Uçuşu izlediğimiz
yer istasyonu **[OxiDeck](https://github.com/abcmakine/oxideck)** da bize aittir. Ayrıntılar:
[Bu yarışmadaki katkı](#bu-yarışmadaki-katkı).

> **Yapay zekâ yalnızca T3-GEM-O1 üzerinde çalışır.** Canlı kullanımda sensör verisi kartın kendi IMU'sundan
> (ICM-20948) gelir ve kartın R5F çekirdeğindeki oxipilot uçuş kontrolcüsünden geçer. Model çıkarımı kartın A53
> çekirdeklerinde ONNX Runtime ile yapılır. Karar kartta verilir ve uçuş kontrolcüsüne yine kartın içinden
> iletilir. PC yalnızca ekrandır: Ethernet kablosu çekilse bile kart tespit etmeye ve yanıt vermeye devam
> eder. Bulut ya da internet kullanılmaz.

IMU, tutum ve GNSS akışını birlikte okuyan küçük bir evrişimli sinir ağı, sahte GNSS sinyallerini
(spoofing) gerçek zamanlı olarak tespit eder ve saldırının türünü söyler. Tespit bir uyarıyla kalmaz.
OxiGuard sahte konumu karantinaya alır. Seçilen politikaya göre de otopilottan GNSS'siz bir moda geçmesini
ya da inmesini ister.

[![OxiGuard demosu: solda OxiDeck, sağ üstte kartın sunduğu panel, sağ altta kartın çıkarım logu](docs/img/demo_onizleme.gif)](docs/oxiguard_demo.mp4)

**▶ [Demo videosunun tamamını izleyin](docs/oxiguard_demo.mp4)** (90 s, kesintisiz, Türkçe altyazılı).
Yukarıdaki önizleme aynı videonun 5 kat hızlandırılmış hâlidir.

### Videoda ne görüyorsunuz?

**Yapay zekâ bu videoda da T3-GEM-O1 üzerinde çalışır.** Simülasyon yalnızca uçuş verisini sağlar; model
simülatörde ya da PC'de çalışmaz.

| Ne | Nerede |
|---|---|
| Uçuş verisi: oxipilot simülatöründe önceden üretilmiş IMU, tutum ve GNSS kaydı | Dosya kartta durur, kart 10 Hz ile oynatır |
| Sahte GNSS sinyali (saldırı) | **T3-GEM-O1**, yazılımla eklenir |
| Öznitelik çıkarımı ve **OxiGuard-CNN çıkarımı** (ONNX Runtime, ~2,6 ms) | **T3-GEM-O1**, A53 çekirdekleri |
| Alarm kararı, GNSS karantinası, AltHold / iniş komutu | **T3-GEM-O1** |
| Ekran: OxiDeck, tarayıcı ve SSH penceresi | PC: görüntüler, saldırıyı başlatma ve durdurma komutunu karta gönderir; çıkarım yapmaz |

Videonun sağ altındaki pencere karta SSH ile bağlıdır: kartın çıkarım logu canlı akar ve her satırda ölçülen
çıkarım süresi yazar.

**Kart neden kadrajda yok?** Harici sensör kullanılmamıştır: karta bağlı kamera, GNSS alıcısı ya da başka bir
çevre birimi yoktur. Video bu yüzden bir ekran kaydıdır; karta Ethernet üzerinden bağlı PC'nin ekranını
gösterir. Canlı kullanımda sensör verisi kartın üzerindeki ICM-20948 IMU'dan gelir. Videoda ise hareket
hâlindeki bir araç gösterilebilsin diye bunun yerine simülasyon uçuşu kullanılmıştır.

**Bağlantı nasıl yapıldı?** Kart ile PC arasında tek bir Ethernet kablosu vardır:

```
 T3-GEM-O1 (kart_servisi.py --ucus)                    PC (ekran ve kumanda)
   uçuş kaydı ─▶ saldırı ─▶ yapay zekâ ─▶ karar
        ├── MAVLink 2 / UDP ────────── Ethernet ─────▶ OxiDeck: araç, uçuş modu, uyarı
        ├── HTTP :8090 ─────────────── Ethernet ─────▶ tarayıcı: OxiGuard paneli
        └── SSH ────────────────────── Ethernet ─────▶ terminal: kartın çıkarım logu
```

1. Kart, PC'ye Ethernet kablosuyla bağlanır ve ikisi aynı ağda IP adresi alır.
2. Kartta `kart_servisi.py`, `--oxideck <PC-ip>:<port>` ile başlatılır; araç ve alarm mesajları bu adrese gider.
3. PC'de OxiDeck aynı UDP portunu dinler, tarayıcıda `http://<kart-ip>:8090` açılır.

Komutlar: [Kurulum ve çalıştırma](#kurulum-ve-çalıştırma). Saniye saniye akış: [Demo videosu](#demo-videosu).

### Mimari

Canlı kullanımda, kartın kendi IMU'su ve R5F'teki oxipilot ile:

![Mimari](docs/img/mimari.svg)

## Problem ve kullanım senaryosu

İHA'lar konumlarını büyük ölçüde GNSS'e (GPS) dayandırır. Spoofing saldırısında saldırgan, gerçek
uydulardan daha güçlü sahte sinyal yayınlar ve aracın kendini başka bir yerde sanmasını sağlar. Asıl
tehlike, iyi bir spoofer'ın konumu ve hızı **kendi içinde tutarlı** biçimde, yavaşça kaydırmasıdır. Bu
sırada alıcının kalite göstergeleri (uydu sayısı, doğruluk) bozulmaz, hatta iyileşir.

OxiGuard bu saldırıyı aracın kendi bağımsız sensörleriyle yakalar. Sahte sinyal konumu kaydırabilir ama
aracın gerçekte yaşadığı ivmeyi ve tutumu değiştiremez. Bu yüzden IMU'nun ölçtüğü özgül kuvvet ve irtifa,
GNSS'in anlattığı hareketle çelişir. Model son 6,4 saniyelik pencerede bu çelişkiyi arar ve dört sınıftan
birini seçer:

| Sınıf | Saldırı |
|---|---|
| `temiz` | Saldırı yok (alıcı gürültüsü, yavaş değişen konum hatası ve çok yollu yansıma dahil) |
| `sicrama` | Ani konum ya da hız sıçraması (kaba spoofer, sinyalin ele geçirildiği an), 2B ya da 3B |
| `suruklenme` | Yavaş sürükleme (drag-off): konum ve hız tutarlı biçimde, sabit sahte ivmeyle kaydırılır; yatay ya da tırmanma/alçalma bileşenli (3B) |
| `gecikme` | Meaconing / kayıt-tekrar: GNSS, gerçek hareketin 0,5–2,5 s gecikmiş kopyasıdır |

### Saldırı altında sistem ne yapar?

Her 100 ms'de bir çıkarım yapılır. Karar bir histerezis katmanından geçer (`src/karar.py`); böylece tek
bir pencere yanlış alarm üretemez:
- P(spoof) EMA'sı ardışık üç adım 0,85'i aşarsa alarm açılır.
- EMA 15 adım boyunca 0,35'in altında kalırsa alarm kapanır.

Alarm açıldığında ne olacağını **yanıt politikası** belirler. Politika kartta `--politika` ile ya da
panelden seçilir:

| Politika | Ne olur |
|---|---|
| 1 · `uyar` | OxiDeck'e kritik `STATUSTEXT` gider ("GNSS SPOOFING (sürükleme)"). Otopilota dokunulmaz. |
| 2 · `karantina` (varsayılan) | Uyarıya ek olarak GNSS karantinaya alınır: sahte konum otopilota ve yer istasyonuna **geçirilmez**, saldırı başlamadan önceki son güvenilir konum yayınlanır. Alarm kalkınca karantina kendiliğinden kalkar. |
| 3 · `althold` | Karantinaya ek olarak oxipilot'a `DO_SET_MODE → AltHold` gönderilir. AltHold, konum için GNSS kullanmayan bir irtifa tutma modudur. |
| 4 · `inis` | Karantinaya ek olarak oxipilot'a `NAV_LAND` gönderilir ve araç bulunduğu yere iner. |

Komutlar MAVLink ile, kartın içinden, R5F'teki gerçek oxipilot'a gider. oxipilot'un `COMMAND_ACK`
yanıtı panelde gösterilir. Masa testinde araç silahsız olduğu için oxipilot mod değişikliğini kurallı
biçimde **reddeder**. Bu red, komut zincirinin uçtan uca çalıştığının kanıtıdır:

```
EYLEM: ALARM: GNSS spoofing (sürükleme) tespit edildi
EYLEM: GNSS karantinaya alındı: sahte konum otopilota/yer istasyonuna geçirilmiyor
EYLEM: oxipilot'a komut: DO_SET_MODE → AltHold
EYLEM: oxipilot yanıtı: AltHold (GNSS'siz irtifa tutma) → RED (araç silahsız: masa testi)
EYLEM: GNSS yeniden tutarlı: alarm kalktı
EYLEM: GNSS karantinası kaldırıldı
```

**Neden uçta?** Spoofing, haberleşmenin de karıştırıldığı ortamlarda yapılır. Karar, yer istasyonuna ya da
buluta gidip gelmeden, araç üzerinde ve milisaniyeler içinde verilmelidir. Ancak böylece uçuş kontrolcüsü
GNSS'i hemen devreden çıkarıp IMU ve barometreyle devam edebilir.

## Donanım düzeneği

Tek kart, ek donanım yok: **T3 Gemstone O1 (TI AM67A)**. Yer istasyonu PC'si Ethernet ile karta
bağlıdır, ama yalnızca ekran olarak kullanılır.

| Kartın parçası | Ne çalışır |
|---|---|
| **ICM-20948 IMU** (kart üstü, MCU_MCSPI0) | 1 kHz ivme ve jiroskop: yarışmanın istediği sensör verisi |
| **MAIN R5F çekirdeği** | [oxipilot](https://github.com/abcmakine/oxipilot) uçuş kontrolcüsü, [embassy-k3](https://github.com/abcmakine/embassy-k3) üzerinde. IMU'yu okur, tutum ve hız kestirir, MAVLink yayınlar ve komut kabul eder. |
| **RPMsg** (R5F ↔ A53) | oxipilot'un MAVLink akışı; `k3-bridge` bu akışı kartta UDP'ye açar |
| **A53 çekirdekleri (Linux)** | `src/kart_servisi.py`: öznitelik çıkarımı, **OxiGuard-CNN çıkarımı (ONNX Runtime)**, karar katmanı, yanıt politikası, MAVLink çıkışı, web paneli (`:8090`) |
| **C7x/MMA hızlandırıcı** | TIDL derlemesine hazır model (bkz. *Hızlandırıcıda / CPU'da çalışan kısım*) |

Kartta GNSS alıcısı yok. Bu yüzden GNSS alıcısı ve spoofer **kartta, yazılımla** modellenir
(`src/gnss_sim.py`):
- Alıcı: Gauss-Markov konum hatası, hız gürültüsü, uydu sayısı ve doğruluk.
- Spoofer: sürükleme (2B/3B) ve sıçrama (2B/3B).

Saldırıyı panelden siz düğmeyle başlatırsınız; model saldırının ne zaman başladığını bilmez. IMU ve tutum
gerçek sensörden ve gerçek uçuş kontrolcüsünden gelir. Spoofing tespiti de tam olarak GNSS'in bu gerçek
verilerle çelişmesine dayanır.

```
 T3-GEM-O1 ───────────────────────────────────────────────────────────────────────────────
  ICM-20948 ─SPI─▶ R5F: oxipilot (embassy-k3)  ──RPMsg──▶ k3-bridge ──UDP──▶ A53: kart_servisi.py
                     ▲ tutum, hız, mod, ACK                                    │ GNSS alıcısı + spoofer
                     └──────── DO_SET_MODE / NAV_LAND (yanıt politikası) ◀─────┤ OxiGuard-CNN (ONNX Runtime)
                                                                               │ karar + karantina
 ──────────────────────────────────────────────────────────────────────────── │ ─────────────────────
  PC (yalnızca ekran): OxiDeck yer istasyonu (MAVLink) · tarayıcıda OxiGuard paneli ◀┘
```

Kartta gerçek uçuş olmadığı için modelin hareket hâlindeki başarımı ayrıca gösterilir. Bunun için oxipilot
simülatöründe üretilmiş uçuşlar kullanılır: `kart_servisi.py --ucus demo/ucus_sitl_5000.npy` bir SITL
uçuşunu kartta 10 Hz ile oynatır ve aracı OxiDeck'e gönderir; çıkarım yine kartta yapılır.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0. Ek paket gerekmez:
numpy ve onnxruntime (TIDL destekli) Edge AI paketiyle gelir. Kurulumdan sonra her şey internetsiz
çalışır.

```bash
# Kurulum (requirements.txt, apt.txt, varsa model dosyalarının indirilmesi ve kurulum.sh)
sudo apt update && sudo apt install t3-gem-o1-edgeai git
git clone https://github.com/Hysonmez/BETA-AI.git && cd BETA-AI

# Uygulamayı çalıştırma (kartta; oxipilot R5F'te çalışıyor ve k3-bridge açıkken)
sudo su
source /opt/t3-edgeai-env
python3 takimlar/beta-ai/src/kart_servisi.py --oxideck <PC-ip>:14550 --politika karantina
#   panel: http://<kart-ip>:8090   ·   OxiDeck: UDP 14550'yi dinler, uyarılar ve harita orada
# Videodaki demo: oxipilot SITL uçuşu kartta oynatılır, OxiDeck'te uçan araç görünür (R5F gerekmez)
python3 takimlar/beta-ai/src/kart_servisi.py --ucus takimlar/beta-ai/demo/ucus_sitl_5000.npy --oxideck <PC-ip>:14550 --politika althold

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim beta-ai
```

Adım adım tam kurulum: **[docs/KURULUM.md](docs/KURULUM.md)**. Rehberde şunlar anlatılır: oxipilot'u
R5F'e yüklemek, OxiDeck, simülasyon demosu, modeli yeniden eğitmek ve sorun giderme.

## Model

- **Mimari:** OxiGuard-CNN, zaman ekseninde 1B evrişim. TIDL dostu olsun diye 2B evrişim (çekirdek k×1) olarak yazıldı.
  - 6 evrişim bloğu (Conv-BN-ReLU), 3 MaxPool, AveragePool ve tam bağlı katman.
  - Giriş 18 öznitelik × 64 zaman adımı (6,4 s @ 10 Hz), çıkış 4 sınıf.
  - ~90 bin parametre, 0,36 MB.
- **Öznitelikler** (`src/ozellik.py`): eğitimde, testte ve kartta aynı kod çalışır.
  - GNSS ivmesi ile IMU'nun NED'e döndürülmüş ivmesi arasındaki fark ve bu farkın integralleri (hız ve konum çelişkisi).
  - GNSS konumunun türevi ile GNSS hızı arasındaki tutarlılık.
  - Barometrik ya da kestirilmiş irtifa ile GNSS irtifası arasındaki fark.
  - Alıcının kalite göstergeleri.
- **Model biçimi:** ONNX (opset 13), sabit girdi `[1, 18, 64, 1]`.
- **Model dosyaları:** [`model/oxiguard.onnx`](model/oxiguard.onnx) (repoda).
- **Görev türü:** Çok değişkenli zaman serisi sınıflandırma (spoofing tespiti ve türü).
- **Başarım metriği ve gerekçesi:** **Makro F1** (4 sınıf).
  - Neden F1: Yanlış alarm (temiz sinyali spoof sanıp GNSS'i boşuna kapatmak) da, kaçırma (spoofing'i görmeyip aracı kaybetmek) da maliyetlidir. F1 kesinlik ve duyarlılığı birlikte ölçer.
  - Neden makro ortalama: En zor sınıfın (yavaş sürükleme) başarımını gizlemez.
  - Ek olarak: ikili spoof F1'i, yanlış alarm oranı, doğruluk ve sınıf başına F1.
  - Canlı kullanımı en iyi anlatanlar akış değerlendirmesinden gelir: **saatte yanlış alarm**, **tespit oranı** ve **tespit gecikmesi**.
- **Eğitim verisi:** Tamamı ekibin kendi ürettiği veri, iki kaynaktan gelir.
  1. **Simülasyon:** oxipilot simülatöründe (`sim-runner`, 2 kg quad modeli) 300 rastgele görev uçuşu.
     - Uçuş parametreleri: 3–6 waypoint, 3–11 m/s seyir hızı, 8–40 m irtifa, 0–7 m/s rüzgâr, eve dönüş.
     - Her uçuş 1 kHz IMU, barometre, 10 Hz GNSS ve kestirici tutumu içeren tam bir log üretir.
  2. **Kart:** T3-GEM-O1'in kendi ICM-20948'inden, R5F'teki oxipilot üzerinden alınan 15 dakikalık kayıt (`kart_servisi.py --kayit`). Bu kayıt modele kartın gerçek sensör gürültüsünü ve ölçeğini öğretir.

  Veri şöyle hazırlanır:
  - Loglar 10 Hz'e indirgenir ve 6,4 s'lik pencerelere bölünür.
  - GNSS akışına saldırı rastgele büyüklük, yön ve başlangıç anıyla enjekte edilir (`training/saldiri.py`). Saldırıların ~%35'i 3B'dir.
  - Etiketler enjeksiyondan otomatik gelir.
  - Yanlış alarmı azaltmak için kalkış, iniş ve sert manevra pencereleri ağırlıklı örneklenir.
- **Test verisi:** `test-seti/` içinde 400 örnek (sınıf başına 100). Eğitimde hiç kullanılmayan iki kaynaktan gelir:
  - ayrı tohum aralığından (5000–5039) üretilmiş 40 simülasyon uçuşu,
  - ayrı bir 5 dakikalık kart kaydı.

  Dosyalar:
  - `ornekler/ornek_NNN.csv`: 64 satır × 21 sütun ham sensör penceresi; sütunlar ve birimler [`src/ozellik.py`](src/ozellik.py) başında.
  - `etiketler.csv`: `dosya_adi,sinif`.
  - `siniflar.txt`.
- **Eğitim süreci:** PC'de CPU ile PyTorch.
  - 30 tur, AdamW, OneCycle öğrenme oranı, etiket yumuşatma 0,05.
  - Eğitim ve doğrulama, uçuş bazında ayrılır (%85/%15); kart kaydı zamanda bölünür (%80/%20).
  - Betikler `training/` altında, sırasıyla: `senaryo_uret.py` → `ucuslari_topla.py` → `egit.py` → `test_seti_yaz.py` → `akis_degerlendir.py`.
- **Hızlandırıcıya derleme:**
  - Model yalnızca TIDL'in desteklediği katmanları kullanır: Conv, BatchNormalization (derlemede Conv'a katlanır), Relu, MaxPool, AveragePool, Gemm.
  - `src/cikarim.py`, `model/tidl/` altında TIDL artefaktları varsa `TIDLExecutionProvider` ile, yoksa A53 CPU ile çalışır.
  - Kullanılan sağlayıcı `sonuc.json`'a, panele ve OxiDeck'e giden mesajlara yazılır.
- **Hızlandırıcıda / CPU'da çalışan kısım:**

  | Kısım | Nerede |
  |---|---|
  | Sensör okuma, tutum ve hız kestirimi | R5F (oxipilot, Rust) |
  | Öznitelik çıkarımı (dördey dönüşümü, türev ve integraller) | A53 CPU (numpy) |
  | OxiGuard-CNN'in tüm katmanları (Conv/BN/ReLU/Pool/Gemm) | TIDL artefaktı varsa **C7x/MMA**, yoksa A53 CPU (ONNX Runtime) |
  | Softmax, karar katmanı, yanıt politikası | A53 CPU |

  Bu repodaki ölçümler **A53 CPU** üzerindedir, çünkü geliştirme kartımızda Edge AI paketi kurulu
  değildi. Model ~90 bin parametreyle CPU'da da 10 Hz'in gerektirdiği 100 ms'nin çok altında çalışır (yalnız model ~2,6 ms, öznitelik dahil 5,2 ms). TIDL
  artefaktları derlendiğinde aynı kod, değişiklik gerekmeden hızlandırıcıyı kullanır.
- **Hazır model kullanıldıysa:** Kullanılmadı; model sıfırdan eğitildi.

## Sonuçlar

Tüm sayılar, eğitimde hiç kullanılmamış verilerden alındı.

**Test seti** (`olcum/calistir.py` → `degerlendir.sh` → `sonuc.json`, T3-GEM-O1 üzerinde):

| Metrik | Değer |
|---|---|
| **Makro F1 (ana metrik)** | **0,980** |
| Doğruluk | 0,980 |
| İkili spoof F1 / kesinlik / duyarlılık | 0,988 / 0,997 / 0,980 |
| Yanlış alarm oranı (temiz örneklerde) | 0,010 |
| Sınıf başına F1 | temiz 0,966 · sıçrama 0,995 · sürükleme 0,964 · meaconing 0,995 |
| Uçtan uca gecikme (öznitelik + model), ort. / p95 | 5,2 ms / 5,4 ms |
| FPS (tek örnek, sırayla) | 192,6 |
| Sağlayıcı | `CPUExecutionProvider` (A53) |

Önceki teslimdeki model aynı türde test verisinde 0,927 makro-F1 alıyordu. Yeni modelde iki değişiklik
var: 300 uçuşla eğitildi ve eğitime kartın kendi sensör kaydı eklendi.

**Akış değerlendirmesi** (`training/akis_degerlendir.py`), gerçek kullanımı canlandırır:
- Saatlerce süren kesintisiz akışta, araya 15 s'lik rastgele saldırılar serpiştirilir.
- 10 Hz'de pencere pencere çıkarım yapılır ve karar katmanı uygulanır.

| | Simülasyon uçuşları (40 test uçuşu) | Kartın gerçek sensörü (ayrı kayıt) |
|---|---|---|
| Saldırı sayısı | 82 | 18 |
| **Tespit oranı** | **%100** (sürükleme, sıçrama, meaconing) | **%100** (sürükleme, sıçrama) |
| **Tespit gecikmesi** medyan / p90 | 0,7 s / 1,0 s | 0,9 s / 1,1 s |
| **Yanlış alarm** | 4,4 / saat (0,91 saat temiz akışta 4 alarm) | **0 / saat** |

Bu ölçümler, değişikliklerin etkisini de gösterir:
- Kart kaydı eğitime eklenmeden önce, kartın gerçek sensöründe saatte 34,7 yanlış alarm vardı; ekledikten sonra sıfıra indi.
- Alarm eşiği (EMA ≥ 0,85) test uçuşlarında değil, eğitimin doğrulama uçuşlarında seçildi.

**Kart üzerinde kanıt:** Çıkarımın yapıldığı makinenin adı, ONNX Runtime sağlayıcısı ve ölçülen çıkarım
süresi üç yerde görünür: kart servisinin kendi çıktısında, panelin üst şeridinde ve OxiDeck'e giden
mesajlarda.

```
OxiGuard kart servisi: panel http://<kart>:8090  sağlayıcı CPUExecutionProvider
t=  41.0s saldiri=suruklenme P(spoof)=0.99 alarm=EVET suruklenme  cikarim=2.6 ms [CPUExecutionProvider]
```

![OxiGuard paneli (kartın sunduğu sayfa)](docs/img/panel.png)
![OxiDeck: saldırı altında araç otomatik Altitude hold'a geçmiş, tek satır OxiGuard uyarısı](docs/img/oxideck.png)

## Demo videosu

[![Demo videosundan bir kare: solda OxiDeck, sağ üstte kartın paneli, sağ altta kartın SSH logu](docs/img/demo_kare.png)](docs/oxiguard_demo.mp4)

Video: [`docs/oxiguard_demo.mp4`](docs/oxiguard_demo.mp4) (90 s, kesintisiz ekran kaydı)

Videoda kart, oxipilot simülatöründe (SITL) üretilmiş gerçek bir uçuş kaydını oynatır
(`demo/ucus_sitl_5000.npy`: 216 s, 60 m irtifa). Bu kayıt masadaki IMU'nun yerine geçer; böylece
OxiDeck'te uçan bir araç görülür. Saldırı enjeksiyonu, model çıkarımı, karar ve yanıt **yine T3-GEM-O1
üzerinde** çalışır. Yanıt komutları da bu sim araca uygulanır, araç gerçekten AltHold'a geçer ya da iner.
OxiDeck'te gösterilen araç konumu, gerçek bir otopilot kestiricisi gibi GNSS hızıyla öngörülüp ölçümle
düzeltilir; ham GNSS'in ~0,7 m'lik ölçüm gürültüsü izde zikzak bırakmaz. Modele giden veri değişmez. Videonun altındaki bant her aşamayı Türkçe açıklar.

Ekranda üç pencere var:
- **Sol:** OxiDeck yer istasyonu. UDP ile karta bağlıdır; aracı, uçuş modunu ve OxiGuard uyarısını gösterir.
- **Sağ üst:** kartın kendi sunduğu OxiGuard paneli (`http://<kart>:8090`).
- **Sağ alt:** karta SSH ile bağlı terminal. Kartın çıkarım logu akar: `t3-gem-o1 · aarch64`, her saniye P(spoof) ve çıkarım süresi.

| Zaman | Olay | OxiDeck'te araç |
|---|---|---|
| 0–10 s | Temiz uçuş: P(spoof) eşiğin altında, GNSS güvenilir | Mission, görevde uçuyor |
| 10 s | Yavaş sürükleme saldırısı başlar | |
| 11 s | ~1 s'de tespit: alarm, GNSS karantinada (son güvenilir konum), `DO_SET_MODE → AltHold` | **Altitude hold**, MASTER WARNING |
| 28 s | Saldırı biter; konum yeniden tutarlı hale gelince alarm kalkar | |
| 36 s | Karantina kalkar | Gerçek konumuna geçer, Mission'a döner |
| 44 s | Yanıt politikası "karantina + iniş" yapılır | |
| 48 s | 3B saldırı: sahte tırmanma bileşenli sürükleme | |
| 49 s | Tespit, karantina, `Land` | **Land**, 3 m/s ile iner |
| 69 s | Araç yere iner, motorlar kapanır | **Disarmed** |

Aynı servis sim uçuşu olmadan da çalışır (`--ucus` verilmezse). O zaman veri masadaki kartın
ICM-20948'inden gelir ve komutlar R5F üzerindeki gerçek oxipilot'a gider. oxipilot, motorsuz ve silahsız
masa testinde komutu reddeder ve sebebini yazar ("araç silahsız: masa testi"). Bu ret, komutun otopilota
ulaştığını ve otopilotun yanıt verdiğini gösterir (bkz. yukarıdaki log).

## Bu yarışmadaki katkı

OxiGuard, ekibin T3-GEM-O1 için sıfırdan yazdığı iki açık kaynak projenin üzerinde durur. Bildiğimiz
kadarıyla ikisi de bu kart için **bir ilk**tir:

- **[embassy-k3](https://github.com/abcmakine/embassy-k3): TI K3 R5F çekirdekleri için Rust/Embassy desteği.** AM67A'nın Cortex-R5F çekirdeği, A53'te Linux çalışırken bare-metal Rust ile ve Linux `remoteproc` yönetiminde çalışır. Kartta test edilenler:
  - açılış, MPU ve önbellekler, zaman sürücüsü,
  - 1 kHz gerçek zamanlı döngü (≤ 14 µs gecikme),
  - RPMsg (gidiş-dönüş medyanı 45 µs),
  - McSPI, I2C, UART, EPWM, DShot, watchdog,
  - kart üstü ICM-20948 (1 kHz) ve LPS22DF sürücüleri.
- **[oxipilot](https://github.com/abcmakine/oxipilot): `no_std` Rust ile yazılmış otopilot.** Tek kontrol çekirdeği multirotor, sabit kanat, kara ve deniz araçlarını yönetir.
  - İçerdikleri: kestirici, uçuş modları, failsafe zinciri, geofence, MAVLink 2, log ve bit-birebir log tekrarı, kendi fizik simülatörü.
  - T3-GEM-O1'de MAIN R5F üzerinde uçuş kontrolcüsü olarak çalışır; A53 tarafı uçuş bilgisayarıdır.
- **[OxiDeck](https://github.com/abcmakine/oxideck):** oxipilot'un yer istasyonu (Tauri, MAVLink 2).

**Bu yarışma süresinde yapılanlar.** Yukarıdaki üç repo değiştirilmedi; OxiGuard onları yalnızca standart
MAVLink üzerinden kullanır.
- GNSS spoofing tespiti fikri ve saldırı modelleri (2B/3B sürükleme, sıçrama, meaconing).
- oxipilot simülatöründen veri üretim hattı ve kart üzerinde sensör kayıt modu.
- Öznitelik çıkarımı, OxiGuard-CNN'in tasarımı ve eğitimi.
- Kart servisi: R5F akışını okuma, kartta GNSS ve spoofer modeli, çıkarım, histerezisli karar, GNSS karantinası, otopilota komut.
- Web paneli ve OxiDeck entegrasyonu.
- Akış değerlendirmesi ve test seti.

## Kullanılan yapay zekâ araçları

Claude (Anthropic) kod yazımında, veri hattının ve arayüzün hazırlanmasında ve dokümantasyonda kullanıldı.

## Takım ve lisans

- **Takım:** BETA-AI
- **Takım Kaptanı:** Hysonmez
- **Üyeler:** Hysonmez, abcmakine
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Hazır model ve veri seti kullanılmadı.
  - Kütüphaneler: NumPy (BSD-3-Clause), ONNX Runtime (MIT). Yalnızca eğitimde: PyTorch (BSD-3-Clause), ONNX (Apache-2.0).
  - Veri üretimi: oxipilot (BSD-3-Clause).
