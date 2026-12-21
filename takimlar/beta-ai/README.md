# OxiGuard: T3-GEM-O1 üzerinde GNSS spoofing tespiti

IMU, barometre ve GNSS verisini birlikte okuyan küçük bir evrişimli sinir ağı, sahte GNSS sinyallerini (spoofing) kart üzerinde, gerçek zamanlı olarak tespit eder ve saldırının türünü söyler.

## Problem ve kullanım senaryosu

İHA'lar konumlarını büyük ölçüde GNSS'e (GPS) dayandırır. Spoofing saldırısında saldırgan gerçek uydulardan daha güçlü sahte sinyal yayınlar ve aracın kendini başka bir yerde sanmasını sağlar. Tehlikeli olan, iyi bir spoofer'ın konumu ve hızı **kendi içinde tutarlı** biçimde, yavaşça kaydırmasıdır: alıcının kalite göstergeleri (uydu sayısı, doğruluk) bu sırada bozulmaz, hatta iyileşir.

OxiGuard bunu araç üzerindeki bağımsız sensörlerle yakalar. Sahte sinyal konumu kaydırabilir ama aracın gerçekte yaşadığı ivmeyi değiştiremez: IMU'nun ölçtüğü ivme ve barometrenin ölçtüğü irtifa, GNSS'in anlattığı hareketle çelişir. Model son 6,4 saniyelik pencerede bu çelişkiyi arar ve dört sınıftan birini seçer:

| Sınıf | Saldırı |
|---|---|
| `temiz` | Saldırı yok (alıcı gürültüsü ve çok yollu yansıma dahil) |
| `sicrama` | Ani konum ya da hız sıçraması (kaba spoofer, sinyalin ele geçirildiği an) |
| `suruklenme` | Yavaş sürükleme (drag-off): konum ve hız tutarlı biçimde, sabit sahte ivmeyle kaydırılır |
| `gecikme` | Meaconing / kayıt-tekrar: GNSS, gerçek hareketin 0,5–2,5 s gecikmiş kopyasıdır |

**Neden uçta?** Spoofing, haberleşmenin de karıştırıldığı ortamlarda yapılır. Karar yer istasyonuna ya da buluta gidip gelmeden, araç üzerinde ve milisaniyeler içinde verilmelidir ki uçuş kontrolcüsü GNSS'i hemen devreden çıkarıp IMU ve barometreyle devam edebilsin.

Proje, ekibin açık kaynak otopilot projesi [oxipilot](https://github.com/abcmakine/oxipilot)'un bir eklentisidir. oxipilot, T3-GEM-O1'de R5F çekirdeğinde embassy-k3 ile gerçek zamanlı uçuş kontrolcüsü olarak çalışır ve A53 çekirdeklerindeki Linux'la RPMsg üzerinden konuşur. OxiGuard A53 tarafında, uçuş kontrolcüsünün yanında çalışır.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A), Ethernet ile yer istasyonu PC'sine bağlı.
- **Kart üstü sensörler (oxipilot uçuş kontrolcüsü):** ICM-20948 IMU (MCU_MCSPI0, 1 kHz) ve LPS22DF barometre (MCU_MCSPI0, 25 Hz), R5F çekirdeğinde embassy-k3 sürücüleriyle okunur.
- **GNSS:** UART üzerinden u-blox uyumlu alıcı (oxipilot GNSS sürücüsü).
- **Demo ve test verisi:** oxipilot simülatörü (`sim-runner`). Simülatör aynı sensör akışını (IMU 1 kHz, baro, GNSS 10 Hz) üretir. PC'deki arayüz uçuşu gerçek zamanlı (10 Hz) olarak Ethernet üzerinden karta akıtır ve GNSS akışına canlı saldırı enjekte eder. Çıkarımın tamamı kartta yapılır.

```
 PC (yer istasyonu)                                T3-GEM-O1
 ┌───────────────────────────┐  UDP/Ethernet  ┌──────────────────────────────────┐
 │ oxipilot sim-runner uçuşu │ ─────────────▶ │ src/canli.py                     │
 │ + saldırı enjeksiyonu     │  10 Hz sensör  │  öznitelik çıkarımı (A53, numpy) │
 │ demo/arayuz.py (web)      │ ◀───────────── │  OxiGuard-CNN (ONNX Runtime)     │
 └───────────────────────────┘ karar+olasılık └──────────────────────────────────┘
```

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (onnxruntime ve numpy referans ortamla gelir; requirements.txt'de ek paket yok)
sudo apt update && sudo apt install t3-gem-o1-edgeai git
git clone https://github.com/Hysonmez/BETA-AI.git && cd BETA-AI

# Uygulamayı çalıştırma (kartta canlı çıkarım servisi, UDP 15000)
sudo su
source /opt/t3-edgeai-env
python3 takimlar/beta-ai/src/canli.py --port 15000

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim beta-ai
```

Adım adım tam kurulum (kart, PC arayüzü, simülatör, modeli yeniden eğitme): **[docs/KURULUM.md](docs/KURULUM.md)**.

## Model

- **Mimari:** OxiGuard-CNN: zaman ekseninde 1B evrişim (TIDL dostu 2B evrişim, çekirdek k×1); 6 evrişim bloğu (Conv-BN-ReLU), 3 MaxPool, AveragePool, tam bağlı katman. Giriş 18 öznitelik × 64 zaman adımı (6,4 s @ 10 Hz), çıkış 4 sınıf. ~90 bin parametre, 0,36 MB.
- **Model biçimi:** ONNX (opset 13)
- **Model dosyaları:** [`model/oxiguard.onnx`](model/oxiguard.onnx) (repoda)
- **Görev türü:** Çok değişkenli zaman serisi sınıflandırma (spoofing tespiti ve türü)
- **Başarım metriği ve gerekçesi:** **Makro F1** (4 sınıf). Yanlış alarm (temiz sinyali spoof sanıp GNSS'i boşuna kapatmak) ile kaçırma (spoofing'i görmeyip aracı kaybetmek) ikisi de maliyetlidir; F1 kesinlik ve duyarlılığı birlikte ölçer, makro ortalama en zor sınıfın (yavaş sürükleme) başarımını gizlemez. Ek olarak ikili spoof F1'i, yanlış alarm oranı, doğruluk ve sınıf başına F1 raporlanır.
- **Eğitim verisi:** Ekibin kendi ürettiği veri. oxipilot simülatöründe (`sim-runner`, 2 kg quad modeli) 140 rastgele görev uçuşu: 3–6 rastgele waypoint, 3–11 m/s seyir hızı, 8–40 m irtifa, 0–7 m/s rüzgâr, eve dönüş. Her uçuş 1 kHz IMU, 25 Hz barometre, 10 Hz GNSS ve kestirici tutumu içeren giriş-tam bir log üretir. Loglar 10 Hz'e indirgenir, 6,4 s'lik pencerelere bölünür ve GNSS akışına üç tür saldırı rastgele büyüklük ve başlangıç anıyla enjekte edilir (`training/saldiri.py`). Etiketler enjeksiyondan otomatik gelir. 24 000 pencere; uçuşların %85'i eğitim, %15'i doğrulama (uçuş bazında ayrım).
- **Test verisi:** `test-seti/` içinde 400 örnek (sınıf başına 100). Eğitimde hiç kullanılmayan, ayrı tohum aralığından (5000–5039) üretilmiş 40 ayrı uçuştan alınmıştır. Biçim: `ornekler/ornek_NNN.csv` (64 satır × 21 sütun ham sensör penceresi; sütunlar ve birimler [`src/ozellik.py`](src/ozellik.py) başında), `etiketler.csv` (`dosya_adi,sinif`), `siniflar.txt`.
- **Eğitim süreci:** PC'de CPU ile PyTorch, 10 tur, AdamW, OneCycle öğrenme oranı, etiket yumuşatma 0,05. Doğrulama makro-F1: 0,927. Betikler `training/` altında: `senaryo_uret.py` → `ucuslari_topla.py` → `egit.py` → `test_seti_yaz.py`.
- **Hızlandırıcıya derleme:** Model yalnızca TIDL'in desteklediği katmanları (Conv, BatchNormalization, Relu, MaxPool, AveragePool, Gemm) kullanacak biçimde tasarlandı. `src/cikarim.py`, `model/tidl/` altında TIDL artefaktları varsa `TIDLExecutionProvider` ile, yoksa CPU ile çalışır; kullanılan sağlayıcı `sonuc.json`'a yazılır.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Öznitelik çıkarımı (dördey dönüşümü, integraller) A53 CPU'da numpy ile yapılır. CNN'in tüm katmanları TIDL'e uygundur; bu teslimdeki ölçümler CPU (A53, ONNX Runtime) üzerindedir, TIDL derlemesi bir sonraki adımdır.
- **Hazır model kullanıldıysa:** Kullanılmadı; model sıfırdan eğitildi.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar (`sonuc.json`) kartta ölçülüp buraya eklenecek.

| | Değer |
|---|---|
| Makro F1 (doğrulama) | 0,927 |
| FPS | canlı akışta her 10 Hz örnekte bir çıkarım |
| Gecikme ortalama (ms) | ~2,6 (A53, CPU, canlı demoda kartta ölçülen) |

## Demo videosu

Videoda solda OxiGuard arayüzü (oxipilot simülasyon uçuşu, gerçek yol ve GNSS'in bildirdiği yol, kartın canlı kararları), sağda karta SSH ile bağlı konsolda kartın kendi çıkarım logu görünür. Uçuş sırasında sırasıyla yavaş sürükleme, konum sıçraması ve meaconing saldırıları enjekte edilir.

Video: [`docs/oxiguard_demo.mp4`](docs/oxiguard_demo.mp4)

## Bu yarışmadaki katkı

Proje, ekibin önceki açık kaynak çalışmaları oxipilot (no_std Rust otopilot) ve embassy-k3 (T3-GEM-O1'in R5F çekirdekleri için Embassy desteği) üzerine kurulmuştur. Bu yarışma süresinde yapılanlar: GNSS spoofing tespiti fikri ve saldırı modelleri, oxipilot simülatöründen veri üretim hattı, öznitelik çıkarımı, OxiGuard-CNN'in tasarımı ve eğitimi, kart üzerinde canlı çıkarım servisi, yer istasyonu arayüzü ve değerlendirme betikleri.

## Kullanılan yapay zekâ araçları

Claude (Anthropic) kod yazımında, veri hattının ve arayüzün hazırlanmasında ve dokümantasyonda kullanıldı.

## Takım ve lisans

- **Takım:** BETA-AI
- **Takım Kaptanı:** Hysonmez
- **Üyeler:** Hysonmez, abcmakine
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** Hazır model ve veri seti kullanılmadı. Kütüphaneler: NumPy (BSD-3-Clause), ONNX Runtime (MIT), PyTorch (BSD-3-Clause, yalnızca eğitimde), ONNX (Apache-2.0, yalnızca eğitimde). Veri üretimi: oxipilot (BSD-3-Clause).
