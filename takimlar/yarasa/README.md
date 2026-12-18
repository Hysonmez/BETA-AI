# Yarasa — Akustik İHA Tespiti

Tek INMP441 I2S mikrofonla T3 Gemstone O1 üzerinde çalışan, havadaki aracı sesinden
sınıflandıran ve çıkarımı tamamen kart üzerinde yapan uçtan uca bir sistem. Teslim
edilen model, dört çıktılı **Faz3 CNN**'dir (241.124 parametre); jüri değerlendirmesi
`degerlendir.sh` ile `test-seti/` üzerinde dosya tabanlıdır.

## Problem ve kullanım senaryosu

Kamera gece, sis, toz ve doğrudan güneş ışığında güvenilirliğini kaybeder; ayrıca
havadaki bir aracı uzaktan ayırt etmek büyük bir optik gerektirir. Ses ise hava
aracının pervanesinden ve motorundan gelir, görüş hattı olmasa da yayılır. Bu proje
kartın 40-pin başlığına bağlı INMP441 I2S mikrofonla sesi yakalar, log-mel
özniteliklerini Faz3 CNN'e verir ve sonucu T3 Gemstone O1 üzerinde üretir. Çıktı
dört sınıftan biri (`arka-plan`, `drone`, `helikopter`, `ucak`) ve bir güven
değeridir. Uygulama internetsiz çalışır; ses kart dışına çıkmaz.

Dört INMP441'lik 180 mm dizi ve azimut kestirimi bu teslimde etkin değildir;
`src/dizi.py` ve dört kanal overlay'i yol haritası olarak repoda durur. Jüri
değerlendirmesi dosya tabanlı olduğu için mikrofon gerektirmez; canlı demo tek
mikrofonla yapılır.

## Donanım düzeneği

Teslim edilen kurulum tek INMP441 modülüyle çalışır: VDD 3V3, GND, SCK HAT 12
(MCASP0_ACLKX), WS HAT 35 (MCASP0_AFSX), SD HAT 38 (AXR0). Modülün L/R pini
seçilen slottur (GND = sol, 3V3 = sağ). Dört modüllü tasarım aynı BCLK/WS saatini
paylaşır; ikinci veri hattı HAT 40 (AXR1) üzerinden gelir.

![Gerçek düzenek: T3 Gemstone O1 ve 40-pin başlığa kablolanan INMP441](docs/duzenek.jpg)

![Dört mikrofonlu dizi tasarımı ve 40-pin bağlantısı](docs/duzenek.svg)

Kartın stok imajında ses kartı yoktur: `mcasp0` UART1'e mux'lu ve `/boot/overlays`
içinde PCM overlay'i yoktur. Bu nedenle `kurulum/` altındaki device-tree overlay'i
ve `mcasp_poke` çekirdek modülü kullanılır. Kartta ölçülen çalışan yapılandırma:

| Öğe | Değer |
|---|---|
| Slot genişliği | 32 bit (frame başına 64 BCLK) |
| Yakalama biçimi | `S24_LE`, 16 kHz, tek mikrofon (2 kanal) |
| Saat | 19.2 MHz AUXCLK / 19 ≈ 1.0105 MHz BCLK ≈ 15.789 kHz |
| AFIFO | kapalı (`rx-num-evt = 0`) |
| Açılış | ilk 0.5–1 s atılır |

Dört kanal overlay'i (`kurulum/k3-am67a-t3-gem-o1-yarasa-inmp441-dort.dtso`) kartta
`CHANNELS: [1 4]` ile denendi; fiziksel dört modül, kanal senkron testi ve azimut
kalibrasyonu yol haritasındadır. Bağlantı, overlay kurulumu ve ölçüm ayrıntıları
[`kurulum/README.md`](kurulum/README.md) ve
[`docs/mikrofon-bring-up.md`](docs/mikrofon-bring-up.md) içindedir.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai`
11.0. `requirements.txt` ve `apt.txt` bilerek boştur: numpy ve TIDL'li onnxruntime
referans imajda hazırdır; pip ile onnxruntime kurmak TIDL sürümünü gölgeler. Model
ve TIDL artefaktları repoda (`model/`) olduğundan ayrı indirme gerekmez.

```bash
# Kurulum ve değerlendirme (repo kökünde, kart üzerinde)
sudo python3 olcum/calistir.py --takim yarasa
```

Değerlendirme sonuçları `sonuclar/<tarih-saat>/` altına yazılır. Jüri değerlendirmesi
bu betikle dosya tabanlı yapılır; canlı mikrofon gerekmez.

Canlı demo (tek INMP441, TIDL):

```bash
sudo su
source /opt/t3-edgeai-env
cd takimlar/yarasa
rm -f /tmp/yarasa.fifo && mkfifo /tmp/yarasa.fifo
arecord -q -D hw:0,0 -t raw -f S24_LE -r 16000 -c 2 - > /tmp/yarasa.fifo &
python3 -u src/canli.py --model model/model.onnx --kanal 2 --gercek-sr 15789 --fifo /tmp/yarasa.fifo
```

`--gercek-sr 15789`, kartın ölçülen gerçek örnekleme oranıdır (nominal 16 kHz değil).
TIDL oturumu açılırken ~20 s bekleme normaldir. Durdurmak için `Ctrl-C`, ardından
`sudo pkill -x arecord` ve `rm -f /tmp/yarasa.fifo`. Canlı hat, `kurulum/README.md`
izlenerek kurulan overlay ve `mcasp_poke` modülüne ihtiyaç duyar; jüri
değerlendirmesi için bu kurulum gerekmez. CPU yedeği:
`YARASA_CPU=1 python3 -u src/canli.py --model model/model.onnx --kanal 2 --gercek-sr 15789`.

## Model

- **Mimari:** Faz3 CNN — dört konvolüsyon bloğu (32/64/128/128, 3×3, BatchNorm, ReLU,
  2×2 max-pool), global ortalama havuzu ve 4 çıkışlı tam bağlı katman; **241.124
  parametre**. Girdi 64×128 log-mel: 16 kHz, 1.5 s pencere, 25 ms pencere / 10 ms hop.
- **Model biçimi:** ONNX, opset 17 / IR 8; girdi `girdi: 1×1×64×128`, çıktı
  `skor: 1×4` logit (softmax modelde yoktur, CPU'da hesaplanır). ONNX 966.182 B;
  TIDL artefaktları (`model/artifacts/`) toplam 1.752.965 B.
- **Model dosyaları:** [`model/`](model/) altında `model.onnx`, `siniflar.txt`,
  `artifacts/`, `egitim_raporu.json`. Repo dışında indirme gerekmez.
- **Görev türü:** Dört sınıflı ses sınıflandırması (`arka-plan`, `drone`,
  `helikopter`, `ucak`). Çıkarımda 3 s'lik klip, 1.5 s'lik dört pencereye bölünür
  (0.5 s hop) ve olasılıklar ortalanır.
- **Başarım metriği ve gerekçesi:** Makro-F1. Sınıflar dengesizdir (eğitimde
  helikopter ve uçak azınlıktır); doğruluk azınlık sınıflarındaki hataları gizler,
  makro-F1 her sınıfa eşit ağırlık verir. Ek olarak doğruluk, sınıf başına F1 ve
  arka-plan yanlış alarm oranı raporlanır.
- **Eğitim verisi:** RW-DAD (CC BY 4.0; 8 kanallı saha kayıtlarından tek kanal),
  DroneDetectionThesis (CC0), ESC-50 (CC BY-NC 3.0; yalnız eğitim), AeroSonic
  YPAD-0523 (CC BY-NC 4.0; yalnız eğitim; piston/turboprop uçak), MUSAN (CC BY 4.0;
  konuşma negatifleri), UrbanSound8K (CC BY-NC 4.0; yalnız eğitim; temiz çevresel
  sınıflar) ve FSD50K (CC BY 4.0 / klip bazlı lisans; sabit kanat uçak). Eğitimde
  **20.248 pencere**, doğrulamada **3.639 pencere** kullanıldı; aynı kaynaktan gelen
  pencereler iki tarafa bölünmez (`training/egit.py`). Ham veri lisanslar nedeniyle
  repoda değildir. Etiketler kaynak setlerin hazır sınıflarından eşlendi: drone
  kayıtları `drone`, helikopter kayıtları `helikopter`, ESC-50 `airplane` ve
  AeroSonic piston/turboprop kayıtları `ucak`, konuşma/çevresel/sessizlik kayıtları
  `arka-plan`; aynı kayıttan gelen pencereler `egit.py` içinde aynı grupta tutulur.
- **Test verisi:** [`test-seti/`](test-seti/) altında **54 held-out klip** (38
  drone, 8 helikopter, 8 arka-plan); RW-DAD ve DroneDetectionThesis kayıtlarından
  ayrılmıştır, eğitimde kullanılmaz. 3 s, 16 kHz mono 16-bit PCM; etiketler
  `etiketler.csv`, kaynak ve lisanslar `kaynaklar.csv` içindedir. Test setinde
  `ucak` sınıfı yoktur; bu nedenle raporlanan makro-F1 üç sınıf üzerindendir.
- **Eğitim süreci:** PyTorch ile sıfırdan eğitim, 27 epoch; en iyi doğrulama
  makro-F1 **0.8354** (epoch 15), doğrulama doğruluğu **0.8893** (iş istasyonu,
  RTX 4050 / CUDA). Veri artırmaları (kazanç, uzaklık için yüksek mel bantlarının
  zayıflatılması, arka plan karıştırma, SpecAugment, ±%2 frekans bükme) ve sınıf
  ağırlıkları `training/egit.py` içindedir. Ayrıntılar `model/egitim_raporu.json`
  ve [`training/README.md`](training/README.md) dosyalarındadır.
- **Hızlandırıcıya derleme:** edgeai-tidl-tools **11_00_06_00**, `SOC=am67a`,
  8-bit; 48 kalibrasyon karesi. Tek alt grafik, **15/15 düğüm** C7x/MMA'da
  (`model/artifacts/allowedNode.txt`); derleme ~30.7 s. Ayrıntılar
  [`docs/tidl-derleme.md`](docs/tidl-derleme.md) içindedir.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Konvolüsyon, BatchNorm, ReLU, havuzlama,
  global ortalama havuzu ve Gemm katmanlarının tamamı C7x/MMA alt grafiğindedir;
  softmax ve sınıf seçimi CPU'da (A53) yapılır. Çıkarım tamamen T3 Gemstone O1
  üzerindedir; harici hızlandırıcı, uzak sunucu veya bulut kullanılmaz.
- **Hazır model kullanıldı mı:** Hayır; model bu proje için sıfırdan eğitildi.

## Sonuçlar

`olcum/calistir.py --takim yarasa` ile 18 Aralık 2026'da T3 Gemstone O1 üzerinde
(T3 Gemstone OS Minimal v2026.1, EdgeAI 11.0) ölçülen sonuçlar (`durum=basarili`):

| | Değer |
|---|---|
| Makro-F1 (54 klip, 3 sınıf) | **0.9145** |
| Doğruluk | **0.9444** (51/54) |
| Sınıf F1: drone / helikopter / arka-plan | 0.9867 / 0.9333 / 0.8235 |
| Yanlış alarm oranı (arka-plan) | 0.1250 (1/8) |
| FPS (TIDL) | **20.69–20.84** |
| Gecikme ortalama / p95 (ms) | **48.0–48.3 / 48.6–53.5** |
| `tidl_aktif` | **1** |

Aynı set ve aynı `degerlendir.py` ile kart CPU'sunda (`YARASA_CPU=1`): 2.97 klip/s,
ortalama 336.96 ms, p95 413.43 ms, makro-F1 0.9145. TIDL hızlandırıcısı yaklaşık
**7.0×** hız kazancı sağlar; doğruluk ve F1 aynıdır.

FPS ve gecikme 18 Aralık'taki üç kart koşusunun aralığıdır; makro-F1, doğruluk ve
sınıf F1'leri üç koşuda da aynıdır.

Test seti eğitimden ayrılmıştır; ancak model seçimi sırasında da kullanıldığı için
bu sayı bağımsız bir genelleme tahmini değil, bu 54 klipte ölçülen değerdir. Set
küçüktür ve `ucak` sınıfı içermez; uçak davranışı için yeterli bağımsız ölçüm yoktur.

**Neden Faz3 CNN?** Faz3 CNN, saha/demo deneyimiyle birlikte canlı konuşma ve gürültü
kayıtlarındaki yanlış alarm davranışına göre seçildi. İç doğrulamada (resmî metrik
değil, 7 negatif kayıt) varsayılan 7 pencere oylamasıyla 1.295 karar penceresinde
arka-plan dışı karar üretmedi; bu kayıtlar repoda yoktur.

## Demo videosu

Demo videosu: https://www.youtube.com/shorts/hgweNcUsDA8

Demo kaydı T3 Gemstone O1 üzerinde tek INMP441 ile yapıldı.

## Bu yarışmadaki katkı

Proje bu yarışma için sıfırdan geliştirilmiştir. Kapsam: T3 Gemstone O1'in stok
imajında bulunmayan I2S ses yolunun device-tree overlay'i ve `mcasp_poke` çekirdek
modülüyle açılması; 32-bit slot/S24_LE yapılandırmasının ölçülmesi; Faz3 CNN'in
eğitimi; 8-bit TIDL derlemesi; dosya tabanlı değerlendirme ve canlı yakalama
uygulaması; dört mikrofonlu dizi ve azimut kestirimi için tasarım ve kod
(`kurulum/...-dort.dtso`, `src/dizi.py`). Ekip, önceki Avcı Drone yarışmasından saha
deneyimi getirdi; saha testleri ve demo tek INMP441 ile yapıldı.

## Kullanılan yapay zekâ araçları

Kod, ölçüm betikleri ve dokümantasyon için DeepSeek Harness kod ajanı kullanıldı.
Donanım bağlantısı, mikrofon bring-up'ı, dinleme doğrulamaları, saha kararları ve
model eğitimi takım tarafından yürütüldü; metindeki sayılar kartta veya iş
istasyonunda ölçüldü. Hazır model kullanılmadı.

## Takım ve lisans

- **Takım:** yarasa
- **Takım Kaptanı:** [st4inl3s5](https://github.com/st4inl3s5)
- **Üyeler:** [Ozan-Alcanoglu](https://github.com/Ozan-Alcanoglu),
  [eray-cirit](https://github.com/eray-cirit), Yasemin Olgun
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir;
  [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - RW-DAD (Fraunhofer IDMT, Zenodo 17525811) — **CC BY 4.0**; drone; eğitim ve
    `test-seti/` (held-out).
  - DroneDetectionThesis — **CC0**; drone / helikopter / arka-plan; eğitim ve
    `test-seti/` (held-out).
  - ESC-50 — **CC BY-NC 3.0**; helikopter, uçak, arka-plan; yalnız eğitim.
  - AeroSonic YPAD-0523 — **CC BY-NC 4.0**; pistonlu/turboprop uçak; yalnız eğitim.
  - MUSAN (OpenSLR 17) — **CC BY 4.0**; konuşma negatifleri; yalnız eğitim.
  - UrbanSound8K (NYU MARL) — **CC BY-NC 4.0**; temiz çevresel sınıflar
    (`children_playing`, `dog_bark`, `street_music`, `siren`, `car_horn`,
    `air_conditioner`); yalnız eğitim.
  - FSD50K (Zenodo 4060432) — **CC BY 4.0 / klip bazlı lisans**; sabit kanat uçak;
    yalnız eğitim.
  - `poltechmil/drone-audio` — lisansı belirtilmemiş; yalnız iç doğrulama, repoda ve
    `test-seti/` içinde dağıtılmaz.
  - Python paketleri: numpy (BSD-3-Clause), onnxruntime (MIT; referans imajdaki
    TIDL'li sürüm), PyTorch (BSD-3-Clause; yalnız eğitim).
