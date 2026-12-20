# KulakNöbet — kısa teknik rapor

Takım: ATI-GEM · Proje: KulakNöbet · Demo videosu: https://youtu.be/Ki8L0yUZsTA

Sürüm: 20 Aralık 2026 · Model `kn-20261219194702-s1234-a2` (2. aşama, `stage2b_01`) · Bu rapordaki bütün sayılar
ölçülmüştür; ölçülmeyenler "bekliyor" olarak işaretlidir. Doğruluk sayıları PC'de, INT8 için TI'nin TIDL host
emülasyonuyla alınmıştır; kartta (T3-GEM-O1) canlı ölçümler §4b'de. Demo mikrofonu: Hollyland Lark M2 (USB-C alıcı,
gürültü engelleme kapalı, sabit kazanç); model bu mikrofonu eğitimde duymadı.

## 1. Problem ve yaklaşım
Küçük dronelar için ucuz, kart üzerinde çalışan, internetsiz bir akustik erken uyarı sensörü. Tek bir USB mikrofon;
her 0,25 saniyede son 0,96 saniyelik ses penceresi "drone / arka plan" olarak sınıflandırılır; k-of-n + histerezis
alarm mantığı tekil hataları süzer. Ses yalnızca RAM'deki 4 saniyelik halka tamponda tutulur, diske yazılmaz.
Hedef: modelin belirli bir mikrofona bağlı olmaması (kendi kayıtlarımız iki farklı cihazla alındı).

## 2. Sistem
| Aşama | Nerede | Ayrıntı |
|---|---|---|
| Ses yakalama | CPU (A53) | ALSA `arecord`, 48 kHz mono 16 bit |
| Yeniden örnekleme + log-mel | CPU (NumPy) | 16 kHz, 25 ms pencere / 10 ms adım, 64 mel bandı → 96×64 |
| CNN | **C7x/MMA (TIDL INT8)** | tek alt grafik, 23/23 düğüm hızlandırıcıda |
| Softmax + alarm | CPU | `src/yumusatma.py`: ≥3/4 olasılık ≥ t_on → alarm; 4 ardışık < t_off → kapanır |

Model: 4 aşamalı düz CNN (32/64/128/256 kanal, Conv3×3-BN-ReLU ×2 + MaxPool), GlobalAveragePool, Gemm; ~1,17 M
parametre, ~0,31 GMAC. ONNX opset 13, statik giriş 1×1×96×64. Derleme: edgeai-tidl-tools 11_00_06_00, `SOC=am67a`,
INT8, 200 gerçek kalibrasyon penceresi. Derleme günlüğünden:

```
|          Core           |      No. of Nodes       |   Number of Subgraphs   |
-------------------------------------------------------------------------------
| C7x                     |                      23 |                       1 |
| CPU                     |                       0 |                       x |
-------------------------------------------------------------------------------
[derle] fed 200 calibration frames in 623.7 s
[derle] subgraphs=1 offloaded=23 total=23 header={'subgraph_0_tidl_net.bin': '20250429'} exit=0
```

## 3. Veri, etiketleme ve bölümleme
- **Kamuya açık:** ITU ARIS (CC BY 4.0), DJI Flip 16 kanallı veri seti (CC BY 4.0, kayıt başına 2 kanal), FSD50K'nın
  CC0/CC-BY, konuşma/müzik içermeyen zor negatifleri (yalnızca eğitim).
- **Kendi kayıtlarımız (18.12.2026, DJI Mini 5 Pro):** iki cihaz aynı anda — DJI kablosuz mikrofon (gürültü
  engelleme kapalı) ve iPhone 14 Pro (Sesli Notlar; salon-1 AAC, diğerleri ALAC kayıpsız). Boş kapalı salon
  (`icsalon`, 2 oturum, 37 dk) → yalnızca 2. aşama eğitimi + doğrulama; açık hava (`acikhava`, 15,6 dk) → yalnızca
  test. Etiketleme modelle yapılmadı: pervane harmonik tarağı (f0 ≈ 180–220 Hz) iki cihazda da görünmeli; konuşma
  (Silero VAD) ve belirsiz bölümler atıldı; her geçişin ±3 s çevresi atıldı; açık hava bantları kaydı alan kişi
  tarafından doğrulandı. Etiketli süre: salon drone 21,2 dk / arka plan 8,7 dk (cihaz başına), açık hava drone
  2,3 dk (DJI) / 1,3 dk (iPhone), arka plan 4,4 dk (cihaz başına).
- **Bölümleme:** kayıt/grup bazında; salon kayıtları 60 s'lik zaman bloklarına ayrıldı ve bir bloğun iki cihazdaki
  kopyası daima aynı bölümde (sızıntı yok). Eşik yalnızca doğrulama kümesinde belirlenir (yanlış pozitif bütçesi %2,
  her doğrulama kaynağı ayrı ayrı sağlamalı) ve test kümelerinde ayarlanmaz.
- **Eğitim:** 1. aşama `full_02` (yalnızca kamuya açık veri, kaynak dengeli). 2. aşama iki deneme, aynı veri:
  `stage2_02` (12 epok, lr 3e-4, yığının %55'i kendi verimiz, Freq-MixStyle p 0,6, sentetik cihaz tepkisi p 0,5) ve
  kurulu `stage2b_01` (en fazla 8 epok, lr 1e-4, yığının %67'si kamuya açık veri = tekrar; kendi mikrofon
  pencerelerinin %60'ı FSD50K / DJI Flip / ITU arka planlarına −10…+20 dB SNR ile karıştırılır; epok seçimi bütün
  doğrulama drone kaynaklarının ortalama duyarlılığıyla). Öznitelikler ve kart üzerindeki grafik değişmedi.

## 4. Sonuçlar
Jüri test seti `test-seti/` (490 pencere: ITU ARIS 190, DJI Flip 160, açık hava 140 = cihaz başına 35 drone + 35
arka plan; + 3 sürekli ITU klibi). Hücre: F1 / duyarlılık / YP (arka plan pencerelerinde yanlış pozitif).
`full_02` FP32 (t_on 0,659); `stage2_02` INT8 (t_on 0,590); `stage2b_01` INT8, kurulu (t_on 0,617).

| Kaynak | full_02 | stage2_02 | **stage2b_01** |
|---|---|---|---|
| ITU ARIS (yayımlanmış temel çalışmayla karşılaştırma) | 0,994 / 0,989 / %0 | 0,960 / 0,922 / %0 | **0,977 / 0,956 / %0** |
| DJI Flip | 0,795 / 0,800 / %21 | 0,735 / 0,763 / %31 | **0,750 / 0,713 / %19** |
| Açık hava, DJI mikrofon | 0,000 / 0 / %0 | 0,714 / 0,857 / %54 | **0,720 / 0,771 / %37** |
| Açık hava, iPhone | 0,000 / 0 / %0 | 0,683 / 0,800 / %54 | **0,758 / 0,714 / %17** |
| **Tümü (başlık)** | 0,746 / 0,637 / %7 | 0,800 / 0,842 / %25 | **0,832 / 0,813 / %14** |

Kurulu model: kesinlik 0,852, dengeli doğruluk 0,838, ROC AUC 0,917. Olay düzeyi (sürekli klipler): 3/3 tespit, 0
yanlış alarm, ortalama tespit gecikmesi 1,36 s. TIDL etkin, yapılandırma uyumlu. Uzak menzil dilimi (başlığa dahil
değil, cihaz başına 6 pencere, FP32): DJI 6/6, iPhone 1/6. Salon doğrulaması (iki cihaz): duyarlılık 1,00, YP %0.

**FP32 ↔ INT8:** derleme kapısı (ITU ARIS test bölümü, 501 pencere) F1 0,9782 / 0,9782 (fark 0,00 puan ≤ 2),
logit kosinüs 0,9994, karar uyumu %99,6 → geçti. Jüri setinde tüm set F1 FP32 0,835 / INT8 0,832.

**Sürekli açık hava ölçümü** (`training/etiket/akis_olcum.py`, FP32, gerçek alarm mantığı; ayar girdisi değil):
drone kapalı 6 dk'da kurulu model zamanın %53'ünde (DJI) / %41'inde (iPhone) alarmda (stage2_02: %67 / %63;
full_02: ≤ %3, ama uçuşlarda hiç alarm yok); uçuşlarda drone süresinin %69–100'ünde alarm.

## 4b. Kartta canlı test ve 3. aşama denemesi (20.12.2026)
**Kart (kurulu model, Lark M2, 7 dk, `src/canli.py`):** çıkarım tamamen `TIDLExecutionProvider` (C7x) üzerinde,
karar başına ~30 ms, 0 xrun. Gerçek DJI Mini 5 Pro uçuşu hemen algılandı (p 0,99–1,00); fan ve saç kurutmada alarm
yok; telefondan çalınan drone sesine tepki zayıf. **Gerçekten sessiz bir odada ilk 60 s'de zamanın ~%80'inde
yanlış alarm.**

**Oda oturumu (aynı gün, üç cihaz aynı anda: DJI, iPhone, Lark; drone yok, 17 dk):** sessiz oda (kart ve dizüstü
çalışırken), fan (1 m, 30–50 cm, 1,2 m), saç kurutma, dizüstü hoparlöründen sokak/yağmur/kuş sesi (yalnızca eğitim).
Cihazlar çapraz korelasyonla hizalandı (iPhone −5,94 s, Lark −11,79 s; kayma < 13 ppm); konuşma 5,7 s atıldı. Kurulu
model bu kayıtta sessiz odada üç cihazda da **%0** alarm verdi, fanda (%55–82) ve saç kurutmada (DJI %84, iPhone %72,
Lark %0) verdi: kartta görülenin tersi. Lark kaydında yalnızca bu cihazda görülen sabit tonlar (≈ 500/1000/1500/
2000 Hz) var; kartta görülen sessiz oda alarmının nedeni büyük olasılıkla kartın yakalama zinciri (giriş seviyesi
veya elektriksel gürültü), oda akustiği değil.

**Neden ve çözüm (kartta doğrulandı):** sessiz oda kartta `canli.py` ile aynı yakalama yolundan (`plughw`, 48 → 16
kHz) 60 s kaydedildi ve alarm çevrim dışı yeniden üretildi (~%70). Neden giriş seviyesi: Lark alıcısı kartta sessiz
odayı pencere başına ~−64 dBFS (medyan) verir, eğitim seviyelerinin çok altında; aynı kayıt +20 dB yükseltilince
alarm %6'ya iner. Canlı uygulamaya **enerji kapısı** eklendi (`--sessiz-esik`, varsayılan −60 dBFS; RMS'i altında
kalan pencere modele gitmez, p = 0): kartta kaydedilmiş sessiz odada alarmda geçen süre %66,8 → %2,0, kartta canlı
60 s sessiz odada 0 alarm; test setindeki drone pencerelerinin %2,1'i (yalnız DJI Flip) eşiğin altında kalır. Kapı
yalnızca `src/canli.py` ve `src/canli_ekran.py`'dedir; jüri değerlendirmesi (`src/degerlendir.py`) ve test seti
sonuçları değişmedi (kartta yeniden koşu: başarılı, F1 0,8316).

**Demo videosu (https://youtu.be/Ki8L0yUZsTA):** karta yalnızca klavye, fare, ekran, güç ve Lark M2 alıcısı bağlı; kartta Wi-Fi yok;
uygulama terminalden başlatıldı. Saç kurutma → alarm yok; telefondan (YouTube) çalınan drone sesi de denendi; gerçek
drone uçuşu → alarm; iniş → alarm kapanır.

**3. aşama (`stage3_01`, kurulmadı):** oda kaydı cihaz başına ayrı kaynak (`oda_dji/_iphone/_lark`; hoparlör bölümü
`oda_replay_*` yalnızca eğitim), `stage2b_01`'den aynı tarifle (yığının %68'i kamuya açık veri, lr 1e-4, 8 epok,
erken durdurma). Doğrulama her cihazda aynı anlar: sessiz oda 60 s, fan 1,2 m 80 s, saç kurutma 50 s (eğitimden
ayrı, bitişik bloklar). Eşik geniş doğrulamada: t_on 0,670 (DJI Flip belirledi). Sonuç (FP32; test: F1 /
duyarlılık / YP; oda: alarmda geçen süre DJI / iPhone / Lark):

| | stage2b_01 (kurulu) | stage3_01 |
|---|---|---|
| Test seti, tümü | 0,835 / 0,821 / %14 | 0,803 / 0,754 / %12 |
| Açık hava DJI / iPhone (F1) | 0,720 / 0,754 | 0,562 / 0,700 |
| Açık hava duyarlılığı (iki cihaz) | 0,757 | 0,557 |
| ITU ARIS / DJI Flip (F1) | 0,977 / 0,763 | 0,977 / 0,742 |
| Oda doğr.: sessiz / fan 1,2 m / saç kurutma | %0,0,0 / %82,14,73 / %81,0,0 | %0,0,0 / %0,0,0 / %0,0,0 |

Oda yanlış alarmları doğrulamada kayboldu, ama bu bloklar eğitimle aynı oturumdan ve aynı fandan (iyimser); tamamen
ayrı test setinde açık hava duyarlılığı 0,76 → 0,56 ve başlık F1 −3,2 puan. Önceden konmuş kurala göre (test
tablosunda anlamlı düşüş → kurma) `stage2b_01` kurulu kaldı. Tek yapılandırma denendi, test setine bakılarak hiçbir
şey ayarlanmadı.

## 5. Bulgular ve dürüst değerlendirme
- **Sıfır atış başarısızlığı.** Yalnızca kamuya açık veriyle eğitilen model (`full_02`) bizim drone'umuzu (DJI Mini
  5 Pro) iki mikrofonda da tanımadı: drone olasılığı 0,1–0,3; açık hava test pencerelerinde 70 drone penceresinden
  0'ı. Kazanç sorunu değil (+30 dB'de de aynı).
- **İlk 2. aşama (stage2_02): unutma + kısayol.** Açık hava duyarlılığı 0,83'e çıktı, ama ITU ARIS 0,994 → 0,960,
  DJI Flip YP %21 → %31 ve açık hava arka planında YP %54. Koddaki nedenler: yığının çoğu kendi verimizdi ve
  öğrenme oranı yüksekti (unutma); kendi mikrofon pencerelerimiz gerçek gürültüyle nadiren, çoğunlukla sessiz
  salonla karıştırılıyordu ("bizim mikrofon + sessiz değil = drone" kısayolu). Kaynak içi 50/50 denge ve geniş
  doğrulamada kaynak bazlı eşik zaten vardı; sorun bunlar değildi.
- **stage2b_01 (kurulu):** tekrar + düşük öğrenme oranı + kendi pencerelerimizi kamuya açık gürültüye karıştırma.
  Aynı veriyle açık hava YP %54 → %37 / %17, ITU ve DJI Flip kısmen geri geldi; açık hava duyarlılığı 0,83 → 0,74.
- **Hâlâ çözülmedi.** Açık havada drone yokken zamanın %41–53'ünde alarm: hedefin (%2) çok üstünde. Doğrulamada
  kendi mikrofonlarımızla açık hava arka planı yok, bu yüzden hata doğrulamada görünmüyor; eşik teste bakılarak
  değiştirilmedi, tek yapılandırma denendi.
- **Mekân kısayolu (önceki bulgu).** full_01'de DJI Flip arka planının %50'si yanlış pozitifti (pervane harmoniği
  olmayan trafik/rüzgâr); kaynak dengeli örnekleme ve kaynağa duyarlı eşikle full_02'de %15,5'e indi.
- **Açık hava testi kısa ve korelasyonlu.** Cihaz başına 35 drone + 35 arka plan penceresi; iki cihaz aynı oturumu
  kaydetti (pencereler farklı 0,96 s yuvalarından seçildi, yine de bağımsız değil) → geniş hata payı.

## 6. Sınırlılıklar
Tek drone modeli (DJI Mini 5 Pro); kendi eğitim verimiz yalnızca kapalı salonda (yankılı, yakın alan); açık hava
testi kısa (tek oturum); açık havada yüksek yanlış alarm; uzak menzil dilimi yalnızca 6 s; demo mikrofonuyla
(Lark M2) hiç drone kaydı yok; kartta sessiz odadaki yanlış alarm (çok düşük giriş seviyesi) enerji kapısıyla büyük ölçüde giderildi, kalıcı çözüm kartta kaydedilmiş sessiz oda negatifleri ve kazanç artırmasıyla yeniden eğitim (§4b). Hukuki not: kapalı
alandaki uçuşlar SHT-İHA 2026 Madde 2(2)(b) kapsamında yapılmıştır. Ocak finali için fikirler: açık hava drone
kapalı kayıtlarını (iki cihaz) eğitime eklemek, kayan ortalama / kepstral ortalama normalizasyonu (TIDL yeniden
doğrulamasıyla), kartın kendi yakalama zinciriyle (Lark alıcısı → ALSA) drone kapalı ve drone açık kayıtlar,
farklı mekânlarda; 3. aşamanın oda verisini bu kayıtlarla birlikte yeniden denemek.

## 7. Bekleyen ölçümler
Ölçüldü (kart, canlı): TIDL etkin, karar başına ~30 ms, 0 xrun. Bekliyor: pencere başına gecikmenin
öznitelik / model ayrımı ve p95–p99 (`training/kart_gecikme.py`), TIDL ve yalnız CPU karşılaştırması, kart ve PC
tahminlerinin aynılığı (`training/kart_kontrol.sh`).

## 8. Yeniden üretim
`training/` altındaki betikler: veri hazırlama, etiketleme (`etiket/`), eğitim (`egit.py`, Colab), derleme
(`derle.py`), FP32/INT8 kapısı (`tidl_karsilastir.py`), kurulum (`model_kur.py`), test seti (`test_seti_olustur.py
--own18`), kaynak bazlı test (`test_skorlari.py`), kart kapısı (`kart_kontrol.sh`, `kart_gecikme.py`). Canlı
uygulama: `src/canli.py`; demo ekranı: `src/canli_ekran.py`.
