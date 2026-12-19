# KulakNöbet — kısa teknik rapor

Sürüm: 19 Aralık 2026 (ara sürüm) · Model `kn-20261219125238-s1234-a2` (2. aşama, `stage2_02`) · Bu rapordaki bütün
sayılar ölçülmüştür; ölçülmeyenler "bekliyor" olarak işaretlidir. Kart (T3-GEM-O1) henüz elimizde olmadığından
doğruluk sayıları PC'de, INT8 için TI'nin TIDL host emülasyonuyla alınmıştır.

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
[derle] fed 200 calibration frames in 542.1 s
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
- **Eğitim:** 1. aşama `full_02` (yalnızca kamuya açık veri, kaynak dengeli), 2. aşama `stage2_02` (12 epok, kaynak
  ve cihaz dengeli örnekleme, Freq-MixStyle p 0,6, sentetik cihaz tepkisi artırması p 0,5). Öznitelikler ve kart
  üzerindeki grafik değişmedi.

## 4. Sonuçlar
Jüri test seti `test-seti/` (490 pencere: ITU ARIS 190, DJI Flip 160, açık hava 140 = cihaz başına 35 drone + 35
arka plan; + 3 sürekli ITU klibi). "Önce" = 1. aşama `full_02` (FP32, t_on 0,659), "sonra" = `stage2_02` (INT8,
TIDL emülasyonu, t_on 0,590). YP = arka plan pencerelerinde yanlış pozitif oranı.

| Kaynak | F1 önce → sonra | Duyarlılık önce → sonra | YP önce → sonra |
|---|---|---|---|
| ITU ARIS (yayımlanmış temel çalışmayla karşılaştırma) | 0,994 → 0,960 | 0,989 → 0,922 | %0 → %0 |
| DJI Flip | 0,795 → 0,735 | 0,800 → 0,763 | %21 → %31 |
| Açık hava, DJI mikrofon | 0,000 → 0,714 | 0 → 0,857 | %0 → %54 |
| Açık hava, iPhone | 0,000 → 0,683 | 0 → 0,800 | %0 → %54 |
| **Tümü (başlık)** | 0,746 → **0,800** | 0,637 → 0,842 | %7 → %25 |

Olay düzeyi (sürekli klipler): 3/3 tespit, 0 yanlış alarm, ortalama tespit gecikmesi 1,28 s. TIDL etkin,
yapılandırma uyumlu. Uzak menzil dilimi (başlığa dahil değil, cihaz başına 6 pencere): 2. aşama DJI 6/6, iPhone 0/6.
Salon doğrulaması (iki cihaz): duyarlılık 1,00, YP %0 → açık havada 0,80–0,86 / %54.

**FP32 ↔ INT8:** derleme kapısı (ITU ARIS test bölümü, 501 pencere) F1 0,9826 / 0,9797 (fark 0,30 puan ≤ 2),
logit kosinüs 0,9993, karar uyumu %99,6 → geçti. Jüri setinde kaynak başına F1 farkı ≤ 1,4 puan; açık hava arka
planında YP FP32 %46 / INT8 %54 (pencereler eşiğe yakın).

**Sürekli açık hava ölçümü** (`training/etiket/akis_olcum.py`, FP32, gerçek alarm mantığı; ayar girdisi değil):
drone kapalı 6 dk'da 2. aşama zamanın %63–67'sinde alarmda (saatte 180–210 alarm), uçuşlarda drone süresinin
%60–100'ünde alarm; 1. aşama uçuşlarda hiç alarm vermedi, drone kapalıyken ≤ %3.

## 5. Bulgular ve dürüst değerlendirme
- **Sıfır atış başarısızlığı.** Yalnızca kamuya açık veriyle eğitilen model (`full_02`) bizim drone'umuzu (DJI Mini
  5 Pro) iki mikrofonda da tanımadı: salon ve açık hava uçuşlarında drone olasılığı 0,1–0,3; açık hava test
  pencerelerinde 70 drone penceresinden 0'ı. Kazanç sorunu değil (+30 dB'de de aynı). 2. aşama bunu düzeltti
  (açık havada duyarlılık 0,77).
- **Ama açık havada yanlış alarm çok yüksek.** 2. aşama modeli, bilerek drone kapalı kaydedilen açık hava
  bölümünde (6 dk, iki cihaz) zamanın %63–67'sinde alarm durumunda (saatte 180–210 alarm; ölçüm, ayar girdisi
  değil). Olası neden: eğitimdeki tek kendi-mikrofon arka planı sessiz kapalı salondu; açık havanın rüzgâr/trafik
  sesleri bu mikrofonlarla hiç "arka plan" olarak görülmedi. Salon doğrulamasındaki %0 yanlış pozitif / %100
  duyarlılık aynı oturumların komşu bloklarından geldiği için genellemenin kanıtı değildir.
- **Kamuya açık kaynaklarda bedel.** ITU ARIS F1 0,994 → 0,960, DJI Flip 0,795 → 0,735 (FP32, test-seti).
- **Mekân kısayolu (önceki bulgu).** full_01'de DJI Flip arka planının %50'si yanlış pozitifti (pervane harmoniği
  olmayan trafik/rüzgâr); kaynak dengeli örnekleme ve kaynağa duyarlı eşikle full_02'de %15,5'e indi.
- **Açık hava testi kısa ve korelasyonlu.** Cihaz başına 35 drone + 35 arka plan penceresi; iki cihaz aynı oturumu
  kaydetti (pencereler farklı 0,96 s yuvalarından seçildi, yine de bağımsız değil) → geniş hata payı.

## 6. Sınırlılıklar
Tek drone modeli (DJI Mini 5 Pro); kendi eğitim verimiz yalnızca kapalı salonda (yankılı, yakın alan); açık hava
testi kısa (tek oturum); açık havada yüksek yanlış alarm; uzak menzil dilimi yalnızca 6 s. Hukuki not: kapalı
alandaki uçuşlar SHT-İHA 2026 Madde 2(2)(b) kapsamında yapılmıştır. Ocak finali için fikirler: açık hava drone
kapalı kayıtlarını (iki cihaz) eğitime eklemek, kayan ortalama / kepstral ortalama normalizasyonu (TIDL yeniden
doğrulamasıyla).

## 7. Bekleyen ölçümler
Kart üzerinde: pencere başına gecikme (öznitelik / model / uçtan uca, ortalama-p95-p99), TIDL ve yalnız CPU
karşılaştırması, `olcum/calistir.py` süresi, kart ve PC tahminlerinin aynılığı (`training/kart_kontrol.sh`), DJI
alıcısıyla canlı demo.

## 8. Yeniden üretim
`training/` altındaki betikler: veri hazırlama, etiketleme (`etiket/`), eğitim (`egit.py`, Colab), derleme
(`derle.py`), FP32/INT8 kapısı (`tidl_karsilastir.py`), kurulum (`model_kur.py`), test seti (`test_seti_olustur.py
--own18`), kaynak bazlı test (`test_skorlari.py`), kart kapısı (`kart_kontrol.sh`, `kart_gecikme.py`). Canlı
uygulama: `src/canli.py`.
