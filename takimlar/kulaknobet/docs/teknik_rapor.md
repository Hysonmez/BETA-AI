# KulakNöbet — kısa teknik rapor

Sürüm: 17 Aralık 2026 · Model `kn-20261216203751-s1234-a1` · Bu rapordaki bütün sayılar ölçülmüştür; ölçülmeyenler
"bekliyor" olarak işaretlidir. Kart (T3-GEM-O1) henüz elimizde olmadığından doğruluk sayıları PC'de, INT8 için TI'nin
TIDL host emülasyonuyla alınmıştır.

## 1. Problem ve yaklaşım
Küçük dronelar için ucuz, kart üzerinde çalışan, internetsiz bir akustik erken uyarı sensörü. Tek bir USB mikrofon;
her 0,25 saniyede son 0,96 saniyelik ses penceresi "drone / arka plan" olarak sınıflandırılır; k-of-n + histerezis
alarm mantığı tekil hataları süzer. Ses yalnızca RAM'deki 4 saniyelik halka tamponda tutulur, diske yazılmaz.

## 2. Sistem
| Aşama | Nerede | Ayrıntı |
|---|---|---|
| Ses yakalama | CPU (A53) | ALSA `arecord`, 48 kHz mono 16 bit |
| Yeniden örnekleme + log-mel | CPU (NumPy) | 16 kHz, 25 ms pencere / 10 ms adım, 64 mel bandı → 96×64 |
| CNN | **C7x/MMA (TIDL INT8)** | tek alt grafik, 23/23 düğüm hızlandırıcıda |
| Softmax + alarm | CPU | `src/yumusatma.py`: ≥3/4 olasılık ≥ t_on → alarm; 4 ardışık < t_off → kapanır |

Model: 4 aşamalı düz CNN (32/64/128/256 kanal, Conv3×3-BN-ReLU ×2 + MaxPool), GlobalAveragePool, Gemm; ~1,17 M
parametre, ~0,31 GMAC. ONNX opset 13, statik giriş 1×1×96×64. Derleme: edgeai-tidl-tools 11_00_06_00, `SOC=am67a`,
INT8, 200 gerçek kalibrasyon penceresi.

## 3. Veri ve bölümleme
Eğitim: ITU ARIS (CC BY 4.0), DJI Flip 16 kanallı veri seti (CC BY 4.0, kayıt başına 2 kanal), FSD50K'nın CC0/CC-BY,
konuşma/müzik içermeyen zor negatifleri. Toplam eğitim: drone ≈ 7,9 sa, arka plan ≈ 21,6 sa (18,7 sa FSD50K).
Bölümleme kayıt/grup bazındadır; aynı kayıt veya oturum iki bölüme düşmez. Eşik yalnızca doğrulama kümesinde
belirlenir (yanlış pozitif bütçesi %2, her kaynak ayrı ayrı sağlamalı) ve test kümelerinde ayarlanmaz.

## 4. Sonuçlar
**Jüri test seti** (`test-seti/`, yalnızca ITU ARIS: 190 pencere + 3 sürekli klip; INT8 emülasyon):
F1 0,989, kesinlik 1,000, duyarlılık 0,978; olay tespiti 3/3, yanlış alarm 0, ortalama tespit gecikmesi 1,36 s.

**Kaynağa göre** (eğitim betiğinin test bölümü, FP32, t_on 0,659):

| Kaynak | Drone / arka plan pencere | F1 | Duyarlılık | Arka planda yanlış pozitif |
|---|---|---|---|---|
| ITU ARIS | 177 / 150 | 0,991 | 0,983 | %0 (0/150) |
| DJI Flip | 1.200 / 200 | 0,878 | 0,803 | %15,5 (31/200; %95 GA %11–21) |

**FP32 ↔ INT8** (ITU ARIS test, 501 pencere): F1 0,9957 / 0,9943, logit kosinüs 0,9965, karar uyumu %99,8.

## 5. Bulgular ve dürüst değerlendirme
- **Mekân kısayolu.** İlk tam modelde (full_01) DJI Flip arka plan pencerelerinin %50'si yanlış pozitifti.
  Spektrogramlarda bu pencerelerde pervane harmoniği yoktu; model "o mekânın trafik/rüzgâr sesi = drone"
  öğrenmişti. Nedenleri: etiket önce örnekleme (DJI arka planı az çekiliyordu), kısa tekrar kliplerinin ağırlığı,
  havuzlanmış eşik. Düzeltme (kaynak dengeli örnekleme, kaynağa duyarlı eşik) ile %15,5'e indi; hedef %2'nin hâlâ
  üstünde. Eşik yalnızca 4 DJI doğrulama arka plan kaydında belirlendi ve genellenmedi (doğrulamada %1,9).
  Yanlış pozitifler iki oturumda toplanıyor (kampüs kapısı 5/120, tarihsiz oturumlar 18/40 ve 8/40). Bilgi amaçlı
  eşik taraması (eşik test kümesinde SEÇİLMEZ): DJI arka planında %2'nin altına inmek için t_on ≈ 0,90 gerekir; o
  zaman DJI drone duyarlılığı 0,803'ten 0,642'ye düşer (0,80: %5,0 / 0,733; 0,85: %3,0 / 0,698).
- **Jüri test seti kolay kaynaktan.** Şu anki `test-seti/` yalnızca ITU ARIS; asıl zorluk yeni mekân ve mikrofona
  genellemedir. Bu yüzden DJI Flip sonuçlarını ayrıca raporluyoruz.
- **Sonraki adım (yeniden eğitim yok):** kendi salonumuzda, aynı mikrofon ve kazançla uçuş öncesi drone kapalı
  kayıtla eşik kalibrasyonu; uçuş sonrası kayıtla ayrı tutulmuş yanlış alarm ölçümü (ölçüt ≤ %2); uçuşlarda
  duyarlılık. Bu kural ölçümden önce yazıldı. Başka bir mekândaki (eğitimde kullanılmayan) kayıtlar yalnızca test
  ve demo içindir.

## 6. Bekleyen ölçümler
Kart üzerinde: pencere başına gecikme (öznitelik / model / uçtan uca, ortalama-p95-p99), TIDL ve yalnız CPU
karşılaştırması, `olcum/calistir.py` süresi, kart ve PC tahminlerinin aynılığı (`training/kart_kontrol.sh`).
Kendi kayıtlarımızda: salon yanlış alarm oranı, mesafeye göre tespit, demo videosu.

## 7. Yeniden üretim
`training/` altındaki betikler: veri hazırlama, eğitim (`egit.py`, Colab), derleme (`derle.py`), FP32/INT8 kapısı
(`tidl_karsilastir.py`), kurulum (`model_kur.py`), kaynak bazlı test (`test_skorlari.py`), salon kalibrasyonu
(`salon_kalibrasyon.py`), kart kapısı (`kart_kontrol.sh`, `kart_gecikme.py`). Canlı uygulama: `src/canli.py`.
