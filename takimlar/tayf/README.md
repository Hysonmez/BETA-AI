# TAYF — RTL-SDR ile Uçta RF Sinyal Türü Sınıflandırma

RTL-SDR Blog V4 ile alınan RF sinyallerinin modülasyon ve sinyal türünü, T3 Gemstone O1 üzerinde
tamamen internetsiz olarak sınıflandıran hafif bir Edge AI uygulaması.

## Problem ve kullanım senaryosu

Radyo spektrumunun gerçek zamanlı izlenmesinde (amatör telsiz, acil haberleşme, spektrum
farkındalığı, girişim tespiti) ham IQ akışı 2,4 MS/s hızında saniyede yaklaşık 4,8 MB veri üretir.
Bu hacimdeki ham spektrum verisini buluta aktarmak hem bant genişliği hem de gizlilik açısından
uygun değildir; ayrıca sahada internet erişimi her zaman bulunmaz. TAYF, sinyal tespiti,
kanallaştırma, spektrogram çıkarımı ve 9 sınıflı CNN çıkarımını doğrudan T3 Gemstone O1 kartında,
kurulum sonrası hiçbir ağ bağlantısına ihtiyaç duymadan gerçekleştirir.

### Etik ilkeler

> **Sadece sinyal türü sınıflandırılır, içerik çözülmez.**

- Hiçbir sinyal demodüle edilmez; ses dinlenmez, metin veya veri paketleri çözümlenmez.
- ICAO, MMSI, çağrı işareti veya konum bildirimi gibi hiçbir paket alanı çıkarılmaz.
- Canlı modda (`canli/canli.py`) ham IQ verisi diske yazılmaz.
- Veri setindeki ölçüm konumları anonimleştirilmiştir (`konum_A`, `konum_B`); dosya adlarında ve
  etiket tablolarında tarih, saat, koordinat veya yer adı bulunmaz.
- Test setindeki ses içeren `am_ses` pencereleri yalnızca 0,5 s uzunluğunda parçalardır ve kimlik
  bilgisi içermez.

### Sınıflar (9)

| Sınıf | Açıklama | Bant kuralıyla eşlenen protokol |
|---|---|---|
| `am_ses` | Genlik modülasyonlu (AM) ses yayını | ATC/ATIS (118–137 MHz) |
| `gurultu` | Sinyal içermeyen arka plan taban gürültüsü | — |
| `parazit` | Geniş/düzensiz darbe ve yerel RF girişimi | — |
| `tasiyici` | Modülasyonsuz veya çok dar bantlı sabit taşıyıcı | — |
| `veri_d8psk` | D8PSK sayısal veri patlaması | VDL2 (136,7–137,0 MHz) |
| `veri_fsk` | FSK sayısal veri paketi | APRS (144,80 MHz), fsk_162 (161–163 MHz) |
| `veri_gmsk` | GMSK sayısal veri patlaması | AIS (161,95–162,05 MHz) |
| `veri_msk` | MSK (AM-MSK) sayısal veri paketi | ACARS (129–137 MHz) |
| `wfm` | Geniş bant FM yayın sinyali | FM (87,5–108,0 MHz) |

> **Not:** Protokol etiketi (`VDL2`, `ACARS`, `AIS`, `APRS`, `fsk_162`, `FM`, `ATC/ATIS`) yapay
> zekâ modelinin doğrudan çıktısı değil, modelin ürettiği modülasyon sınıfı ile alıcı frekans
> bandının birlikte değerlendirildiği belirlenimci bir kuraldır.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S, 4× Cortex-A53)
- **Çevre birimi:** RTL-SDR Blog V4 (RTL2832U + R828D, 28,8 MHz TCXO) + teleskopik dipol anten
- **Bağlantı:** USB-A üzerinden doğrudan karta bağlıdır (harici hızlandırıcı veya bilgisayar yok).

```text
[Dipol Anten] ──SMA──> [RTL-SDR Blog V4] ──USB-A──> [T3 Gemstone O1 (CPU: ONNX Runtime)] ──> [Terminal]
```

## Kurulum ve çalıştırma

Referans ortam: **T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04)** + **t3-gem-o1-edgeai 11.0**.

Kurulum tamamlandıktan sonra değerlendirme ve canlı çıkarım internet bağlantısı olmadan çalışır.

```bash
# 1. Repoyu klonla ve Python bağımlılıklarını kur
git clone https://github.com/oemerfaruk/challenge-01.git
cd challenge-01
git checkout tayf
pip3 install -r takimlar/tayf/requirements.txt

# 2. Şablon uyumluluk denetimi (bilgisayarda veya kartta)
python3 olcum/kontrol.py --takim tayf

# 3. Referans değerlendirme (kartta, repo kök dizininden, internetsiz)
sudo python3 olcum/calistir.py --takim tayf

# 4. degerlendir.sh'ın tek başına çalıştırılması (sonuc.json üretir)
cd takimlar/tayf && ./degerlendir.sh
```

`apt.txt` değerlendirme için sistem paketi gerektirmez (boş bırakılmıştır); `rtl-sdr` paketi
yalnızca canlı SDR modu için gereklidir.

### Canlı mod

Canlı mod, RTL-SDR Blog V4 donanımından gerçek zamanlı IQ akışı okuyarak 2 MHz'lik bantta sinyal
tespiti, iki aşamalı çok fazlı kanallaştırma (`2,4 MS/s → 300 kS/s → 50 kS/s`), spektrogram
çıkarımı ve ONNX CPU sınıflandırması yapar.

```bash
# Canlı mod için sistem paketi (yalnızca canlı SDR çalıştırırken gereklidir)
sudo apt-get install -y rtl-sdr

# Tek merkez frekans (MHz)
python3 takimlar/tayf/canli/canli.py --merkez 136.9

# Çoklu frekans listesi taraması
python3 takimlar/tayf/canli/canli.py --liste 92.0,131.725,136.9,144.8,162.0 --bekle 10

# Frekans aralığı taraması (2 MHz adımlarla)
python3 takimlar/tayf/canli/canli.py --aralik 118-137 --bekle 6
```

- **Kart varsayılanları:** `--her 2 --maks-sinyal 3 --oylama 4 --min-snr 6 --kazanc 36.4`
  (her iki 0,5 s parçadan biri işlenir → 1000 ms çevrim bütçesi).
- **Kartta canlı ölçüm:** 3 sinyallik tam çevrim (okuma + 73×4096 tespit + 3× paralel iki aşamalı
  kanallaştırma + spektrogram + ONNX CPU) ≈ **729 ms** (1000 ms bütçesi içinde).

## Model

- **Mimari:** 4 bloklu CNN (`TayfCNN`, kanal genişlikleri `16-32-64-64`), her blokta
  `Conv2d(3×3) → BatchNorm2d → ReLU → MaxPool2d(2×2)`, ardından `AdaptiveAvgPool2d(1, 1)`,
  `Dropout(0.3)` ve `Linear(64, 9)`. Toplam **60 985** parametre. Mimari kodu:
  [training/model.py](training/model.py).
- **Model biçimi:** ONNX opset 13, sabit giriş tensörü `1×1×128×256` (`float32`), çıkış `1×9`
  logit.
- **Model dosyaları:** [model/model_v2b.onnx](model/model_v2b.onnx) (240 KB; doğrudan repoda,
  harici indirme gerekmez) ve sınıf eşlemesi [src/siniflar.json](src/siniflar.json).
- **Görev türü:** 9 sınıflı RF sinyal/modülasyon türü sınıflandırma.
- **Başarım metriği ve gerekçesi:** `macro_f1` (9 sınıfın F1 skorlarının ağırlıksız ortalaması).
  Sınıf dağılımları doğal olarak dengesiz olduğundan (ör. `veri_msk` ve `wfm` daha az, `veri_d8psk`
  ve `veri_fsk` daha sık), düz doğruluk yerine her sınıfa eşit ağırlık veren `macro_f1` seçilmiştir.
- **Eğitim verisi:** Kendi RTL-SDR Blog V4 kayıtlarımızdan (2,4 MS/s `cu8`, İstanbul'da 6 farklı
  konum) oluşturulmuş toplam **4553 pencere**. Her pencere 50 kS/s hızında, ±22 kHz FIR süzgeçli,
  0,5 s (25 000 IQ örneği) uzunluğundadır ve [src/onisleme.py](src/onisleme.py) ile `128×256`
  normalize log-güç spektrogramına (`nfft=128`, `hop=97`, Hann penceresi) dönüştürülür. Etiketleme;
  hedef frekans etiketi, yan sinyal tablosu, bant/şekil kuralları ve pencere bazlı `dBc`
  `am_ses`/`tasiyici` kuralıyla yapılmıştır. Ham kayıtlar ve eğitim verisi paylaşılmamaktadır;
  repoda yalnızca test seti yer alır.
- **Test verisi:** Bölünme **konuma göre tamamen ayrıktır**: `train` 2 konum, `val` 2 konum,
  `test` ise `konum_A` ve `konum_B` olmak üzere 2 konumdur. Final model (`v2b`), `train + val`
  (4 konum, 3544 pencere) ile eğitilmiş; `konum_A` ve `konum_B` (1009 pencere) eğitim ve model
  seçiminde hiç kullanılmamıştır. Canlı demo sırasında alınan sinyaller de eğitimde kullanılmamıştır.
  Repodaki [test-seti/](test-seti/) klasörü bu 2 test konumundan sabit tohumla (`seed=42`) her
  sınıftan 30 pencere seçilerek oluşturulmuş **270** anonim `int16` IQ penceresini (50 kS/s, 0,5 s)
  ve [test-seti/etiketler.csv](test-seti/etiketler.csv) (`dosya,sinif,konum`) dosyasını içerir.
- **Eğitim süreci:** PyTorch (MPS/CPU), `AdamW` (`lr=1e-3`, `weight_decay=1e-4`),
  `CosineAnnealingLR`, 41 epoch. `v1 → v2` iyileştirmeleri: eğitimde %50 olasılıkla `[5, 30]` dB
  SNR eşitleme artırımı, `WeightedRandomSampler` ile sınıf dengeli örnekleme ve `dBc` kuralıyla
  `am_ses`/`tasiyici` yeniden etiketleme.
- **Hızlandırıcıya derleme:** TIDL derlemesi yapılmadı; model doğrudan standart ONNX (`opset 13`)
  biçiminde kullanılmaktadır.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modelin **tamamı** CPU üzerinde
  (`onnxruntime` `CPUExecutionProvider`) çalışır; TIDL kullanılmadı. Neden: yarışma süre kısıtı
  içinde kararlı uçtan uca doğrulama hedeflenmiş, model 60 985 parametre (240 KB) ile çok küçük
  olduğundan T3 Gemstone O1 CPU'sunda pencere başı ≈ **67 ms** (~15 FPS) gecikmeyle canlı bütçeyi
  rahatça karşılamıştır. `TayfCNN` yalnızca TIDL uyumlu standart katmanlarla tasarlandığından
  TIDL'e taşıma final aşaması planındadır.
- **Hazır model kullanıldıysa:** Kullanılmadı; model sıfırdan kendi verimizle eğitildi.

## Sonuçlar

### Model sürümleri karşılaştırması (tam test kümesi, `n = 1009`, görülmemiş 2 konum)

| Sürüm | Test `macro_f1` | Test doğruluk | Güven ≥ 0,5 kapsama | Güven ≥ 0,5 `macro_f1` |
|---|---:|---:|---:|---:|
| `v1` | 0,7321 | 0,7354 | %78,8 | 0,7041 |
| `v2a` | 0,8017 | 0,7929 | %88,3 | 0,7892 |
| **`v2b` (final)** | **0,8440** | **0,8365** | **%94,5** | **0,8526** |

`v2b` modeli için güven eşiği ≥ 0,5 uygulandığında kapsam **%94,5** (954/1009), kapsanan örneklerde
`macro_f1` **0,853** (0,8526) olarak ölçülmüştür.

### `v2b` sınıf bazında F1 (tam test kümesi, `n = 1009`)

| Sınıf | Precision | Recall | F1 | Destek |
|---|---:|---:|---:|---:|
| `am_ses` | 0,8269 | 0,9773 | 0,8958 | 132 |
| `gurultu` | 0,9524 | 1,0000 | 0,9756 | 80 |
| `parazit` | 0,9355 | 0,8593 | 0,8958 | 135 |
| `tasiyici` | 0,8750 | 0,6250 | 0,7292 | 112 |
| `veri_d8psk` | 0,6219 | 0,9470 | 0,7508 | 132 |
| `veri_fsk` | 0,8231 | 0,8917 | 0,8560 | 120 |
| `veri_gmsk` | 0,9048 | 0,4191 | 0,5729 | 136 |
| `veri_msk` | 0,9667 | 0,9775 | 0,9721 | 89 |
| `wfm` | 0,9012 | 1,0000 | 0,9481 | 73 |
| **Macro ortalama** | **0,8675** | **0,8552** | **0,8440** | **1009** |

### Repodaki `test-seti/` üzerinde `degerlendir.sh` özeti (`n = 270`, 9 × 30 pencere)

| Metrik | Değer |
|---|---|
| `macro_f1` (`test-seti/`, `n = 270`) | 0,8128 |
| Doğruluk (`test-seti/`, `n = 270`) | 0,8296 |
| Güven ≥ 0,5 kapsama / `macro_f1` | %95,2 / 0,8278 |
| T3 Gemstone O1 (CPU) çıkarım gecikmesi | ≈ 67 ms / pencere (≈ 15 FPS) |
| Geliştirme makinesi (Apple Silicon CPU) ortalama / p95 gecikme | 1,666 ms / 2,126 ms (600,4 FPS) |

> Not: `test-seti/` (270 pencere), 1009 pencerelik tam test kümesinin sınıf başına 30 pencerelik
> dengeli alt kümesidir; `int16` nicelemesinin `float32` IQ'ya göre tahmin uyumu %100,0'dır.
> Kart üzerindeki kesin `fps`, `gecikme_ort_ms` ve `gecikme_p95_ms` değerleri
> `sudo python3 olcum/calistir.py --takim tayf` çalıştırıldığında `sonuc.json`'a yazılır.

### Canlı test özeti

T3 Gemstone O1 üzerinde RTL-SDR Blog V4 ile yapılan gerçek zamanlı açık hava testlerinde **FM**,
**VDL2**, **ACARS**, **ATC/ATIS** ve **APRS** sinyalleri canlı akışta doğru sınıflandırılmıştır.

### Sınırlar

- **AIS (`veri_gmsk`):** En zayıf sınıftır (tam test F1 = 0,5729); canlı testte yalnızca bir kez
  zayıf olarak görülmüştür.
- **144,000 MHz sabit taşıyıcı:** RTL-SDR iç 28,8 MHz kristal osilatörünün 5. harmoniğidir
  (`28,8 MHz × 5 = 144,0 MHz`) ve alıcı kaynaklı sabit taşıyıcı olarak görünür.
- **Kapsam dışı sinyaller:** VOR ve ADS-B (1090 MHz) mevcut 9 sınıflı modelin kapsamı dışındadır.
- **Frekans aralığı uyarısı:** Eğitim verisi 88–165 MHz aralığından toplandığından, canlı modda
  bu aralık dışına çıkıldığında ekranda otomatik uyarı gösterilir.

## Demo videosu

Canlı çalışma videosu (T3 Gemstone O1 + RTL-SDR Blog V4, kesintisiz):
https://youtu.be/5I51o-dxEkk

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Veri toplama, etiketleme kuralları, ön işleme, CNN
mimarisi ve eğitimi, iki aşamalı çok fazlı canlı kanallaştırıcı ve T3 Gemstone O1 entegrasyonunun
tamamı yarışma süresince sıfırdan geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Proje geliştirilirken bazı adımlarda yapay zekâ araçlarından yardımcı olarak
yararlanıldı. Kart üzerinde çalışan çıkarım yalnızca bu projede eğitilen CNN
modelidir; çalışma sırasında hiçbir harici yapay zekâ servisi kullanılmaz.

| Araç | Yardımcı olarak kullanıldığı alan |
|---|---|
| **Claude** (Anthropic) | Planlama desteği, sonuçların gözden geçirilmesi, dokümantasyon |
| **Google Antigravity** (Gemini modelleri) | Kod yazımında yardım |

Bu araçlardan gelen tüm öneriler, kod ve metinler incelenip gerektiğinde
düzeltildi; sonuçlar kart üzerinde ve test setinde doğrulandı.

## Takım ve lisans

- **Takım:** TAYF ([TAKIM.md](TAKIM.md))
- **Takım Kaptanı:** [@oemerfaruk](https://github.com/oemerfaruk)
- **Üyeler:** [@oemerfaruk](https://github.com/oemerfaruk) (bireysel katılım; şartname md. 8 uyarınca ad soyad paylaşılmamıştır)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki MIT lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** Üçüncü taraf hazır model veya harici veri seti kullanılmamıştır. Kullanılan kütüphane ve araçlar:
  - `numpy` — BSD-3-Clause
  - `onnxruntime` — MIT
  - `PyTorch` — BSD-3-Clause (yalnızca eğitimde)
  - `rtl-sdr` — GPL-2.0 (yalnızca canlı SDR modunda)
