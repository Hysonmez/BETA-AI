# RESCUE-UGV | VLA ve Çoklu Sensör Füzyonu Tabanlı Otonom Arama Kurtarma Sistemi

Bu paket, görsel ve dilsel girdilerden görev kararı üreten modelin kayıtlı örneklerdeki çıktılarını O1 üzerinde karşılaştırır.

## Problem ve kullanım senaryosu

Enkaz alanında iletişim kesildiğinde hedef kararlarını yerel olarak üretebilmek amaçlanır. Gazebo prototipinde hedef seçimi, navigasyon ve sensör doğrulaması ayrı aşamalardır. Bu paketin kapsamı VLA çıkarımıdır.

## Donanım düzeneği

T3 Gemstone O1 Obsidian, AM67A, ARM64, SDK 11_00_00. Kayıtlı girdilerle CPU testi yapıldı. Gazebo'daki RGB, termal ve derinlik kameraları sanaldır. Bu çevrimdışı ön testten ayrı olarak R79 canlı Gazebo-O1 entegrasyonu gerçekleştirilmiştir.

Kart testinde model, doğrudan sensör bağlantısı yerine yerel NPZ dosyasındaki girdileri kullandı. Bilgisayardaki Gazebo oturumu karttan bağımsız çalıştı.

## Kurulum ve çalıştırma

Referans ortam Ubuntu 22.04 tabanlı T3 Gemstone OS Minimal ve t3-gem-o1-edgeai 11.0 paketidir. NumPy ve ONNX Runtime kartın mevcut ortamından kullanılır. Depo kökünden çalıştırın.

```bash
python3 olcum/kontrol.py --takim monolit
sudo python3 olcum/calistir.py --takim monolit
```

Geliştirme kontrolü için takım dizininde, NumPy ve ONNX Runtime bulunan Python ortamında çalıştırın.

```bash
export CIKTI_DIZINI="$(mktemp -d)"
bash degerlendir.sh
cat "$CIKTI_DIZINI/sonuc.json"
```

### Ağdan izole kart ön testi

[Donanım, çalıştırma komutu ve simülasyon sonuçları](docs/README.md)

Bu isteğe bağlı test model ile veri dosyalarının SHA256 özetlerini kontrol eder. Resmî ölçüm için depo kökündeki `olcum/calistir.py` kullanılır.

## Model

- **Mimari ve biçim** — Masked Temporal VLA V2 initial, ONNX opset 17, 244.336 parametre. 13 girdi ve 6 çıktı.
- **Model dosyaları** — `model/rescue_vla_masked_initial_v2.onnx` ve `model/EXPORT_REPORT.json`.
- **Görev türü** — Eylem ve hedef seçimi. Model hareket komutu göndermez.
- **Başarım metriği ve gerekçesi** — Referans çıktı uyumu, altı çıktısı da referansa uyan örneklerin oranıdır. Mantıksal değerlerde birebir eşleşme, kayan noktada mutlak ve göreli 0,0001 tolerans aranır. Metrik modelin aktarım tutarlılığını ölçer. Pilot aksiyon doğrulama sonuçları aşağıda sunulmuştur. Bunlar bağımsız saha genelleme metriği değildir.
- **Test verisi** — Model dışa aktarımında oluşturulmuş 10 kayıtlı senaryo. NPZ içinde her örneğin girdileri ve referans çıktıları ayrı tutulur. Yalnızca girdiler modele aktarılır. V7 geliştirme deneyinde eğitim, validasyon ve test sahneleri ayrı tutulmuştur. Kartın 10 kayıtlı replay girdisi için bağımsız örtüşme denetimi tamamlanmamıştır. Bu kayıtlar bağımsız etiketli saha testi olarak kullanılmadı.
- **Eğitim verisi ve süreci** — VLA geliştirme sürecine ait eğitim ve doğrulama raporları [validation](docs/validation/) dizininde sunulmuştur. Veri kaynaklarının lisans doğrulaması ayrıca gereklidir. Dışa aktarım raporunda maske dalı ve zamansal dizi eğitimi doğrulanmamıştır.
- **Hızlandırıcıya derleme ve işlem dağılımı** — Bu sürümde TIDL derlemesi yoktur. ONNX oturumundaki tüm katmanlar CPU üzerinde çalışır.

## Sonuçlar

O1 kartında ayrı bir ön testte yalnızca yerel ağ döngüsü bulunan ortamda 10/10 referans eşleşmesi gözlendi. v4_current için 20 çıkarımda medyan 111,49 ms, p95 125,24 ms ve saniyede 8,82 çıkarım ölçüldü. Gazebo oturumunda 7 adayın tamamı ziyaret edildi ve doğrulandı. Önceki görevden aktarılan kayıt sayısı 0 idi. Bu ölçüm bilgisayarda ayrı olarak yapıldı.

### Değerlendirme betiğinin yerel kontrolü

Tek ısınma çalıştırmasının ardından 10 farklı örnekte yalnızca model çıkarım süresi ölçüldü. Bu test ile kart ön testinin örnekleme yöntemleri farklıdır.

| Ortam | Referans çıktı uyumu | Ortalama gecikme | p95 gecikme |
|---|---:|---:|---:|
| WSL, x86_64, ONNX Runtime 1.20.1, CPU | 10/10 | 5,74 ms | 7,93 ms |

### O1 üzerinde resmî ölçüm

O1 canlı çıkarım ölçümleri docs/o1_live/ dizininde belgelenmiştir. Resmî olcum/calistir.py benchmark testi henüz tamamlanmamıştır.

## Demo videosu

- **YouTube demo videosu:** [Mevcut](https://youtu.be/ykvqpQxiqk8)

## Bu yarışmadaki katkı

MONOLİT bu projeyi yalnızca T3 Gemstone Challenge Edge AI yarışması için geliştirdi. Takım, Gazebo ortamında hava ve kara sensörlerinin verilerini birleştirerek adayları belirledi, VLA ile hedef seçimini ve Türkçe komut arayüzünü sisteme ekledi. VLA modelini ayrıca O1 işlemcisinde ağdan izole bir ortamda sınadı.

## Kullanılan yapay zekâ araçları

ChatGPT, terminal hatalarını yorumlama, test ve değerlendirme betiklerini hazırlama ve dokümantasyon yazımında kullanıldı.

## Takım ve lisans

- **Takım** — MONOLİT (kaptan dahil 5 kişi)
- **Takım Kaptanı** — [esrazaricc](https://github.com/esrazaricc)
- **Üyeler** — [SahranurTuna](https://github.com/SahranurTuna), [Arzunur20](https://github.com/Arzunur20), [sevde-nr](https://github.com/sevde-nr)
- **GitHub hesabı olmayan üye sayısı** — 1
- **Danışman** — Var
- **Lisans** — [Referans depo lisansı](LICENSE)
- **Üçüncü taraf bileşenler** — [NumPy](https://github.com/numpy/numpy) (BSD-3-Clause), [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT). Kart paketi, model ağırlıkları ve veri kaynaklarına ilişkin lisans bilgileri henüz doğrulanmadı.


<!-- VLA_PILOT_START -->

## VLA Model Development and Validation

The MONOLIT project includes a pilot Vision-Language-Action
architecture developed for hazardous-environment search
and rescue operations.

### Model Architecture

- Vision encoder
- Language encoder
- Cross-attention fusion
- Spatial memory
- Temporal action policy
- Safety-oriented action supervision

### Training and Export

| Metric | Result |
|---|---|
| Model | Temporal Stop Contrast V2 |
| Parameters | 243,607 |
| Pilot training | Completed |
| Export format | ONNX |
| Local parity test cases | 60 |
| Maximum local parity error | 4.410743713378906e-06 |
| Deployment readiness | Not yet validated |
| Motion authorization | Disabled |

### Action Space

- EXPLORE
- VERIFY
- APPROACH
- REPORT
- STOP

### Training Data and Limitations

The pilot training process uses synthetic STOP instruction
contrasts and simulation-derived observations.

The current validation is not an independent scene-level
generalization benchmark. Some STOP instruction probes
and distant thermal candidate cases remain misclassified.

Hidden states are reset between replay cases, aerial inputs
are masked, and target-selection labels are unavailable
in this validation configuration.

The offline safety guard demonstrates abstention and
unverified-report blocking. It is not a deployed watchdog
or a motion authorization mechanism.

### Reproducibility Artifacts

- [ONNX model](vla_pilot/rescue_temporal_stop_contrast_v2.onnx)
- [Validation manifest](vla_pilot/manifest.json)
- [Candidate manifest](vla_pilot/candidate_manifest.json)

This pilot model is provided as a research and validation
artifact. Full live VLA integration and hardware-accelerated
TIDL execution require separate verification.

<!-- VLA_PILOT_END -->


<!-- TRAINING_EVIDENCE_START -->

## Eğitim, Veri Seti ve Deneysel Doğrulama

### VLA Stop Contrast V2

| Metrik | Sonuç |
|---|---:|
| Model parametre sayısı | 243.607 |
| Temel aksiyon eşleşmesi | 9/9 (%100) |
| STOP komutu eşleşmesi | 38/40 (%95) |
| Boş komutta abstention | 10/10 |
| ONNX yerel parity vakası | 60 |

STOP eğitiminde dokuz mevcut görüntü arka planı
üzerinde sentetik Türkçe komut karşılaştırmaları
kullanılmıştır. Dört STOP test ifadesi mevcut eğitim
metinlerinden hariç tutulmuştur. Ancak sahne düzeyinde
bağımsız genelleme doğrulanmamıştır.

### V7 Veri Seti Bölümlendirmesi

| Bölüm | Örnek | Sahne |
|---|---:|---|
| Eğitim | 25 | rescue_disaster_30x30_v4 |
| Validasyon | 1 | sahra_eval_courtyard |
| Test | 3 | sahra_eval_switchback |

Bu deneyde sahne bazlı veri ayrımı uygulanmıştır.
Test kümesi yalnızca EXPLORE örnekleri içerdiğinden
tüm aksiyon sınıflarını temsil etmez.

### V8 Ground Decision Diagnostic

- Eğitim örneği: 83
- Validasyon örneği: 17
- Optimizasyon: AdamW
- Learning rate: 0.0005
- Weight decay: 0.0001
- Random seed: 42
- Loss: Weighted Cross Entropy
- Eğitimde kullanılan test örneği: 0

V8 ayrı bir deneysel geliştirme çalışmasıdır.
Test kümesi değerlendirilmemiştir.

### Canlı Simülasyon Sensör Entegrasyonu

R771 Gazebo prototipinde RGB, termal ve derinlik
görüntülerinin zaman damgası bazlı senkronizasyonu,
canlı ONNX çıkarımı, TF güncellik kontrolü ve
çoklu sensör doğrulaması uygulanmıştır.

Eksik senkronizasyon durumunda ilgili işlem atlanır.
Duruş doğrulaması ve sensör kanıtı değerlendirmesi
ayrı aşamalarda gerçekleştirilir.

Bu simülasyon entegrasyonu, O1 kartına doğrudan
canlı sensör aktarımının doğrulandığı anlamına gelmez.

### Deneysel Kanıt Dosyaları

- [Pilot eğitim raporu](docs/validation/PILOT_TRAIN_REPORT.json)
- [Genişletilmiş eğitim](docs/validation/EXPANDED_TRAIN_REPORT.json)
- [STOP Contrast testi](docs/validation/STOP_CONTRAST_REPORT.json)
- [V7 veri ayrımı](docs/validation/V7_SEQUENCE_REPORT.json)
- [V8 eğitim raporu](docs/validation/V8_TRAIN_REPORT.json)
- [Gemstone benchmark](docs/validation/GEMSTONE_MODEL_BENCHMARK.json)
- [Ablation çalışması](docs/validation/GEMSTONE_ABLATION_V3.json)

<!-- TRAINING_EVIDENCE_END -->


## O1 Canlı Gazebo-VLA Entegrasyonu — R79

R79 deneyinde Gazebo simülasyonundan üretilen
girdiler uzak Gemstone O1 kartındaki VLA
çıkarım süreciyle entegre edilmiştir.

| Parametre | Sonuç |
|---|---:|
| Kart | o1-09 |
| Mimari | AArch64 |
| ONNX Runtime | 1.20.1 |
| Provider | CPUExecutionProvider |
| Çıkarım sayısı | 35 |
| CPU medyan gecikme | 129.89 ms |
| CPU minimum gecikme | 128.67 ms |
| CPU maksimum gecikme | 150.82 ms |
| Toplam medyan gecikme | 238.43 ms |
| Canlı VLA kararları | 7 |
| Keşfedilen aday | 7 |
| Simülasyonda doğrulanan aday | 7 |
| Önceki görevden aktarılan kayıt | 0 |

O1 bağlantısı, referans parity kontrolü ve canlı
VERIFY kararları görev kayıtlarında belgelenmiştir.

Model SHA256: `c504bc1adf775df5c444338e32d61fbc545ffe32f836eeaaf2cad724d7783427`

Bu sonuçlar R79 deneyine ve yukarıdaki model
kimliğine aittir. Diğer ONNX model sürümlerine
doğrudan genellenemez.

Fiziksel sensör doğrulaması, TIDL hızlandırması
ve resmi yarışma benchmark ölçümü bu deneyin
kapsamında doğrulanmamıştır.

### O1 Deney Kanıtları

- [Kart bilgileri](docs/o1_live/o1_board.json)
- [Canlı çıkarım kayıtları](docs/o1_live/O1_LIVE_EVIDENCE.log)
- [Performans metrikleri](docs/o1_live/O1_LIVE_METRICS.json)
- [Görev sonuçları](docs/o1_live/result.json)
- [VLA karar kayıtları](docs/o1_live/)


## Veri Ayrimi ve Model Kimligi Denetimi

V7 veri setinde egitim, validasyon ve test
kumeleri ornek kimligi, episode ve sahne
seviyelerinde karsilastirilmistir.

| Denetim | Sonuc |
|---|---:|
| Egitim ornegi | 25 |
| Validasyon ornegi | 1 |
| Test ornegi | 3 |
| Ortak ornek kimligi | 0 |
| Ortak episode | 0 |
| Ortak sahne | 0 |
| V7 split overlap | PASS |

Bu denetim V7 veri setiyle sinirlidir.
Algilama modeli on egitim verisi ve O1 replay
verileriyle icerik bazli ortusme bilinmemektedir.
Test kumesi yalnizca EXPLORE sinifini icerir.
Bu nedenle genel bagimsiz gorev dogrulugu
iddiasinda bulunulmamaktadir.

### O1 Model Kimligi

R79 canli O1 deneyinde kullanilan model ile
yarismaya teslim edilen ana ONNX modelinin
SHA256 degerleri birebir eslesmektedir.

- Model: model/rescue_vla_masked_initial_v2.onnx
- SHA256: c504bc1adf775df5c444338e32d61fbc545ffe32f836eeaaf2cad724d7783427
- Model kimligi denetimi: PASS
- R79 O1 cikarim sayisi: 35
- R79 canli VLA karari: 7
- R79 simulasyon dogrulamasi: 7/7

Pilot Stop Contrast V2 modeli farkli bir
modeldir ve R79 O1 sonuclari bu modele
genellenmemektedir.

### Denetim Kanitlari

- [V7 veri denetimi](docs/validation/V7_DATA_AUDIT.json)
- [Veri ayrimi raporu](docs/validation/V7_SPLIT_OVERLAP_REPORT.json)
- [O1 model kimligi](docs/validation/O1_MODEL_IDENTITY_AUDIT.json)

Resmi O1 benchmark, TIDL hizlandirmasi ve
fiziksel sensor dogrulamasi tamamlanmamistir.


## Proje Demonstrasyon Videosu

**Proje:** Tehlikeli Ortamlarda VLA Destekli Keşif ve Kurtarma

**Takım:** MONOLIT

[YouTube – Proje Demonstrasyon Videosu](https://youtu.be/ykvqpQxiqk8)

[![MONOLIT Demo](https://img.youtube.com/vi/ykvqpQxiqk8/0.jpg)](https://youtu.be/ykvqpQxiqk8)

### Video Hızlandırma Açıklaması

Gazebo simülasyon ortamında kara robotunun düşük
hareket hızı nedeniyle görev süreci uzun sürmektedir.
Yarışmanın video süre sınırına uyum sağlamak amacıyla
demo videosunun oynatma hızı artırılmıştır.

Video hızlandırması yalnızca sunum amaçlıdır.
Robotun gerçek hareket hızını, VLA çıkarım gecikmesini
veya sistemin gerçek zamanlı performansını temsil etmez.

Teknik performans metrikleri, hızlandırılmış video
üzerinden değil, özgün deney ve sistem kayıtlarından
elde edilmiştir.


## Takım Üyeleri ve T3 Gemstone Topluluk Profilleri

| Ad Soyad | Görev | T3 Gemstone Profili |
|---|---|---|
| Esra Zariç | Takım Kaptanı | [Profil](https://community.t3gemstone.org/u/essra.zrc/summary) |
| Koray Demir | Takım Üyesi | [Profil](https://community.t3gemstone.org/u/koraydemir5/summary) |
| Sahra Nur Tuna | Takım Üyesi | [Profil](https://community.t3gemstone.org/u/sahranur_tuna/summary) |
| Sevde Nur Koç | Takım Üyesi | [Profil](https://community.t3gemstone.org/u/sevde_nur_koc/summary) |
| Kerem Gençer | Akademik Danışman | [Profil](https://community.t3gemstone.org/u/kerem_gencer/summary) |

**Yarışma Topluluk Sayfası:**
[T3 Gemstone Challenge](https://community.t3gemstone.org/c/challange/100)
