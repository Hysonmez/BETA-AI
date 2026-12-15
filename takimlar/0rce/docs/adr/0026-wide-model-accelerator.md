# ADR-0026: Hızlandırıcıyı haklı çıkaran geniş model (ön kayıt)

- Durum: Kabul; sonuç **olumsuz** (iki aday da (C) INT8 emülasyon uyumunu geçmedi, model klasörü eklenmedi).
  **Hiçbir aday eğitilmeden, derlenmeden ve kartta ölçülmeden önce yazıldı** (2026-12-15). "Karar"
  bölümü sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç" bölümündeki "Plandan sapmalar"da
  gerekçesiyle yazılır.
- Sonraki not (2026-12-15): bu sonuçtan sonra tasarlanan ayrı bir kalibrasyon ızgarası takibi için bkz.
  [ADR-0028](0028-int8-calibration-grid.md) (o da olumsuz); bu ADR'nin kararı değişmez.
- İlgili: [ADR-0025](0025-tidl-scaling.md) (TIDL ↔ CPU kesişimi; `benchmarks/o1_2026-12-15/tidl_olcekleme/`),
  [ADR-0006](0006-model-selection-rule.md)/[ADR-0007](0007-mounting-constrained-robustness.md) (E08yfw tarifi ve
  sağlamlık ölçütleri), [ADR-0012](0012-board-day-adaptation.md) (jüri modeli `model/` değişmez),
  [ADR-0005](0005-backend-policy.md) (arka uç politikası).
- Sonuç dosyaları (kart dışı): `benchmarks/dogrulama_2026-12-16/genis_model/`. Kart sonuçları:
  `benchmarks/o1_<tarih>/genis_model/` (`scripts/board_wide_model_check.sh` yazar).

## Bağlam

ADR-0025'in kart ölçümü (2026-12-15) batch 1'de TIDL'in çağrı başına ~1 ms'de neredeyse sabit kaldığını, CPU'nun ise
MAC ile büyüdüğünü gösterdi. Jüri modeli (E08yfw tohum 2, genişlik 24-48-96, ~0,94 MMAC/pencere) kesişimin altında:
TIDL 1,16 ↔ CPU 0,87 ms. Eğitilmemiş sondalarda ×2 genişlik (32-64-128, 1.614.208 MAC) TIDL 0,94 ↔ CPU 1,32 ms,
×4 (64-128-256, 6.112.000 MAC) TIDL 0,95 ↔ CPU 4,44 ms. Açık soru: **aynı tarifle eğitilmiş ×2 ya da ×4 genişlikte
bir model, doğrulukta jüri modelinin tarifinden geri kalmadan, kartta hızlandırıcıyı haklı çıkarabilir mi?**
Bu çalışma yalnızca **isteğe bağlı** bir model üretebilir; jüri modeli ve varsayılanlar hiçbir sonuçta değişmez.

## Genel kurallar

- **Jüri modeli değişmez.** `model/`, `test-seti/`, `degerlendir.sh`, çalışma zamanı varsayılanları (model klasörü,
  sensör zinciri, arka uç politikası) bu çalışmada değişmez.
- **Test kullanımı: yok.** Test uçuşları, `test.npz` ve `test-seti/` hiçbir adımda okunmaz; hiçbir adayın test
  sonucu üretilmez. Model seçimi, sağlamlık, INT8 denetimi ve kart uyum denetimi yalnızca **doğrulama** bölmesiyle,
  INT8 kalibrasyonu yalnızca **eğitim** bölmesiyle yapılır.
- Eğitim yalnızca derleme/eğitim sunucusunda Docker içinde koşar (eğitim imajı `tiny-aero-train:py310-torch251`,
  E08yfw ile aynı ortam). Ağırlıklar (`best.pt`) repoya girmez (mevcut uygulama: `runs/` git dışı); repoya yalnızca
  küçük özetler girer.

## Karar (protokol, değiştirilmez)

### Adaylar

- **E09w2:** E08yfw tarifi, genişlik **[32, 64, 128]** (1.614.208 MAC/pencere, 36.995 parametre).
- **E09w4:** E08yfw tarifi, genişlik **[64, 128, 256]** (6.112.000 MAC/pencere, 143.619 parametre).
- Geri kalan her şey E08yfw ile aynı (`training/run_experiments.py`): 375 Hz veri
  (`uavfd_375hz_w128`, eğitim/doğrulama SHA256'ları E08yfw `run.json` ile aynı olmalı), ivme DC çıkarımı,
  yaw/ters artırımı, ölçek 0,1, gürültü 0,02, çekirdekler (7,5,3), (1,2) max-pool, dropout 0,1, 60 dönem, batch 256,
  lr 0,003, weight decay 0,01, etiket yumuşatma 0,05, sabır 15, darbe oranı 0,3333, 2 iş parçacığı.
- **Tohumlar:** 1, 2, 3 (toplam 6 eğitim). Model seçimi (en iyi dönem) E08yfw'deki gibi doğrulama macro F1'i ile.

### Referans (E08yfw, mevcut dosyalardan; `benchmarks/dogrulama_2026-12-16/genis_model/referans_e08yfw.json`)

`python -m training.wide_model reference` ile `runs/E08yfw_s{1,2,3}/run.json` ve `runs/robustness.json`'dan okundu
(bu çalışmada yeniden hesaplanmadı):

| Ölçü (doğrulama) | Tohum 1 | Tohum 2 | Tohum 3 | Ortalama | Eşik |
|---|---|---|---|---|---|
| macro F1 | 0,9168 | 0,9279 | 0,9110 | 0,918554 | ≥ 0,918554 |
| flip180x macro F1 | 0,9153 | 0,9258 | 0,9013 | 0,914132 | ≥ 0,904132 |
| rot_random macro F1 | 0,7649 | 0,7110 | 0,7542 | 0,743367 | ≥ 0,733367 |

Eşikler JSON'daki yuvarlanmamış değerlerle uygulanır (`training/wide_model.py`).

### Karar kuralı (hepsi sağlanmalı)

- **(A) Doğruluk ve sağlamlık (doğrulama):** adayın 3 tohum ortalaması val macro F1 ≥ E08yfw ortalaması (0,918554);
  `training/robustness.py` (değiştirilmeden) ile flip180x ve rot_random macro F1'in 3 tohum ortalamalarının her
  biri ≥ E08yfw ortalaması − 0,01.
- **(B) LOMO (isteğe bağlı): bu çalışmada koşulmaz.** Kural, koşulsaydı "tohum ortalamalarının ortancası (2 sınıf
  gerçek veri F1) ≥ 0,7327 − 0,02" olurdu. Gerekçe: ×4 aday için 15+15 LOMO eğitimi (5 kat × 3 tohum) teslim
  tarihine (2026-12-20) kadar sunucu bütçesine sığmıyor. (B) "koşulmadı" olarak raporlanır ve karara girmez; bu bir
  sınırlamadır (isteğe bağlı modelin bir-motor-dışarıda genellemesi ölçülmemiştir).
- **(C) INT8 TIDL derlemesi (kart dışı, x86):** adayın paketlenen tohumu (aşağıda) batch 1, edgeai-tidl-tools
  `11_00_06_00`, `c7x_firmware_version=11_00_00_00`, `tensor_bits=8`, `accuracy_level=1`, 64 kalibrasyon karesi,
  `calibration_iterations=5`, `add_data_convert_ops=3`, `--deny-op` yok (jüri modeliyle aynı ayarlar,
  `training/tidl/run_on_host.sh`). Kalibrasyon: `training/package_model.py`'nin yalnızca eğitim bölmesinden çektiği
  120 pencere (adayın kendi normalizasyonuyla). Geçme: derleme raporunda **1 alt-graf**, **tüm düğümler C7x'te**
  (devredilmeyen düğüm yok), x86 emülasyonunda da 1 alt-graf/tam devretme, ve **emüle INT8 ↔ FP32 (CPU) argmax
  uyumu ≥ 0,99** `val_emul_258` üzerinde (`training/make_val_emul.py` seçimi: doğrulama bölmesinden sınıf başına 86
  pencere, `default_rng(11)`; adayın manifestindeki normalizasyonla yeniden üretilir).
- **(D) Kart (sonra; `scripts/board_wide_model_check.sh`):** seçilen aday için batch 1, **boşta**, `scripts/tidl_perf.py`
  yöntemiyle (ONNX Runtime, `intra_op_num_threads=1`, sabit girdi, koşul başına ~15 s bütçe) **TIDL p50 < CPU p50**
  (kesin küçük); ve kartta TIDL ↔ CPU **argmax uyumu ≥ 0,98**, paketle gönderilen 258 doğrulama penceresi üzerinde
  (yukarıdaki `val_emul_258` seçimi; ham pencereler kartta adayın manifestiyle normalize edilir; darbe sınıfı gerçek
  pencereye eklenmiş sentetik darbedir, test verisi değildir). Bir TIDL ölçümü yalnızca oturumda
  `TIDLExecutionProvider` etkinse ve kart bir O1 ise geçerlidir; kuru çalıştırma (`--dry-run`) hiçbir zaman D sonucu
  değildir. Jüri modeli aynı oturumda çapa olarak (değiştirilmeden) ölçülür; karara girmez.

### Seçim ve paketleme

- Her aday için **paketlenen tohum** = 3 tohum içinde en yüksek doğrulama macro F1'li tohum.
- A ve C'yi geçen adaylar arasından **MAC'i en az olan** seçilir (önce E09w2, sonra E09w4). D yalnızca seçilen aday
  için ölçülür. Hiçbir aday A ve C'yi birlikte geçmezse sonuç **olumsuz** raporlanır.
- C her iki aday için de koşulur (derleme ucuz); A'yı geçmeyen adayın C sonucu yalnızca bilgi amaçlıdır.

### Sonucun kullanımı

- **Her durumda jüri varsayılanı değişmez** (`model/`, varsayılan model klasörü, sensör zinciri `dlpf`).
- **A–C geçerse:** seçilen aday **isteğe bağlı** model klasörü olarak eklenir: `takimlar/0rce/model_genis/`
  (yalnızca sınıflandırma; hasar şiddeti başı, OOD ve sağlık kalibrasyonu yok), mevcut `--model-dir` seçeneğiyle
  kullanılır (`python -m tiny_aero ... --model-dir model_genis`). Klasörün README'si "kartta doğrulanmadı" der; D
  ölçülene kadar hızlandırıcı kazancı iddia edilmez.
- **D sonra ölçülür:** D geçerse klasör "kartta TIDL CPU'dan hızlı ve tutarlı" diye işaretlenir; D geçmezse sonuç
  olumsuz raporlanır ve klasör bir sonraki commit'te kaldırılır (hızlandırıcıyı haklı çıkarmayan geniş modelin
  dağıtılması için gerekçe yoktur).
- **A–C geçmezse:** olumsuz sonuç raporlanır, model klasörü eklenmez; kart betiği yine hazırlanır (adayın gecikmesi
  ve tutarlılığı bilgi amaçlı ölçülebilir, karar değişmez).

## Sonuç (2026-12-15): olumsuz; iki aday da (C)'yi geçmedi, model klasörü eklenmedi

Kaynak: [`benchmarks/dogrulama_2026-12-16/genis_model/`](../../benchmarks/dogrulama_2026-12-16/genis_model/README.md)
(`karar_a_c.json`, `saglamlik.json`, `derleme/`). Test verisi okunmadı; `model/`, varsayılan model klasörü, sensör
zinciri ve arka uç politikası değişmedi. Eğitimler ön kayıt commit'inden (b9f7241) sonra sunucuda Docker içinde
koşuldu (commit'in koşu dosyalarına yazılamadığı için bkz. "Plandan sapmalar" 5); eğitim/doğrulama SHA256'ları
E08yfw ile aynı.

| Kural | E09w2 (32-64-128, 1,61 MMAC) | E09w4 (64-128-256, 6,11 MMAC) |
|---|---|---|
| (A) val macro F1, 3 tohum ort. (≥ 0,918554) | 0,929347 ✓ | 0,931384 ✓ |
| (A) flip180x ort. (≥ 0,904132) | 0,915087 ✓ | 0,927346 ✓ |
| (A) rot_random ort. (≥ 0,733367) | 0,748413 ✓ | 0,752645 ✓ |
| (B) LOMO | koşulmadı (ön kayıtta planlandığı gibi) | koşulmadı |
| (C) 1 alt-graf, tüm düğümler C7x | 1, 11/11 ✓ | 1, 11/11 ✓ |
| (C) emüle INT8 ↔ FP32 argmax uyumu, n=258 (≥ 0,99) | **0,9574** ✗ | **0,9767** ✗ |
| Paketlenen tohum (en yüksek val F1) | 1 (0,9443) | 1 (0,9376) |

- **Seçilen aday yok → sonuç olumsuz.** Kurala göre isteğe bağlı model klasörü (`model_genis/`) eklenmedi.
- Okuma: genişletme doğrulukta ve sağlamlıkta geri kalmadı (iki aday da üç ölçüde referansın üstünde), ama INT8
  derlemesi FP32 kararlarını jüri modeli kadar korumadı (jüri modeli aynı denetimde 0,9922). Uyumsuzluklar sınıf
  sayılarında normal ↔ anormal titreşim arasında; darbe sınıfı sayısı değişmiyor. Bu çalışma nedenini ayırmaz
  (kalibrasyon, katman başına nicemleme, 16 bit gibi seçenekler denenmedi; ön kayıt derleme ayarlarını sabitledi).
- (D) kartta ölçülmedi. Kart betiği `scripts/board_wide_model_check.sh` hazır; paket listesi `"bilgi_amacli": true`
  taşıdığı için kartta yapılacak ölçüm yalnızca bilgidir ve bu sonucu değiştirmez. Betik ARM64 konteynerde gerçek
  paketle kuru çalıştırıldı (ham çıktılar `kuru_calistirma_arm64/`; kart sonucu değil).

### Plandan sapmalar

1. **Kart betiğinin "bilgi amaçlı" kipi sonuçtan sonra eklendi** (commit 9b9b683): ön kayıt "A–C geçmezse kart
   betiği yine hazırlanır, ölçüm bilgi amaçlıdır" diyordu; bunu dosyalarda açıkça göstermek için paket listesine
   `bilgi_amacli` alanı ve kararda etiket eklendi. Kural D'nin kendisi (eşikler, ölçüm) değişmedi.
2. **Kart paketi iki adayı birden taşır** (aday anahtarı E09w2, MAC'i en az olan): seçilen aday olmadığı için D'nin
   bilgi amaçlı ölçümü iki aday için de yapılır (gecikme, uyum ve kural D kararı: `karar_E09w2.json`,
   `karar_E09w4.json`; `karar.json` paket listesindeki aday E09w2'nin kopyası); jüri modeli çapa olarak ölçülür.
3. **E08yfw sağlamlığı aynı ortamda yeniden hesaplandı** (bilgi amaçlı, karara girmez): kayıtlı değerlerle fark 0,0
   (`saglamlik.json` → `e08yfw_yeniden_hesap`). Kural referansı ön kayıttaki gibi kayıtlı değerlerdir.
4. **Eğitim konteynerine yalnızca `train`/`val` dosyaları bağlandı** (test dosyası sunucudaki veri klasöründen
   kopyalanmadı); ön kayıttaki "test kullanımı yok" kuralının uygulanış biçimidir, protokolü değiştirmez.
5. **Eğitim koşularında kod commit'i kaydedilmedi.** Kod konteynere `.git` olmadan kopyalandığı için altı aday
   koşusunun `run.json` dosyasında `git_sha`/`git_commit` = `unknown`. Sıra yalnızca dosya zaman damgalarıyla
   destekleniyor: ön kayıt commit'i 20:04:37 (+03:00); E09w4 koşularının `run.json`'u 20:19:43–44, `train_seconds`
   882–883 → başlangıç ≈ 20:05:00–01; E09w2 koşuları ≈ 20:19:49'da başladı. Arada ~20 s var ve hiçbir artefakt kodu
   b9f7241'e bağlamıyor; sunucudaki kod kopyası da artık yok. `training/train.py`, `training/run_experiments.py`,
   `training/tinymotionnet.py` ve kural A/C kodu (`training/wide_model.py` içindeki eşikler ve `rule_a`/`rule_c`)
   b9f7241 ile sonuç commit'i b23d9e3 arasında değişmedi (`git diff b9f7241 b23d9e3 -- training/`: yalnızca
   `wide_model.py`'de paket/bilgi kipi eklemeleri; `train.py`'deki tek sonraki değişiklik aşağıdaki commit
   yedeğidir), dolayısıyla kuralın sonradan ayarlandığına dair bir iz yok; ama bu bir kanıt değil, zayıf bir
   kayıttır. Sonraki koşular için `training/provenance.py` ve `train.py`, git yoksa commit'i
   `TINY_AERO_GIT_COMMIT` ortam değişkeninden alır (`docker run -e TINY_AERO_GIT_COMMIT="$(git describe --always
   --dirty --abbrev=40)" ...`).
6. **Kuru çalıştırma kaydı yenilendi.** İlk kuru çalıştırmanın kaydı ham çıktılardan elle derlenmiş bir özetti
   (ham dosyalar saklanmamıştı) ve o sürümde betik kuru çalıştırmada da paketi siliyordu. Betik düzeltildikten sonra
   (kuru çalıştırmada paket hiç silinmez; her aday için kural D kararı) kuru çalıştırma aynı paketle yeniden yapıldı
   ve betiğin ham çıktıları değiştirilmeden `kuru_calistirma_arm64/` altına alındı; elle yazılmış özet kaldırıldı.
