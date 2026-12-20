# ADR-0028: Geniş model için INT8 kalibrasyon ızgarası (ön kayıt)

- Durum: Kabul; sonuç **olumsuz** (12 hücrenin hiçbiri S1'de 0,99 uyumu geçmedi; model klasörü eklenmedi).
  **G1–G5 hücreleri adaylar için derlenmeden ve emüle edilmeden önce yazıldı** (2026-12-15). G0 yeni bir hücre
  değildir: ADR-0026'nın ayarıdır ve S1 sonucu (0,9574 / 0,9767) bu takibin nedeni olarak zaten biliniyordu; G0
  yalnızca yeniden üretim kontrolüdür. "Karar" bölümü sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç" bölümündeki
  "Plandan sapmalar"da gerekçesiyle yazılır.
- İlgili: [ADR-0026](0026-wide-model-accelerator.md) (geniş model; sonuç **olumsuz**, (C) INT8 uyumu geçmedi),
  [ADR-0025](0025-tidl-scaling.md) (TIDL ↔ CPU kesişimi), [ADR-0012](0012-board-day-adaptation.md) (jüri modeli
  `model/` değişmez).
- Sonuç dosyaları (kart dışı): `benchmarks/dogrulama_2026-12-16/genis_model_kalibrasyon/`. Kart (yalnızca
  doğrulanırsa): `benchmarks/o1_<tarih>/genis_model_kalibrasyon/`.

## Bağlam ve dürüst çerçeve

ADR-0026'da iki geniş aday (E09w2: 32-64-128, E09w4: 64-128-256; ikisi de paketlenen tohum 1, yalnızca eğitim
bölmesiyle eğitildi) doğrulukta (A) jüri tarifini geçti (val macro F1 0,9293 / 0,9314 ↔ 0,9186), ama (C) INT8
emülasyon uyumunda kaldı: `val_emul_258` üzerinde emüle INT8 ↔ FP32 argmax uyumu 0,9574 / 0,9767 < 0,99 (jüri
modeli aynı denetimde 0,9922). ADR-0026 derleme ayarlarını jüri modeliyle aynı sabitlemişti (64 kare,
`calibration_iterations=5`, `accuracy_level=1`, 8 bit).

**Bu ADR, ADR-0026'nın başarısızlığı görüldükten SONRA tasarlanmış bir takip çalışmasıdır.** ADR-0026'nın kararı
olumsuz kalır ve yeniden yazılmaz. ADR-0028 ayrı bir denemedir: kendi sabit ızgarası, kendi seçim kümesi (S1) ve
ondan ayrık, tek bakışlık bir doğrulama kümesi (S2) vardır. Gerekçe: S1 (`val_emul_258`) ADR-0026'da görülmüş ve
aynı kümede birçok derleme ayarını deneyip en iyisini seçmek "çatallanan yollar" yanlılığı doğurur; S2 bu yüzden
seçimden sonra yalnızca bir kez, yalnızca seçilen hücre için bakılır. Ağırlıklar, eğitim ve adaylar değişmez
(yeniden eğitim yok); yalnızca TIDL derleme/nicemleme ayarları değişir.

## Genel kurallar

- **Jüri modeli değişmez.** `model/`, `test-seti/`, `degerlendir.sh`, `olcum/`, varsayılan model klasörü, sensör
  zinciri ve arka uç politikası bu çalışmada değişmez.
- **Test kullanımı: yok.** `test.npz`, test uçuşları ve `test-seti/` hiçbir adımda okunmaz. Kalibrasyon yalnızca
  **eğitim** bölmesinden, S1/S2 yalnızca **doğrulama** bölmesinden.
- Derleme ve emülasyon yalnızca derleme sunucusunda Docker içinde: imaj `tiny-aero-tidl:11_00_06_00-93142dc542b6`
  (edgeai-tidl-tools `11_00_06_00`, `c7x_firmware_version=11_00_00_00`, jüri modeliyle aynı), `--cpus=4`,
  `--network=none`; geçici klasörler iş bitince silinir. Ağırlıklar, derleme çıktıları ve npy kümeleri repoya
  girmez (`~/code/tiny-aero-data/adr28/`); repoya yalnızca küçük özetler girer.

## Seçenek araştırması (ön kayıttan önce, aday derlemesi yok)

İmajda edgeai-tidl-tools belgeleri yok; seçenek adları imajdaki içe aktarıcı kitaplığından
(`tidl_tools/tidl_model_import_onnx.so`, `advanced_options:` dizgileri) okundu ve **eğitilmemiş, rastgele
ağırlıklı aynı mimarideki bir sonda modelle** (32-64-128, `torch.manual_seed(0)`, rastgele kalibrasyon, emülasyon
yok) derlenip derleme günlüğünün başlığı ve `bufinfolog_0.csv` ile doğrulandı. Aday ağırlıkları bu adımda
kullanılmadı; sondanın hiçbir sayısı karara girmez.

| Seçenek | Doğrulama (sonda) | Kullanım |
|---|---|---|
| `advanced_options:calibration_frames` | 510 kabul, günlük `num_frames_calibration = 510` (75,6 s) | G1–G5 |
| `advanced_options:calibration_iterations` | 25 kabul, günlük `bias_calibration_iterations = 25` | G1–G5 |
| `accuracy_level=1` | günlük `tidl_calibration_accuracy_level = 7` (yanlılık kalibrasyonu açık; ADR-0026 de böyleydi) | G0, G1, G3–G5 |
| `accuracy_level=9` + `advanced_options:activation_clipping=1`, `weight_clipping=1`, `bias_calibration=1`, `channel_wise_quantization=1` | günlük seviye **15** (kanal başına ağırlık biti eklendi); `channel_wise_quantization=0` ile 7 | G2 |
| `advanced_options:output_feature_16bit_names_list`, `advanced_options:params_16bit_names_list` | adlar **TIDL katman çıktıları** olmalı: `/features/features.0/act/Relu_output_0,logits` ile katman çıktısı 2 bayt/öğe oldu; ONNX `Conv`/`Gemm` düğüm adlarıyla etkisiz kaldı (1 bayt) | G3, G4 |
| `tensor_bits=16` | tüm katmanlar 2 bayt/öğe | G5 |
| `advanced_options:quantization_scale_type` | kitaplıkta var (0, 1, 3, 4); denenmedi | kullanılmaz |
| `advanced_options:mixed_precision_factor` | kitaplıkta var; otomatik katman seçimi sayılabilir bir "16 bit katman sayısı" vermediği için | kullanılmaz |

Tüm sonda derlemeleri 1 alt-graf, 11/11 düğüm C7x'te bitti.

## Karar (protokol, değiştirilmez)

### Adaylar ve sıra

ADR-0026'nın paketlenmiş adayları, değiştirilmeden: **E09w2** (tohum 1, 1.614.208 MAC) ve **E09w4** (tohum 1,
6.112.000 MAC). Aday sırası ADR-0026'daki gibi MAC'e göre (önce E09w2).

### Kümeler (`training/int8_calib_grid.py sets`)

- **Kalibrasyon (eğitim bölmesi):** `training/package_model.py` tarifi (`default_rng(7)`; sınıf 0 ve 1'den sınıf
  başına `per_class` pencere, yerine koymadan; sonra `per_class` rastgele eğitim penceresine darbe eklenir;
  adayın normalizasyonu; karıştırma). `calib_120` = `per_class=40` (ADR-0026 dosyasıyla bayt bayt aynı,
  denetlendi); `calib_510` = `per_class=170`.
- **S1 (seçim):** `val_emul_258` (`training/make_val_emul.py`: `default_rng(11)`, doğrulama bölmesinden sınıf
  başına 86). ADR-0026 dosyasıyla bayt bayt aynı (SHA256 `129fddc4…`).
- **S2 (doğrulama, tek bakış):** doğrulama bölmesinde S1'de **olmayan** pencerelerden, sınıf sırasıyla sınıf
  başına 170, `default_rng(28)`, yerine koymadan → 510 pencere; S1 ile kesişim 0 (kodda denetlenir). SHA256
  `a24f68e5…` (iki adayın ve jüri modelinin normalizasyon istatistikleri aynı olduğu için üçünde aynı).

### Izgara (aday başına 6 hücre)

Ortak: batch 1, `c7x_firmware_version=11_00_00_00`, `add_data_convert_ops=3`, `--deny-op` yok,
`training/tidl/run_on_host.sh` (değişmeyen derleme betiği `compile_tidl.py`).

| Hücre | Kalibrasyon | Kare | `calibration_iterations` | `accuracy_level` | Ek seçenek | 16 bit katman |
|---|---|---|---|---|---|---|
| G0 | `calib_120` | 64 | 5 | 1 | – (ADR-0026'nın yeniden üretimi) | 0 |
| G1 | `calib_510` | 510 | 25 | 1 | – | 0 |
| G2 | `calib_510` | 510 | 25 | 9 | `activation_clipping=1`, `weight_clipping=1`, `bias_calibration=1`, `channel_wise_quantization=1` | 0 |
| G3 | `calib_510` | 510 | 25 | 1 | 16 bit öznitelik + parametre: ilk evrişim (`/features/features.0/act/Relu_output_0`) ve son doğrusal katman (`logits`) | 2 |
| G4 | `calib_510` | 510 | 25 | 1 | 16 bit öznitelik + parametre: üç evrişim ve son doğrusal katman | 4 |
| G5 | `calib_510` | 510 | 25 | 1 | `tensor_bits=16` (tüm katmanlar) | tümü |

Hücre tanımları kodda tek yerdedir (`training/int8_calib_grid.py` → `GRID`) ve testlerle sabitlenir. 16 bit
ayarların gerçekten uygulandığı `bufinfolog_0.csv`'den (katman başına çıktı bayt/öğe) raporlanır; bilgi amaçlıdır.

### Kural

1. **Hücre geçer** ⇔ derleme raporunda **1 alt-graf**, **tüm düğümler C7x'te** (devredilmeyen düğüm yok), x86
   emülasyonunda da 1 alt-graf/tam devretme **ve** emüle INT8 ↔ FP32 (CPU) argmax uyumu **S1'de ≥ 0,99**
   (n=258: en az 256/258).
2. **Aday içi seçim:** geçen hücreler arasından en az 16 bit katmanlı olan; eşitlikte S1 uyumu en yüksek olan;
   yine eşitlikte ızgara sırasında önce gelen.
3. **Adaylar arası seçim:** geçen hücresi olan ilk aday (önce E09w2, sonra E09w4). Hiçbir adayın hiçbir hücresi
   geçmezse sonuç **olumsuz**.
4. **Doğrulama (S2, tek bakış):** yalnızca seçilen (aday, hücre) için, aynı derleme artefaktlarıyla (yeniden
   derleme yok) S2 emülasyonu; uyum **≥ 0,99** (n=510: en az 505/510) ve 1 alt-graf/tam devretme. Geçmezse paket
   sonucu **olumsuz**; ikinci bir hücre ya da aday S2'de denenmez.
5. **Bilgi (karara girmez):** her hücre için S1'de FP32 ve emüle INT8 macro F1 (doğrulama etiketleri), seçilen
   hücre için S2'de de; jüri modelinin **gönderilen** TIDL artefaktları (`model/tidl/`, yeniden derlenmeden) aynı
   emülasyonla S1 ve S2'de (uyum ve macro F1).

### Kart kuralı D (sonra, yalnızca doğrulanırsa)

ADR-0026 ile aynı: batch 1, **boşta**, `scripts/tidl_perf.py` yöntemiyle **TIDL p50 < CPU p50** (kesin küçük) ve
kartta TIDL ↔ CPU **argmax uyumu ≥ 0,98**, kartla gönderilen 258 doğrulama penceresinde (S1). 16 bit katmanlar
TIDL'i yavaşlatabilir; D'nin geçeceği varsayılmaz. Bir TIDL ölçümü yalnızca oturumda `TIDLExecutionProvider`
etkinse ve kart bir O1 ise geçerlidir; kuru çalıştırma (`--dry-run`) hiçbir zaman D sonucu değildir.

### Sonucun kullanımı

- **Her durumda jüri varsayılanı değişmez.**
- **S2 doğrularsa:** seçilen aday ve hücre **isteğe bağlı** model klasörü olarak eklenir:
  `takimlar/0rce/model_genis/` (ONNX + seçilen hücrenin TIDL artefaktları + manifest + SHA256 listesi; yalnızca
  sınıflandırma: hasar şiddeti başı, OOD ve sağlık kalibrasyonu yok), mevcut `--model-dir` /
  `TINY_AERO_MODEL_DIR` mekanizmasıyla yüklenir. README'si "kartta doğrulanmadı" der; D ölçülene kadar
  hızlandırıcı kazancı iddia edilmez. Kart betiği repodaki `model_genis/` ile D'yi ölçecek biçimde hazırlanır ve
  ARM64 konteynerde `--dry-run` ile denenir. D geçmezse klasör bir sonraki commit'te kaldırılır.
- **S2 doğrulamazsa ya da seçilen hücre yoksa:** olumsuz sonuç raporlanır, model klasörü eklenmez.

## Sonuç (2026-12-15): olumsuz; hiçbir hücre S1'i geçmedi, model klasörü eklenmedi

Kaynak: [`benchmarks/dogrulama_2026-12-16/genis_model_kalibrasyon/`](../../benchmarks/dogrulama_2026-12-16/genis_model_kalibrasyon/README.md)
(`karar.json`, `secim_s1.json`, `kumeler.json`, `derleme/`). Derlemelerin ön kayıt commit'i 1932544'ten sonra
koşulduğunun kanıtı zayıftır (bkz. "Plandan sapmalar" 4). Test verisi okunmadı; `model/`, varsayılan model klasörü, sensör zinciri ve arka uç politikası değişmedi.
Her hücrede derleme ve emülasyon 1 alt-graf, 11/11 düğüm C7x'te.

| Hücre | E09w2 S1 uyum (n=258) | E09w4 S1 uyum (n=258) |
|---|---|---|
| G0 (ADR-0026) | 0,9574 (247) | 0,9767 (252) |
| G1 (510 kare, 25 yineleme) | 0,9186 (237) | 0,9225 (238) |
| G2 (G1 + kanal başına ağırlık) | 0,9186 (237) | 0,9225 (238) |
| G3 (G1 + ilk evrişim ve doğrusal 16 bit) | 0,8992 (232) | 0,9264 (239) |
| G4 (G1 + üç evrişim ve doğrusal 16 bit) | 0,8992 (232) | 0,9264 (239) |
| G5 (G1 + `tensor_bits=16`) | 0,9070 (234) | 0,9264 (239) |
| Eşik | ≥ 0,99 (256/258) | ≥ 0,99 |

- **Seçilen hücre yok → sonuç olumsuz.** Kural 4 gereği S2'ye adaylar için hiç bakılmadı; `model_genis/`
  eklenmedi; kart kuralı D ölçülmeyecek ve kart betiği değiştirilmedi.
- G0, ADR-0026'nın emülasyon çıktılarını birebir yeniden üretti (en büyük/ortalama fark, sınıf sayıları, uyum).
- **Izgaranın etkin ayrımı altı ayardan azdı** (sonuçtan sonra ölçüldü; karar değişmez):
  - G2'nin emüle çıktıları iki adayda da G1'inkilerle **bayt bayt aynı** (`s1_tidl.npy`, `cmp`; `net.bin` boyutu da
    aynı), oysa derleme günlüğü seviye 15 diyor. Kanal başına ağırlık seçeneği bu araç zinciri/modelde etkisizdi;
    G2 kanal başına nicemlemeye karşı bir kanıt **değildir**, yalnızca G1'in tekrarıdır.
  - `bufinfolog_0.csv`'de ölçülen 16 bit katman sayısı G3'te 5 (plan 2), G4'te 8 (plan 4); G5'te de 8. Yani G4 bit
    genişliklerinde G5'e eşit (`net.bin` boyutu da aynı); emüle çıktıları ise bayt bayt aynı değil. Izgara
    tablosundaki 2 / 4 plandır; ölçülen değerler `karar.json`'da.
- Okuma (karara girmez; neden ayrılmadı): G1–G5'in her biri G0'a göre **üç şeyi birden** değiştirir: kalibrasyon
  kümesi (`calib_510`), kare sayısı (510) ve 25 yanlılık kalibrasyonu yinelemesi. Tam 16 bit (G5) bile 0,907 /
  0,926'da kaldı ve 16 bit hücrelerde ortalama mutlak logit farkı 0,373–0,525, G0'ın 8 bitinde 0,292 / 0,203.
  G1–G5'in hepsi aynı sapmayı gösteriyor: emüle INT8 sınıf 0'ı 98–103 kez tahmin ediyor (FP32 78 / 81, G0 89 / 87).
  Bu örüntü, uyumsuzluğun 8 bit çözünürlüğünden çok **yanlılık kalibrasyonu yinelemeleri ya da `calib_510`
  bileşimi**nden gelebileceğini gösterir; G0 kalibrasyonuyla 16 bit hücre olmadığı için bu açıklama ile
  kalibrasyondan türeyen etkinlik aralıkları (kırpma/doyma) açıklaması bu çalışmada **ayrılamaz**, ikisi de
  denenmedi. Bu ızgarayla geniş adaylar TIDL'de FP32 kararlarını jüri modeli kadar korumuyor.
- Bilgi: emüle INT8 − FP32 macro F1 (S1, doğrulama etiketleri) G0'da +0,012 / +0,016, 16 bit hücrelerde
  E09w2 G3/G4 −0,017, G5 −0,016; E09w4 G3–G5 +0,003. Jüri modelinin gönderilen artefaktları aynı emülasyonda S1 0,9922 (256/258), S2
  **0,9882 (504/510)** (komut ve günlükler `derleme/jury/`; bkz. "Plandan sapmalar" 5): jüri modeli de S2 eşiğinin (505/510) altında kalıyor. Eşik ön kayıtta sabitlendiği için
  değiştirilmedi; adaylar S1'de kaldığı için sonucu etkilemez, ama ileride benzer bir kuralın S2 eşiği jüri
  modelinin kendi uyumuna göre seçilmelidir.

### Plandan sapmalar

1. **Izgara sürücüsündeki bir kabuk hatası:** ilk koşuda yalnızca G0 hücreleri çalıştı (`while read` döngüsünde
   `ssh` standart girdiyi tüketti); G1–G5 aynı komutlarla `< /dev/null` eklenerek yeniden başlatıldı. Hiçbir
   hücre iki kez koşulmadı ya da değiştirilmedi; G0 sonuçları ilk koşudandır.
2. **Seçenek sondası** ön kayıttan önce eğitilmemiş bir modelle yapıldı (yukarıda "Seçenek araştırması"); aday
   ağırlıklarıyla değil. Bu bir sapma değil, kayıt içindir.
3. Izgara, kümeler ve kural ön kayıttaki gibi uygulandı; sonuçlardan sonra ek aday hücresi denenmedi.
4. **Zamanlama kanıtı zayıf (inceleme sonrası not).** Ön kayıt commit'i 1932544: 2026-12-15 21:36:56 (+03:00).
   Yerel `commands.txt` 21:35:21 tarihli (commit'ten önce yazıldı, koşulmadı). İlk G0 çıktıları yerelde 21:37:21
   (E09w2) ve 21:37:31 (E09w4) tarihli, yani commit'ten yalnızca 25–35 s sonra; derleme süreleri kısa (G0:
   5,2 s / 9,5 s, `compile_report.json` → `timings_s`). Koşu günlüklerinde ve `stream_*.txt`'de başlangıç zamanı
   yok, konteyner başlama zamanları arşivlenmedi; `stream_*.txt` yalnızca G1–G5'in yeniden başlatılmasını
   içerir, G0'ın ilk başlatılışı (ve sapma 1'deki `ssh` hatası) kayıtlı değildir. Bu yüzden "1932544'ten sonra
   derlendi" yalnızca dosya zamanlarına ve kısa süreye dayanır, gösterilemez. G0'ın sonucu zaten bilindiği için
   protokol zarar görmedi; G1–G5 G0'dan sonra koşuldu. Düzeltme: `training/tidl/run_on_host.sh` artık her koşunun
   UTC başlangıç/bitişini `<çıktı>/run_times.txt`'ye yazar ve yerel `ssh` çağrısı `< /dev/null` ile çalışır.
5. **Jüri modeli emülasyonunun kaynak izi (inceleme sonrası).** İlk jüri koşusunun (S1/S2) komut satırı ve günlüğü
   arşivlenmemişti. Aynı imaj, aynı gönderilen `model/tidl/` artefaktları ve aynı S1/S2 dosyalarıyla
   `derleme/jury/run_jury_emul.sh` üzerinden yeniden koşuldu (2026-12-15 19:09Z); `s1/s2_{cpu,tidl}.npy` ilk
   koşuyla **bayt bayt aynı**, raporlar zamanlama alanları dışında aynı. Komut (`komut.txt`), günlükler
   (`jury.run.log`, `emulate.log`, `emulate_s2.log`) ve zamanlar (`zamanlar.txt`) `derleme/jury/`'de.
6. **Seçenek sondasının kanıtı arşivlenmedi.** "Seçenek araştırması" tablosundaki sonda günlükleri,
   `bufinfolog_0.csv` dosyaları ve sonda betiği/tohumu ne repoda ne veri klasöründe saklandı; sondanın eğitilmemiş
   bir modelle yapıldığı ve aday ağırlıklarının kullanılmadığı iddiası bu yüzden doğrulanamaz. Seçeneklerin aday
   hücrelerindeki etkisi ise bağımsız olarak arşivlidir (`secim_s1.json`: G2 günlükte seviye 15; G3/G4/G5'te
   katman başına bayt/öğe). Sonda sonradan yeniden koşulmadı (yeni bir koşu ilkini kanıtlamaz).
7. **S2'nin ayrıklığı yalnızca indeks düzeyinde (inceleme sonrası not).** S2, S1 ile pencere indeksinde ayrıktır
   ama aynı doğrulama kayıtlarının örtüşen kayan pencerelerinden gelir: 510 S2 indeksinin 62'si bir S1
   indeksine bitişiktir (51'i aynı sınıf grubunda) ve ham örnek paylaşabilir. S2 bu yüzden S1'den bağımsız bir
   doğrulama kümesi değildir; test bölmesinden (ayrı uçuşlar) ise ayrıktır. Bu çalışmada S2'ye adaylar için hiç
   bakılmadığından etkisi yalnızca iddiayla sınırlıdır; ileride S2, herhangi bir S1 penceresiyle örtüşen
   pencereler dışlanarak kurulmalıdır.
