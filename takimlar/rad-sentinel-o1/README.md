# RAD-SENTINEL O1

RAD-SENTINEL O1, sıcaklık, bağıl nem ve atmosfer basıncı kayıtlarını altışar gözlemlik pencerelerde inceler. Her pencere için beş kayıt bütünlüğü sınıfından birini ve sınıf skorlarını üretir. Model çevrimdışı çalışır.

> **Gerçek donanım doğrulaması bekleniyor.** Bu sürümde kaynaklar sentetik simülasyon ve onun CSV/JSON kayıtlarıdır. PC üzerinde CPU çıkarımı, web paneli ve jüri betiği sınandı. Fiziksel sensör bağlantısı, O1 çalıştırması, TIDL derlemesi, bağımsız jüri ölçümü ve canlı demo henüz tamamlanmadı.

[Kurulum](#kurulum-ve-çalıştırma) · [Panel](#çevresel-izleme-paneli) · [Model kartı](#model) · [Sonuçlar](#sonuçlar) · [Gemstone O1](#gemstone-o1-üzerinde-çalıştırma) · [Teslim durumu ve dosya listesi](docs/release_status.json)

## Problem ve kullanım senaryosu

Bir kayıt dizisindeki atlama, tekrar, biçim bozukluğu veya saat uyumsuzluğu daha sonraki analizleri etkileyebilir. Örneğin sıra numaraları 1, 2, 4 şeklinde ilerliyorsa kullanıcıya gözlem dizisindeki boşluğu incelemesi için bir sınıflandırma sunulur. Yerel çıkarım, ağ bağlantısının olmadığı bir istasyonda kayıtları dışarı göndermeden izlemeyi hedefler.

Ham ölçüm korunmalıdır. Sınıflandırma ayrı bir çıktıdır. Kaydı otomatik geçersiz saymaz, düzeltmez, silmez veya eksik ölçümün yerine yeni bir sayı koymaz. Sistem fiziksel çevre güvenliği, sağlık veya radyolojik risk değerlendirmesi yapmaz. Kaynak veya nükleer faaliyet tespiti kapsam dışıdır.

### Sistem mimarisi

```mermaid
flowchart TD
    S["Çevresel veri kaynağı<br/>Sentetik simülatör veya CSV / JSON"] --> A["Veri alımı"]
    A --> W["Kayan pencere · 6 gözlem"]
    W --> F["Özellik çıkarımı · 6 × 11"]
    F --> P["Ön işleme · 1.0.0"]
    P --> E["ONNX çıkarım motoru"]
    E --> C["CPU sağlayıcısı"]
    E --> T["Deneysel TIDL sağlayıcısı<br/>Fiziksel kartta doğrulanmadı"]
    C --> R["Sınıflandırma sonucu"]
    T -.-> R
    R --> O["Konsol"]
    R --> J["JSONL"]
    R --> D["Yerel izleme paneli"]
    R --> V["Jüri değerlendirmesi"]
    Q["Bağımsız CSV başına tek pencere"] --> F
```

[Akış yöneticisi](src/application/inference_orchestrator.py) tek bir model oturumuna sırayla pencere iletir. [Jüri değerlendiricisi](evaluation/jury_evaluator.py) her CSV için ayrı bir pencere kurar. İki yol aynı özellikleri, ön işlemeyi ve model sağlayıcısını kullanır. Jüri etiketleri yalnızca skorlama aşamasına girer. Panel gözlemleri ve modelden gelen sonuçları gösterir.

## Donanım düzeneği

Hedef T3 Gemstone O1 (Texas Instruments AM67A, ARM64), T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04), Python 3.10 ve `t3-gem-o1-edgeai` 11.0 ile ONNX Runtime/TIDL ortamıdır. Fiziksel kart henüz yok. Sensör modeli ve bağlantı yöntemi seçilmedi.

Takımın çalışma profilleri [simülasyon](configs/simulation.json), [tekrar oynatma](configs/replay.json) ve [donanım](configs/hardware.json) olarak ayrılır. Tekrar oynatma kaydın özgün kaynağını korur. Donanım profilinde okuma isteği, sürücü uygulanana kadar `NotImplementedError` üretir.

Paylaşımlı uzak O1 erişimi ile fiziksel veri alımı ayrı gereksinimlerdir. Bu sürümde sensör sürücüsü, bağlantı şeması veya gerçek düzenek fotoğrafı yoktur. Aşağıdaki panel ekran görüntüsü PC'de sentetik veriyle alınmıştır.

## Kurulum ve çalıştırma

### Bilgisayarda hızlı başlangıç

Python 3.10 x64 ve jüri betiği için Bash gerekir. Windows'ta Git for Windows içindeki Bash kullanılabilir. Her ortam için ayrı bir sanal ortam açın. İlk paket kurulumu dışında çıkarım için ağ gerekmez. Aşağıdaki komutları depo kökünden başlatın.

**Ubuntu 22.04 veya WSL2**

```bash
cd takimlar/rad-sentinel-o1
python3.10 -m venv .venv-wsl
source .venv-wsl/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -B -m runtime health --format jsonl
python -B -m runtime simulate --seed 42 --once
```

**Windows PowerShell**

```powershell
Set-Location -LiteralPath takimlar/rad-sentinel-o1
py -3.10 -m venv .venv-win
.\.venv-win\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-win\Scripts\python.exe -m pip check
.\.venv-win\Scripts\python.exe -B -m runtime health --format jsonl
.\.venv-win\Scripts\python.exe -B -m runtime simulate --seed 42 --once
```

Aşağıdaki PC komutlarında çalışma dizini takım klasörüdür. Windows'ta sanal ortamı etkinleştirmediyseniz `python` yerine `.\.venv-win\Scripts\python.exe` kullanın. `health` model özetini, ön işlemeyi, tensör sözleşmesini ve tek bir sentetik pencerenin sonlu çıktılarını doğrular. `info` model bilgilerini çıkarım yapmadan gösterir.

### Gerçek zamanlı çıkarım

```bash
python -B -m runtime info
python -B -m runtime health --format jsonl
python -B -m runtime simulate --seed 42 --once
python -B -m runtime simulate --seed 42 --count 60 --format jsonl
python -B -m runtime simulate --seed 42 --count 60 --interval 1 --realtime
python -B -m runtime simulate --seed 42 --continuous --realtime
```

`--count` alınan kayıt sayısını sınırlar. Simülasyon varsayılan olarak 60 kayıtta durur. `--once` ilk tam pencerede, `--continuous` Ctrl+C ile biter. İlk beş kayıtta tahmin üretilmez. Altıncı kayıttan itibaren son altı gözlem için varsayılan olarak her adımda bir tahmin alınır. Böylece 60 kayıttan 55 sonuç çıkar. `--stride 2` her iki yeni gözlemde bir pencere üretir.

`--format jsonl` ile standart çıktıda satır başına bir JSON nesnesi yer alır. Hatalar ve `--log-level INFO` ile açılan sayaç özeti stderr'e gider. Geçersiz girdi akışı durdurur. Daha önce üretilmiş sonuçlar korunur. `timestamp_utc` işlem zamanını, `window_end_timestamp` son kaydın özgün zamanını gösterir. `confidence` en yüksek softmax skorudur. Kalibrasyon yapılmadı. `valid_record` fiziksel çevrenin güvenli olduğunu göstermez.

`--config` ile isteğe bağlı bir JSON nesnesi verilebilir. Örneğin `{"stride":2,"max_records":60,"output_format":"jsonl","log_level":"INFO"}`. Diğer alanlar `model_path`, `metadata_path`, `preprocessing_path`, `execution_provider`, `artifacts_path`, `window_size` ve saniye cinsinden `interval` değeridir. Dosya içindeki yollar ayar dosyasına göredir. Komut satırındaki `--model`, `--metadata`, `--preprocessing`, `--provider`, `--artifacts` ve `--window-size` dahil açık seçenekler önceliklidir. Bu model tam altı gözlem gerektirir. Varsayılan sağlayıcı `CPUExecutionProvider` olarak kalır.

### Çevresel sensör simülatörü

Komutları `takimlar/rad-sentinel-o1/` içinde çalıştırın. Simülatör Python 3.10 standart kütüphanesini kullanır. Kart, sensör, internet veya model gerekmez. Windows'ta sanal ortam etkin değilse `python` yerine `py -3.10` kullanabilirsiniz.

İlk örnek, aynı sentetik akışın özgün ve hata eklenmiş sürümlerini hem CSV hem JSON olarak kaydeder. Her çalıştırma için yeni bir çıktı dizini seçin. Program mevcut çıktıları değiştirmez.

```bash
python -B -m simulation generate --seed 42 --count 12 --format both --output-dir simulation-output/demo --fault missing:3 --fault duplicate:5 --fault wrong_type:7 --fault timestamp:9
python -B -m simulation replay simulation-output/demo/simulated.csv
python -B -m simulation replay simulation-output/demo/simulated.json
```

| Çıktı | İçerik |
| --- | --- |
| `original.csv`, `original.json` | Hata uygulanmadan önceki sentetik kayıtlar |
| `simulated.csv`, `simulated.json` | Seçilen hatalar uygulandıktan sonraki sentetik kayıtlar |
| `manifest.json` | Seed, UTC başlangıcı, örnek aralığı, özgün ve işlenmiş kayıt sayıları, uygulanan hata planı |

Her satırda `data_origin` değeri `synthetic` olur. `sequence` özgün sıra numarasıdır. `sensor_id`, ofsetli `timestamp`, `temperature_c` (°C), `humidity_pct` (%), `pressure_hpa` (hPa), `device_status` (`ok` veya `low_battery`) ve `source_status` (`online` veya `delayed`) aynı örneğe aittir. Durumlar da sentetiktir. Simülatör yalnızca çevresel yazılım testleri içindir.

Varsayılan başlangıç `2026-01-01T00:00:00Z`, örnek aralığı 1 saniye, özgün örnek sayısı 60'tır. `--start` için saat dilimi belirtin. Seed, başlangıç, aralık, sayı ve hata planı aynıysa kayıtlar tekrarlanabilir. `--format csv` veya `--format json` tek biçim seçer. Hata seçilmezse iki sürüm aynı kayıtları içerir.

| Seçenek | Yalnızca işlenmiş akışta oluşan değişiklik |
| --- | --- |
| `--fault missing:3` | 3. örnek atlanır. Sonraki sıra numaraları korunur. |
| `--fault duplicate:5` | 5. örnek aynı zaman ve sıra numarasıyla iki kez yazılır. |
| `--fault wrong_type:7` | 7. örneğin sıcaklığı sayı yerine `"invalid"` metni olur. |
| `--fault timestamp:9` | 9. örneğin zamanı iki örnek aralığı kadar geriye kayar. |

Her hatayı farklı bir özgün sıra numarasına uygulayın. Örnekte işlenmiş sıra `1, 2, 4, 5, 5, 6, 7, 8, 9, 10, 11, 12` olur. Dosyadan oynatma girdiyi sıralamaz, düzeltmez veya tekilleştirmez.

Aşağıdaki komutlar aynı sentetik kayıtları bu kez ONNX motoruna iletir.

```bash
python -B -m runtime replay --input simulation-output/demo/simulated.csv
python -B -m runtime replay --input simulation-output/demo/simulated.json --format jsonl
python -B -m runtime replay --input simulation-output/demo/simulated.json --realtime --interval 0.01
python -B -m runtime benchmark --seed 42 --count 10000 --warmup 50 --format jsonl
```

<details>
<summary>Simülatörde zamanlama ve programatik çıkarım</summary>

**Gerçek zamanlı akış** için aşağıdaki komutlar altı sentetik örneği 250 ms aralıkla üretir ve oynatır. Son komut oynatmayı hızlandırır. Kayıtlı zaman damgaları değişmez.

```bash
python -B -m simulation generate --seed 7 --count 6 --start 2026-01-01T03:00:00+03:00 --interval 0.25 --realtime --output-dir simulation-output/live
python -B -m simulation replay simulation-output/live/original.csv --realtime
python -B -m simulation replay simulation-output/live/simulated.json --realtime --interval 0.1
```

Canlı üretim ve tekrar oynatma, standart çıktıya her satırda bir JSON nesnesi yazar. Dosyadaki JSON biçimi bir dizidir. `--realtime` verilmezse bekleme yapılmaz. Zamanlama özgün sıra numarasına dayanır. Atlanan adımların boşluğu korunur ve tekrarlar ek bekleme yaratmaz. Oynatma aralığı komut satırından veya aynı dizindeki `manifest.json` dosyasından alınır. Bu bilgiler yoksa 1 saniye kullanılır.

CSV satır satır, JSON dizisi nesne nesne okunur. Tek bir JSON kaydının üst sınırı 1.048.576 karakterdir. Yalnızca simülatörün kendi alanlarını ve `synthetic` etiketini taşıyan dosyalar kabul edilir. Bu biçimler takım içi denemeler içindir. Üretilen `simulation-output/` dizini Git dışında kalır ve yarışmanın `test-seti/` dizininden ayrıdır.

Takım dizininde Python 3.10 x64 ortamında `python -m pip install -r requirements.txt` çalıştırın. Kurulumdan sonra aşağıdaki örnek yerel [modeli](model/rad_sentinel.onnx), [model bilgilerini](model/metadata.json) ve [ölçekleri](configs/preprocessing.json) kullanır. Checkpoint, eğitim kümesi veya PyTorch gerekmez.

```python
from simulation.engine import EnvironmentalSensorSimulator
from src.application.window import EnvironmentalWindow
from src.domain import DataOrigin
from src.infrastructure.inference.onnx_engine import OnnxEngine

window = EnvironmentalWindow(
    observations=tuple(EnvironmentalSensorSimulator(seed=75).generate(6)),
    data_origin=DataOrigin.SIMULATED,
)
prediction = OnnxEngine().predict(window)
print("Sentetik pencere", prediction.class_label, prediction.logits)
```

Sağlayıcı `build_service(..., inference=OnnxEngine())` ile de kullanılabilir. Altı gözlem geliş sırasıyla 11'er özelliğe dönüştürülür. FP32 `features` girişi sabit `[1, 66]`, FP32 `logits` çıkışı `[1, 5]` boyutundadır. Sınıf en yüksek skorun indeksidir. Ham skorlar kalibre edilmiş olasılık değildir.

</details>

### Çevresel izleme paneli

```bash
python -m dashboard --provider cpu --host 127.0.0.1 --port 8080
```

Tarayıcıda [yerel paneli](http://127.0.0.1:8080) açın. Varsayılan mod `local`. Yalnızca `127.0.0.1` veya `localhost` kabul edilir. Durdur düğmesi akışı durdurur. Sunucuyu kapatmak için terminalde Ctrl+C kullanın. Sekmeyi kapatmak akışı durdurmaz.

![RAD-SENTINEL O1 çevresel izleme paneli. Windows CPU ve sentetik verilerle alınan gerçek Chrome ekran görüntüsü.](docs/dashboard_preview.png)

Bu ekran görüntüsü Windows PC'de çalışan sentetik bir oturuma aittir. Ham gözlemler ile tahminler aynı [runtime](runtime/runner.py) akışından alınır. [Panel bağdaştırıcısı](dashboard/sources.py) gözlemleri değiştirmeden iletir. Sınıf skorları ve süreler `ClassificationResult` içinden gelir. Tek model oturumu Python sürecinde çalışır. [Yerel HTTP sunucusu](dashboard/server.py) standart kütüphaneyi kullanır. HTML, CSS, JavaScript ve Canvas dosyaları projededir. İnternet, harici betik, Node.js veya ayrı bir web paketi gerekmez.

**Kullanım**

- Açılışta seed 42, bir saniye aralık ve 3.600 özgün kayıt ayarıyla sentetik akış başlar. İlk 60 gözlem beklemeden üretilir ve gerçekten işlenir. Kalan kayıtlar aynı üreteçle zamanlanır. Boş başlatmak için `python -m dashboard --provider cpu --idle` kullanın.
- **Simülasyon ayarları** ile seed (0–4294967295), aralık (0,05–60 sn), kayıt sayısı (1–100000) ve istenirse tek bir özgün sıra için eksik kayıt, tekrar, hatalı tip veya zaman uyuşmazlığı seçin. Yeni oturum, panelin geçmişini ve sayaçlarını sıfırlar. Kullanıcının başlattığı oturumlar ilk kayıttan itibaren seçilen hızda ilerler. İlk tahmin için altı gözlem gerekir.
- **CSV/JSON tekrar oynatma** için yukarıdaki `simulation generate` komutunun oluşturduğu `original` veya `simulated` dosyasını seçin. Tarayıcı yalnızca UTF-8 içeriği verir. JSON istek gövdesinin tamamı en fazla 2 MiB olabilir. Dosya yolu kabul edilmez. Sunucu mevcut oynatıcı için özel, geçici bir kopya oluşturur ve akış kapanınca kaldırır. Özgün dosya değişmez. Yalnızca `synthetic` sözleşmesi kabul edilir. Eksik alan veya bozuk biçim akışı açıklamalı hatayla durdurur. Kayıt sayısı oynatmada üst sınırdır. Örnek aralığı, kaydedilmiş zaman damgalarını değiştirmez.
- Grafikler son 30, 60 veya 120 gözlemi geliş sırasıyla gösterir. Yatay etiketler gözlemin UTC zamanıdır. Sıra boşlukları birleştirilmez. `invalid` sıcaklık değeri sayıya dönüştürülmez. Kaynak kimliği olay listesinde, sensör kimliği grafiklerin üstünde görünür. Veri zamanı simülatörün sabit başlangıcına, tahmin zamanı sunucu saatine aittir. Akış durduğunda ek ölçüm üretilmez.
- Son 50 tahmin sınıfa göre filtrelenebilir. Ortalama ve P95 en son en fazla 50 başarılı çıkarımdan hesaplanır. Son çıkarım ve uçtan uca süre tek pencereye, sayaçlar tüm oturuma aittir. Süreler HTTP ve çizimi kapsamaz. Tahmin yoksa süre alanları `Ölçülmedi` gösterir. Başarılı işlem, sınanan kaydın geçerli veya sınıf tahmininin doğru olduğunu göstermez.

<details>
<summary>Yerel JSON API ve oturum denetimleri</summary>

| Yöntem ve yol | İçerik |
| --- | --- |
| `GET /api/health` | Servis ve akış durumu, mod, gerçek oturumun ilk sağlayıcısı |
| `GET /api/status` | Model sözleşmesi, platform, kaynak, sayaçlar, gecikmeler ve varsa hata |
| `GET /api/latest` | Son gözlem ve en son üretilen tahmin. Henüz yoksa `null`. |
| `GET /api/history` | En fazla 120 özgün gözlem |
| `GET /api/events` | En fazla 50 tahmin, eskiden yeniye |
| `GET /api/snapshot` | Aynı anda okunan durum, son değerler, geçmiş ve olaylar |
| `POST /api/start` | `application/json` ile örneğin `{"seed":42,"interval":1,"count":8}`. Aktif oturum varken 409 döner. |
| `POST /api/stop` | `application/json` gövdesi `{}`. Tekrar çağrılabilir. |

Panel görünürken yarım saniyede bir `snapshot` okur. Kayıt hatası için `"fault":"wrong_type","fault_at":8` alanlarını ekleyebilirsiniz. Diğer seçenekler `missing`, `duplicate` ve `timestamp`. Oynatma için `format` değeri `csv` veya `json`, `content` değeri dosya içeriğini taşıyan bir metindir. Akış arka planda ilerler. Başlatma yanıtından sonra `status.state` ve `status.error` alanlarını izleyin.

</details>

**Cihaz modu** yalnızca erişim sağlanıp resmî ortam etkinleştirildikten sonra O1 üzerinde `python3 -m dashboard --mode device --provider cpu` ile denenebilir. Derleme çıktıları da hazırsa `--provider tidl` deneysel yolu seçer. Her iki durumda da panel yalnızca kartın yerel adresini dinler. Uzak görüntüleme için sağlayıcının izin verdiği yöntem gerekir. Cihaz modu kart kimliği olmadan açılmaz. O1 üzerinde de bu panelin girdisi sentetik kalır. Fiziksel sensör, kart ve hızlandırıcı doğrulaması bekliyor.

### Jüri betiğini bağımsız kümeye dokunmadan sınama

```bash
python -B -m tests.jury_fixture
python -B -m unittest tests.test_jury_dataset tests.test_jury_evaluator tests.test_jury_integration
```

İlk komut 91234000 ile başlayan ayrı seed değerleriyle her sınıftan beşer geçici pencere oluşturur, [degerlendir.sh](degerlendir.sh) betiğini çalıştırır ve üretilen `sonuc.json` dosyasını resmî `sonucu_dogrula` işlevine verir. Geçici dizin kapanışta temizlenir. Bu prova 200 bağımsız örneği çalıştırmaz.

**Resmî çalıştırma sözleşmesi** [ölçüm belgesinde](../../olcum/README.md) ve [çalıştırıcıda](../../olcum/calistir.py) tanımlıdır. Çalıştırıcı takımın çalışma kopyasını `TAKIM_DIZINI`, kopyadaki test klasörünü `TEST_SETI` ve ayrı çıktı dizinini `CIKTI_DIZINI` olarak verir. Betik takım dizinine geçer ve kurulmuş sanal ortamın Python'unu kullanır. Sistem paketlerini miras alan `--system-site-packages --without-pip` ortamını ve ağ yalıtımını resmî çalıştırıcı hazırlar. Paket kurulumu yalnızca kurulum aşamasındadır. Varsayılan zaman sınırları her kurulum adımı için 3.600 saniye, değerlendirme için 1.800 saniyedir.

Başarıda çıkış kodu 0, eksik ortam değişkeni veya hatalı dizin türünde 2, model, veri, çıkarım veya raporlama hatasında 1 olur. İlk örnek hatasında stderr'e işlenen, başarısız ve henüz işlenmeyen sayılar yazılır. Kısmi skor üretilmez. Her koşu için ayrı çıktı dizini kullanın. Mevcut raporların üzerine yazılmaz.

| `CIKTI_DIZINI` içindeki dosya | İçerik |
| --- | --- |
| `predictions.csv` | Dosya adı, gerçek sınıf, tahmin, model ve uçtan uca süreler |
| `evaluation_details.json` | Ortam, model, sınıf sırası, sayaçlar, sınıf bazlı metrikler, karışıklık matrisi ve süre dağılımları |
| `sonuc.json` | Resmî alanlar. UTF-8 olarak aynı dosya sisteminde hazırlanır ve en son atomik yeniden adlandırma ile yayımlanır. |

<details>
<summary>Girdi dosyaları, ölçüm süreleri ve sonuç şeması</summary>

[Resmî rehberdeki](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) sınıflandırma örneği görüntü klasörleri kullanır. Sensör zaman serileri için rehberin **Diğer** bölümüne göre aşağıdaki takım biçimini kullanıyoruz.

- `test-seti/siniflar.txt` sıfırdan başlayan sınıf sırasını verir. Sıra `valid_record`, `missing_record`, `duplicate_record`, `invalid_format`, `timestamp_inconsistent` şeklindedir.
- `test-seti/etiketler.csv` başlığı `dosya_adi,sinif_no` olan hedef tablosudur. Her dosya tek bir kategorik sınıf numarasıyla eşleşir.
- `test-seti/ornekler/ornek_XXXXX.csv` dosyası bir başlık ve altı gözlem içerir. Zaman uyuşmazlıklarını ve tekrarları korumak için satırları dosya sırasıyla okuyun. Sütunlar `sequence,timestamp,temperature_c,humidity_pct,pressure_hpa,device_status,source_status,sensor_id,data_origin` şeklindedir. Kodlama UTF-8, ondalık ayırıcı noktadır. Her gözlem `synthetic` olarak işaretlenmiştir.

Bir CSV tek bir bağımsız örnektir. [Okuyucu](src/infrastructure/quality_dataset.py) sınıf sırasını metadata ile karşılaştırır. Dosya adlarının geçerliliğini, etiketlerle bire bir eşleşmeyi ve altı satır koşulunu denetler. Kaynak sırası, tekrarlanan kayıtlar, atlanan sıra numaraları, beklenmeyen zaman farkları ve simülatörün `invalid` sıcaklık işareti korunur. Eksik sütun, yinelenen kimlik, geçersiz sınıf, bağlantı veya eksik dosya işlemi durdurur.

[Değerlendirici](evaluation/jury_evaluator.py) her dosya için yeni bir `EnvironmentalWindow` oluşturur. CSV'ler arasında gözlem aktarılmaz. Model girdisi için sadece bu pencerenin gözlemleri kullanılır. Referans sınıfı sonuçla karşılaştırmak üzere ayrı tutulur. Eğitimden gelen ön işleme 1.0.0, C sırasıyla FP32 `[1, 66]` girdi ve varsayılan olarak tek CPU oturumu kullanılır. [Aşama 12 kaydı](docs/evaluation_freeze.json) geçmiş sürümü korur. [Aşama 13A özetleri](docs/deployment_freeze.json) güncel kaynakları ve değişmeyen model ile veri kümesini tanımlar.

**Ölçüm kapsamı** için [şartname v1.3](https://mth.tc/T3GS-EdgeAI) ve yerel doğrulayıcıdaki isteğe bağlı sayısal alanlar kullanılır. Sensör pencereleri için aşağıdaki ölçüm tanımları projeye aittir. İlk çağrı dahil edilir, ayrı ısınma yapılmaz.

- `fps` işlenen bağımsız CSV sayısının örnek döngüsünün saniye cinsinden süresine bölümüdür. Birim pencere/saniyedir. CSV okuma, özellik çıkarımı, ön işleme, model ve sınıf kontrolleri dahildir.
- `gecikme_ort_ms` ve `gecikme_p95_ms` yalnızca `predict_prepared` çağrısını, tensör kontrolleriyle birlikte ölçer. Ayrıntı raporunda medyan ve P99 da vardır.
- Uçtan uca süre örnek dosyasını okumadan hemen önce başlar ve sınıf doğrulamasından sonra biter. `evaluation_seconds` ayrıca etiket ve dosya eşlemelerini, metrikleri ve süre özetlerini kapsar. Oturum yükleme ve rapor yazma hariçtir. Resmî çalıştırıcı tüm betiğin süresini ayrıca `calistirma_sn` olarak ölçer.

Başarıda tek JSON nesnesi `$CIKTI_DIZINI/sonuc.json` yoluna yazılır. [Yerel JSON şeması](docs/sonuc.schema.json) [resmî doğrulayıcıyı](../../olcum/calistir.py) temel alır.

| Alan | Zorunluluk | İçerik |
| --- | --- | --- |
| `metrik_adi` | Zorunlu | Boş olmayan metin |
| `metrik_degeri` | Zorunlu | Sonlu sayı |
| `fps`, `gecikme_ort_ms`, `gecikme_p95_ms`, `ornek_sayisi` | İsteğe bağlı | Sonlu sayı |
| `ek_metrikler` | İsteğe bağlı | Metrik adlarını sonlu sayılara eşleyen nesne |

Ölçülmeyen isteğe bağlı alanlar atlanır. Mantıksal değerler, NaN ve sonsuzluk sayı olarak kabul edilmez. `durum.json`, `ozet.json` ve `ozet.csv` dosyalarını resmî çalıştırıcı üretir.

</details>

### Gemstone O1 üzerinde çalıştırma

**Bu adımlar kart erişimi sonrasında uygulanacak.** Erişim yöntemini ve yetkileri organizatörle doğrulayın. SSH, web terminali veya uzak masaüstünden yalnız yetkili oturumu kullanın. Bilgileri, özel anahtarları ve erişim adreslerini kayda almayın. Paylaşılan kartta imaj, overlay, sürücü veya sistem paketlerini değiştirmeyin.

Ağ erişimi izinliyse yayımlanan sürümü boş bir çalışma dizinine alın. Ağ yoksa onaylı yöntemle aynı sürümün tam depo kopyasını aktarın. `git rev-parse HEAD` çıktısını teslim için seçtiğiniz tam commit kimliğiyle karşılaştırın. Fark varsa durun.

```bash
git clone --branch main --single-branch https://github.com/msuzun/challenge-01.git
cd challenge-01
git branch --show-current
git rev-parse HEAD
git status --short
python3 -B olcum/kontrol.py --takim rad-sentinel-o1
cd takimlar/rad-sentinel-o1
sha256sum --check - <<'SHA256'
9c8bbb53280873aef5fedd8d5fa88dd637e349f76f14a228cf1791e1fa6a8f9e  model/rad_sentinel.onnx
5c2a9ad369c4b0fb256069aa1a356c01ecf4155d3e62a09f0290a9183a02fa84  model/metadata.json
3d9b72e90c3ffcd49ae40cf3eb5a8a85a339786bde8894b75817645187e6d3a6  configs/preprocessing.json
SHA256
uname -m
python3 --version
bash deployment/o1/preflight.sh --require-o1
```

Üç dosyada da özet eşleşmeli. Aktarımdan sonra dosya farklıysa çalıştırmayı durdurun ve seçilen sürümü kontrol edin. [Sabitlenen diğer dosyalar](docs/deployment_freeze.json) için kaynak kodun LF satır sonlu UTF-8 içeriği kullanılır.

[Referans ortam](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/task) için eMMC üzerinde Minimal v2026.1, Ubuntu 22.04 ARM64 ve SDK 11.0 bilgilerini doğrulayın. Hızlandırıcı için yetkili root oturumu gerekir. Üreticinin sağladığı güvenilir ortam dosyasını aynı kabukta yükleyin. Kartta PC sanal ortamını, eğitim paketlerini veya standart PyPI ONNX Runtime paketini kurmayın.

```bash
source /opt/t3-edgeai-env
bash deployment/o1/preflight.sh --require-o1
python3 -B -m runtime info --provider cpu --format jsonl
bash deployment/o1/smoke_test.sh --provider cpu
python3 -B -m runtime simulate --provider cpu --seed 42 --count 30 --realtime --format jsonl
python3 -B -m tests.jury_fixture
```

`SDK: 11_00_00` ve kurulu sağlayıcıları kontrol edin. Ön kontrol yalnızca kart kimliğini ve envanteri raporlar. Yukarıdaki sentetik çıkarım bir yazılım provasıdır. Panel için `python3 -B -m dashboard --mode device --provider cpu` komutunu kartta çalıştırın. Panel kartın localhost adresini dinler. Yalnızca izinli görüntüleme yolunu kullanın.

Runtime ve jüri betiği [ortak sağlayıcı seçimini](runtime/runner.py) kullanır. Öncelik açık CLI seçenekleri, JSON yapılandırması, `RAD_SENTINEL_PROVIDER` ve `RAD_SENTINEL_ARTIFACTS` ortam değişkenleri, son olarak `cpu` ve `model/tidl_artifacts` varsayılanlarıdır. Jüri betiği ortam değişkenlerini okur. Göreli ortam yolları takım köküne aittir. `cpu` ve `tidl` yerine tam ORT sağlayıcı adları da kullanılabilir.

Yalnızca uyumlu gerçek derleme çıktıları aktarılınca `bash deployment/o1/smoke_test.sh --provider tidl --artifacts model/tidl_artifacts` denenebilir. [Deneysel bağdaştırıcı](src/infrastructure/inference/tidl_engine.py) tanınmayan cihazı, eksik sağlayıcıları, eksik derleme dosyalarını, tamamen CPU'ya düşen oturumu veya yenilenmeyen TI alt graf sayaçlarını hata sayar. [TI 11.0 örneği](https://github.com/TexasInstruments/edgeai-tidl-tools/blob/11_00_06_00/examples/osrt_python/ort/onnxrt_ep.py) uyarınca desteklenmeyen düğümler CPU'da kalabilir. Sağlayıcı listesi ve sayaçlar tek başına tüm modelin hızlandığını göstermez. Derleme raporu, katman yerleşimi, sayısal fark ve aynı kartta gecikme ölçümleri gereklidir.

**Nihai bağımsız değerlendirme** için önce [model, kod ve veri özetlerini](docs/deployment_freeze.json), sürümü ve tek sağlayıcı seçimini sabitleyin. Varsayılan CPU teslimi için yetkili ortamda depo kökünden aşağıdaki komut **bir kez** uygulanır. Bu işlem 200 bağımsız örneğin tamamını kullanır. Kurulum aşamasının ardından çalıştırıcı değerlendirmeyi ağdan yalıtır. Sonuçlar model veya ayar seçimine geri beslenmez.

```bash
sudo python3 -B olcum/calistir.py --takim rad-sentinel-o1
```

Çalıştırma öncesinde sağlayıcıyı değiştiren bir ortam ayarı olmadığını, sonrasında rapordaki gerçek sağlayıcıyı kontrol edin. Sonuçlar `sonuclar/` altında tutulur. TIDL derlemesi ve katman dağılımı henüz doğrulanmadı. Mevcut teslimde TIDL artifact dosyası yoktur.

### Bağımlılıklar ve regresyon testleri

| Dosya | Kullanıldığı ortam |
| --- | --- |
| [`requirements.txt`](requirements.txt) | x64 bilgisayarda NumPy ve CPU için ONNX Runtime. ARM64 üzerinde bu iki PyPI paketi kurulmaz. Karttaki SDK ortamı korunur. |
| [`requirements-dev.txt`](requirements-dev.txt) | Bilgisayarda test çalıştırmak için pytest |
| [`requirements-dev-mlp.txt`](requirements-dev-mlp.txt) | PC'de PyTorch ile MLP geliştirme ve ilgili testler. Paket sürümlerini eğitim dosyasından alır. |
| [`requirements-training.txt`](requirements-training.txt) | PC eğitim ortamı için NumPy, SciPy, scikit-learn, threadpoolctl, PyTorch ve dışa aktarım için ONNX |
| [`requirements-dev-onnx.txt`](requirements-dev-onnx.txt) | PC üzerinde ONNX dışa aktarımı, karşılaştırma ve tüm testler |
| [`apt.txt`](apt.txt) | Ek sistem paketi listelenmedi. Karttaki paketler ön kontrolde doğrulanmalıdır. |

Yalnızca geliştirici bilgisayarında, temiz bir Python 3.10 ortamında tam test paketini kurun. [PyTorch CPU sürümünü](https://pytorch.org/get-started/previous-versions/) önce kurabilirsiniz. `-t .` seçeneği, `unittest` çalıştırırken paket içi göreli importları korur.

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev-onnx.txt
python -m pip check
python -B -m pytest -q -p no:cacheprovider tests
```

Alternatif test keşfi için `python -B -m unittest discover -s tests -t . -v` kullanın. Yerel araştırma ağırlıkları ve doğrulama dosyaları bulunmayan bir kopyada bunları isteyen testler atlanabilir. Çıkarım ve geçici jüri provası bu dosyalara ihtiyaç duymaz. Resmî şablon denetimini sanal ortamları içermeyen bir kopyada depo kökünden çalıştırın.

## Model

### Model kartı

| Alan | Değer |
| --- | --- |
| Ad ve sürüm | RAD-SENTINEL O1 · `rad_sentinel` 1.0.0 · [SensorMLP](training/models/mlp.py) |
| Görev | Sentetik çevresel kayıt penceresinde tek etiketli, beş sınıflı sınıflandırma |
| Mimari | 66 → 32 → ReLU → 16 → ReLU → 5 · üç Gemm, iki Relu · 2.757 parametre |
| Girdi | `features`, FP32 `[1, 66]`. Altı gözlem × 11 özellik, C sırasıyla düzleştirilir. |
| Çıktı | `logits`, FP32 `[1, 5]`. Sınıf en büyük logitin indeksidir. |
| Biçim | [ONNX](model/rad_sentinel.onnx), opset 17, 13.415 bayt · [metadata](model/metadata.json) |
| SHA-256 | `9c8bbb53280873aef5fedd8d5fa88dd637e349f76f14a228cf1791e1fa6a8f9e` |
| Ön işleme | [1.0.0](configs/preprocessing.json), yalnızca 1.600 eğitim penceresinden öğrenilen sabit ölçekler |
| Veri kaynağı | [Takımın simülatörü](simulation/engine.py), küme sürümü 1, ana seed 20261220, 40 oturum, 2.000 sentetik örnek |
| Ölçüm | Birincil metrik makro F1. Yardımcı metrikler doğruluk, makro kesinlik ve makro duyarlılık. |
| Doğrulanan yürütme | Windows ve Linux x86_64 üzerinde tüm katmanlar CPU'da. O1 ve TIDL katman dağılımı henüz ölçülmedi. |

### Sınıf sırası ve veri bölme

Aşağıdaki sıra modelin 0–4 çıktı indeksleriyle aynıdır.

| Sınıf | Kayıt bütünlüğü açısından anlamı |
| --- | --- |
| `valid_record` | Model tanımlı bir kayıt sorunu saptamadı. Fiziksel güvenlik anlamına gelmez. |
| `missing_record` | Gözlenen sıra numaraları arasında boşluk |
| `duplicate_record` | Aynı kaydın tekrar görünmesi |
| `invalid_format` | Simülatörde sıcaklık alanının sayısal biçimini kaybetmesi |
| `timestamp_inconsistent` | Zaman damgasının kayıt sırasıyla tutarsız olması |

| Küme | Oturum | Pencere | Her sınıftan | Dizin |
| --- | ---: | ---: | ---: | --- |
| Eğitim | 32 | 1.600 | 320 | `data/quality/train/` |
| Doğrulama | 4 | 200 | 40 | `data/quality/validation/` |
| Jüri testi | 4 | 200 | 40 | `test-seti/` |

Her oturum tek bir kümeye aittir ve sınıf başına on pencere içerir. [Veri üreticisi](training/sessions.py) yedi özgün gözlemden altısını alır. Sorunlu örnekte ikinci ile beşinci gözlem arasındaki tek konuma bir atlama, tekrar, geçersiz sıcaklık tipi veya zaman kayması uygulanır. Etiket bu kontrollü değişiklikten gelir. Atlanan kaydın ardından yedinci gözlem pencereyi tamamlar.

[Özellik çıkarıcı](src/application/features.py) sıra ve zaman farklarıyla sıcaklık, nem, basınç, değişim ve kullanılabilirlik bilgilerini kullanır. Dosya adı, oturum, seed, senaryo veya sınıf metni girdiye girmez. Sayısal olmayan sıcaklık için varlık maskesi kullanılır. Ön işlemedeki dolgu değeri bir ölçüm değildir. [Bütünlük raporunda](docs/dataset_report.json) kümeler arasında ortak oturum, seed, ölçüm veya girdi yoktur. Bağımsız jüri kümesi eğitim, kalibrasyon ve seçimden ayrı tutulur.

**Ana metrik** `macro_f1` her sınıfın F1 skorunun eşit ağırlıklı ortalamasıdır. Böylece kayıt sayısı yüksek bir sınıf, diğer sorun türlerinin katkısını bastırmaz. Paydası sıfır olan kesinlik, duyarlılık veya F1 sıfır alınır. Örnek bulunmayan sınıflar dahil beş sınıf makro ortalamada kalır. Matrisin satırları gerçek, sütunları tahmin edilen sınıflardır. `ek_metrikler` yalnızca doğruluk, makro kesinlik ve makro duyarlılığı taşır.

### Eğitim ve ONNX dönüşümü

[PyTorch eğitimi](training/train_mlp.py) seed 42, 64 örneklik mini yığınlar, Adam, 0,003 öğrenme oranı ve çapraz entropi kaybı kullandı. [Yapılandırmada](training/training_config.json) en fazla 100 epoch, erken durdurma için 10 epoch sabır ve 0,0005 asgari iyileşme var. [Kayıtlı eğitimin](docs/mlp_training_results.json) en düşük doğrulama kaybı 39. epoch'ta elde edildi. Eğitim kaybı 0,00049615, doğrulama kaybı 0,00051342 oldu. Windows x64, Python 3.10.19 ve PyTorch 2.6.0+cpu ile tek iş parçacığında eğitim ve doğrulama döngüsü disk işlemleri hariç 1,4881 saniye sürdü.

[Dışa aktarım](training/export_onnx.py) sınıf ve özellik sırasını model sözleşmesine yazar. [PyTorch ve ONNX Runtime karşılaştırmasında](docs/onnx_benchmark.json) 200 doğrulama penceresinin tamamında sınıf kararı aynıydı. 1.000 logit için en büyük mutlak fark 7,63 × 10⁻⁶ oldu. Bu sürüm FP32 olarak korunmuştur.

<details>
<summary>Araştırma sonuçlarını ayrı bir PC kopyasında yeniden üretme</summary>

Bu işlemler teslimi çalıştırmak için gerekmez. `build` veri üretir, `fit` ön işleme dosyasını yazar. Eğitim, dışa aktarım ve doğrulama komutları ağırlık, model veya ölçüm raporlarını güncelleyebilir. Teslim kopyası ve değerlendirme verisi üzerinde çalıştırmayın. Ayrı araştırma kopyasında `requirements-dev-onnx.txt` kurulu olmalıdır. `data/quality/`, `data/baselines/` ve `data/checkpoints/` yerel kalır.

```bash
python -B -m training.dataset build --seed 20261220
python -B -m training.dataset check
python -B -m training.preprocessing fit
python -B -m training.preprocessing check
python -B -m training.baselines.evaluate
python -B -m training.train_mlp
python -B -m training.evaluate_mlp
python -B -m training.export_onnx
python -B -m training.export_onnx --check
python -B -m training.validate_onnx
```

Yalnız mevcut ONNX dosyasını denetlemek için `python -B -m training.export_onnx --check` yeterlidir. `training.validate_onnx` ayrıca yerel checkpoint ve doğrulama kümesi kullanır, `docs/onnx_benchmark.json` raporunu yeniden yazar.

</details>

## Sonuçlar

### Sentetik doğrulama karşılaştırması

[Üç referans yöntem](docs/baseline_results.json) ile [MLP](docs/mlp_training_results.json) aynı 200 doğrulama penceresinde değerlendirildi. Aşağıdaki değerler kayıtlı PC deneylerindendir.

| Yöntem | Makro F1 | Doğruluk | Makro kesinlik | Makro duyarlılık |
| --- | ---: | ---: | ---: | ---: |
| Deterministik kural tabanı | 1,0000 | 1,0000 | 1,0000 | 1,0000 |
| Lojistik regresyon | 1,0000 | 1,0000 | 1,0000 | 1,0000 |
| Random Forest | 1,0000 | 1,0000 | 1,0000 | 1,0000 |
| SensorMLP | 1,0000 | 1,0000 | 1,0000 | 1,0000 |

Kural tabanı öğrenme kullanmaz. Tekil sentetik bozulmalar açık sıra, zaman ve tür kurallarıyla da ayrılabiliyor. Eşit skorlar MLP'nin bir üstünlüğünü göstermiyor. MLP, sabit boyutlu küçük bir ağın taşınabilirliğini araştırmak için kullanıldı.

### PC performansı

Windows x64 CPU'da, Python 3.10.19 ve ONNX Runtime 1.20.1 ile kaydedilen sonuçlar aşağıdadır. Birim milisaniyedir.

| Ölçüm kapsamı | Ortalama | Medyan | P95 |
| --- | ---: | ---: | ---: |
| Tek ONNX çağrısı | 0,00915 | 0,00810 | 0,00900 |
| Aynı deneyde uçtan uca | 0,05709 | 0,05420 | 0,06671 |
| Akışta tahmin çağrısı | 0,05365 | 0,05070 | 0,06560 |
| Akışta son gözlemden sonuca | 0,17426 | 0,16580 | 0,20222 |

[İlk deney](docs/onnx_benchmark.json) 10 ısınma çağrısı sonrası 600 çağrı içerir. [Akış ölçümünde](docs/runtime_benchmark.json) 50 ısınma çağrısı hariç 10.000 gözlemden 9.995 pencere işlendi. İşlem hatası 0, hız 5.127,54 pencere/sn oldu. Bu beklemesiz PC koşusu dosya okuma ve çıktı yazmayı dışarıda bırakır. Farklı ölçüm kapsamlarının gecikmeleri doğrudan karşılaştırılamaz.

### Teslim provası

Windows Python 3.10.19 geliştirme ortamında 227 test geçti. WSL2 Ubuntu 24.04.4 x86_64 ve Python 3.10.19 üzerinde, dış ağdan yalıtılmış geçici teslim kopyasında yalnız çalışma zamanı paketleriyle model, iki oynatma biçimi, dashboard ve jüri entegrasyonu sınandı. 25 ayrı geçici sentetik örnek için üretilen `sonuc.json` doğrulandı. [Önceki entegrasyon kayıtları](docs/jury_fixture_results.json) ve [güncel yazılım denetimi](docs/release_status.json) ayrı tutulur.

**Bağımsız jüri skoru ve gerçek O1 performansı ölçülmedi.** Şablon denetimi dosya yapısını sınar. Donanım ve canlı gösterim koşullarını doğrulamaz.

### Bilinen sınırlamalar

- Eğitimde tekil bozulma kullanıldı. Akışta pencereler beş gözlemi paylaşabilir ve aynı anda birden çok hata içerebilir. `1, 2, 4, 5, 5, 6` örneğinde boşluk ve tekrar bir aradayken model `valid_record` üretti.
- Panelde seed 77, 0,05 sn aralık ve 8. kayıtta hatalı sıcaklık tipi denemesinde ham `invalid` değeri görünür kaldı. Son pencerenin tahmini `duplicate_record` oldu. Bu tekil örnek bir hata oranı vermez.
- Softmax kalibre edilmiş bir güvenilirlik ölçüsü değildir. `valid_record` çevrenin güvenli olduğunu göstermez. Gerçek saha başarısı, farklı sensörlerde genelleme ve hızlandırma kanıtlanmadı.

## Demo videosu

**Video henüz çekilmedi.** [Şartname v1.3](https://mth.tc/T3GS-EdgeAI) ve [T3 forumundaki uzak demo açıklaması](https://community.t3gemstone.org/t/fiziksel-t3-gem-o1-karti-olmadan-uzaktan-erisim-kullanan-takimlar-icin-demo-videosu-nasil-cekilmeli/1110/2) birlikte dikkate alınmalıdır. İlk teslimde gerçek uzak O1 oturumunun canlı çıktıları kesintisiz ekran kaydıyla gösterilebilir. Sensör gereksinimi ayrıca doğrulanmalıdır. Yerel PC görüntüsü ve simülatör, gerçek sensör bağlantısını kanıtlamaz.

**85 saniyelik kesintisiz çekim planı.** Önceden bağlantı adresi, kullanıcı bilgileri, özel dosya yolları ve erişim anahtarlarını gizleyin. Eğitim ve test kümesinde yer almayan canlı girdiyi kullanın. Kaynağı ve hangi cihazda hesaplama yapıldığını açıkça gösterin.

| Süre | Gösterilecek işlem |
| --- | --- |
| 0–10 sn | Gerçek O1 oturumu, kart kimliği, mimari ve kullanılan veri kaynağı |
| 10–25 sn | Model ve ön işleme sürümleri, oturuma kayıtlı gerçek sağlayıcılar |
| 25–50 sn | Doğrulanmış sensör akışıyla kartta çalışan çıkarım, ham kayıtlar ve tahminler |
| 50–70 sn | Aynı oturumun terminal veya panel sonuçları, sınıf ve gecikme. Sentetik prova varsa açık etiket. |
| 70–85 sn | Amaç, birleşik hata örneği ve saha doğrulamasının sınırları |

Video 30–90 saniyelik tek bir kurgusuz çekim olmalıdır. Yayımlanınca liste dışı veya herkese açık YouTube bağlantısı bu bölüme ve başvuru formuna eklenir.

## Bu yarışmadaki katkı

Proje bu yarışma için sıfırdan geliştirildi. Simülatör, oturum bazlı veri bölme, ön işleme, üç referans yöntem, hafif MLP, ONNX aktarımı, akış motoru, jüri değerlendiricisi, panel ve O1 hazırlık betikleri bu çalışmada üretildi.

## Kullanılan yapay zekâ araçları

OpenAI Codex, mimari tasarım, kod geliştirme, hata ayıklama, test otomasyonu, belge inceleme ve Türkçe dokümantasyon için kullanıldı. Çalışma zamanında harici yapay zekâ API'si veya bulut servisi kullanılmaz.

## Takım ve lisans

- **Takım** RAD-SENTINEL O1, bireysel katılım.
- **Takım kaptanı** [@msuzun](https://github.com/msuzun).
- **Üyeler** Kaptan tek katılımcıdır.
- **Danışman** Yok.
- **Lisans** [MIT](LICENSE). Kod, takımın sentetik verileri ve model bu proje için üretildi. Üçüncü taraf model ağırlığı veya veri kümesi kullanılmadı.

| Doğrudan bağımlılıklar ve sürüm kaynakları | Lisans |
| --- | --- |
| [NumPy 1.26.4](https://pypi.org/project/numpy/1.26.4/), [SciPy 1.15.3](https://pypi.org/project/scipy/1.15.3/), [scikit-learn 1.6.1](https://pypi.org/project/scikit-learn/1.6.1/), [threadpoolctl 3.6.0](https://pypi.org/project/threadpoolctl/3.6.0/), [PyTorch 2.6.0](https://pypi.org/project/torch/2.6.0/) | BSD-3-Clause |
| [ONNX Runtime 1.20.1](https://pypi.org/project/onnxruntime/1.20.1/), [pytest 8.4.2](https://pypi.org/project/pytest/8.4.2/) | MIT |
| [ONNX 1.16.1](https://pypi.org/project/onnx/1.16.1/) | Apache-2.0 |

Yukarıdaki sürümler PC ortamına aittir. Paketlerin kendi bileşen bildirimleri ve lisansları geçerlidir. Üretici SDK'sı ve kütüphane ikilileri bu teslimde dağıtılmaz.
