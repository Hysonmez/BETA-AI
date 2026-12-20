# O1 test hazırlığı

Bu liste kartta yapılacak işi ayırır. Bu makine geliştirme bilgisayarıdır, kart değildir. 20 Aralık jüri koşusunun O1 kaydı `docs/O1_CPU_KAYITLARI.md` içindedir. Aşağıdaki komutlar kayıt üretir; geçmeleri donanım, kamera, ONNX veya TIDL başarısı değildir. Eğitim ortamı bu listenin dışındadır ve `docs/EGITIM_VE_KART.md` içindedir.

Referans ortam T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve `t3-gem-o1-edgeai` 11.0'dır. Kart AM67A tabanlıdır. Çıkarım, kurulum bittikten sonra internetsiz ve yalnız O1 üzerinde yapılır. `requirements.txt` sabit sürümlü çalışma zamanı paketlerini taşır. `apt.txt` kurulacak satır içermez. Karttaki TI ONNX Runtime üzerine pip paketi kurulmaz; aarch64 üzerinde `onnxruntime` satırı atlanır.

Bu makinede `sistemi_hazirla()` şu kaydı verdi: `o1_uzerinde` false, `tidl_dogrulandi` false, model `MODEL_YOK`, kamera `NOT_TESTED`, `cikarim_yapildi` false, `metrik` null. `cikarim_iste(None, False)` `model_yok` üretir.

## Karta giden paket

Takım klasörünün izlenen ağacı kopyalanır. Jüri ağırlığı `model/v19_best.onnx` bu ağaçtadır; ayrıca ağırlık eklenmez. `configs/edge_config.json` içinde `model.path` null kalır.

| Dahil | Görevi |
| --- | --- |
| `src/` | Uygulama, kenar kapıları, görüntü uyarlaması, kurtarma, değerlendirme |
| `configs/` | 320×320 beyanı, sınıf sırası, kalibrasyonu boş reçete |
| `edge/o1_probe.py` | Dosya izi. `tidl_dogrulandi` false kalır |
| `docs/O1.md`, `docs/hardware_setup.md`, `docs/EDGE_INTEGRATION.md`, bu dosya | Kart adımları |
| `tests/test_o1_probe.py`, `tests/test_edge.py` | Kapıların bu makinedeki denetimi |
| `requirements.txt`, `apt.txt` | Jüri `requirements.txt` dosyasını kurar. `apt.txt` boştur |

Pakete konmaz: `pilot.onnx`, `pilot.pt`, `mobile_roi.onnx`, sentetik eğitim arşivi, `requirements-vision.txt` kurulumu, eski kare/daire denemesi, ölçülmemiş FPS, P95 veya RAM. Resmî `olcum/`, dondurulmuş şemalar ve `degerlendir.sh` bu hazırlıkta değiştirilmez.

## Kartta bağlantı ve ortam

Kartın başında, erişim yöntemi resmî imaj belgesindeki yoldur. Bu depoda adres veya parola yoktur.

1. Minimal imaj eMMC'ye yazılır.
2. `sudo apt install t3-gem-o1-edgeai git`
3. `/boot/uEnv.txt` içindeki `overlays=` satırına `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` eklenir ve kart yeniden başlar.
4. Ortam açılır: `source /opt/t3-edgeai-env`

Takım klasöründen kayıt:

```bash
python3 -c "import json,sys; sys.path.insert(0,'src'); from edge.init import sistemi_hazirla; print(json.dumps(sistemi_hazirla(), ensure_ascii=False))"
```

`o1_uzerinde` true olması için canlı Linux kökünde ortam dosyası, overlay, Ubuntu 22.04 kaydı ve `aarch64` birlikte gerekir. Bu dört iz kart doğrulamasının tamamı değildir. `tidl_dogrulandi` bu kayıtta false kalır. Sağlayıcı adı listede görünse de `tidl_hizlandirma` `NOT_TESTED` kalır.

Sağlayıcı listesi, TI ortamı açıldıktan sonra ayrıca okunur:

```bash
python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

Bu satır hızlandırma ölçümü değildir. Liste boşsa veya `TIDLExecutionProvider` yoksa derleme başlatılmaz.

## Kamera, ONNX ve TIDL

Kamera kapısı akış açmaz:

```bash
python3 -c "import sys; sys.path.insert(0,'src'); from edge.init import ayar_yukle, ErisimHatasi; from edge.camera import kamera_durumu, akis_ac; print(kamera_durumu(ayar_yukle()));
try:
    akis_ac(ayar_yukle())
except ErisimHatasi as exc:
    print(exc.kod)"
```

Beklenen kayıt `durum=NOT_TESTED`, `gstreamer_acildi` false ve kod `kamera_acilmadi` şeklindedir. Resmî belge bu depoya belirli bir GStreamer boru hattı koymadığı için boru metni üretilmez. USB veya MIPI düğümü kartta seçilmeden akış açılmaz.

Model kapısı dosya yokken oturum açmaz:

```bash
python3 -c "import sys; sys.path.insert(0,'src'); from edge.init import ayar_yukle, ErisimHatasi; from edge.inference import model_denetimi, cikarim_iste; print(model_denetimi(ayar_yukle()));
try:
    print(cikarim_iste(ayar_yukle()['model'].get('path'), True))
except ErisimHatasi as exc:
    print(exc.kod)"
```

Beklenen sonuç `MODEL_YOK` ve `model_yok` kodudur. Dosya yolu sonradan doldurulursa `cikarim_iste` yine oturum çalıştırmaz; neden `oturum_calistirilmadi` olur. `src.vision.runtime` bu aşamada çalıştırılmaz. O dosya pilot oturumu açabilir. Kart sınaması `src/edge/inference.py` kapısından geçer.

TIDL derlemesi model dosyası, `TIDL_TOOLS_PATH` ve sağlayıcı listesi tamamlanmadan başlatılmaz. Derleme bu listede yoktur.

## Çevrimdışı çalışma ve kaynak

Ağ kablosu ve kablosuz bağlantı kapatılır. `pip` ve `apt` çalıştırılmaz. Ardından ortam kaydı ve iki kapı komutu tekrarlanır. Çıktı, ağ açıkken alınan kayıtla aynı kapı değerlerini taşımalıdır.

Kaynak notu çıkarım ölçümü değildir. Kartta, oturum açılmadan önce yazılır:

```bash
uname -m
nproc
free -h
```

`healthcheck` kaydındaki `metrik` null kalır. FPS, P95 ve RAM ancak ileride gerçek bir oturum kartta çalışınca ayrı bir ölçüm notuna yazılır. Bu dosya o sayıları taşımaz.

## Eksik model ve karar motoru

Üretim hattı model, kamera, görüntü modülü, karar motoru veya doğrulanmış reçete eksikse durur. Observation ve Decision üretilmez.

```bash
python3 -c "import sys; sys.path.insert(0,'src'); from core.pipeline import KararBaglanti; from core.init import UygulamaHatasi
try:
    KararBaglanti().karar(None)
except UygulamaHatasi as exc:
    print(exc.kod)"
```

Beklenen kod `karar_motoru_yok` şeklindedir. Karar motoru ve model eğitimi bu hazırlıkta değiştirilmez.

## Kartta işaretlenecek liste

Her satır kartta evet olmadan boş kalır.

- [ ] Minimal imaj eMMC'de
- [ ] `t3-gem-o1-edgeai` kurulu ve overlay yeniden başlatıldı
- [ ] `/opt/t3-edgeai-env` açıldı
- [ ] `uname -m` çıktısı `aarch64`
- [ ] `sistemi_hazirla()` kaydı saklandı
- [ ] Sağlayıcı listesi saklandı; hızlandırma hâlâ `NOT_TESTED`
- [ ] Kamera düğümü seçildi ve resmî boru hattı ayrıca yazıldı
- [ ] V1.3 ONNX dosyası kartta, girdi 1×3×320×320
- [ ] Beş sınıf sırası mil, rulman, pul, segman, kapak
- [ ] Model yokken kapı `model_yok` verdi
- [ ] Karar kapısı `karar_motoru_yok` verdi
- [ ] Ağ kapalıyken aynı kapılar tekrarlandı
- [ ] `free` ve `nproc` notu alındı; FPS ve P95 boş
- [ ] Kalibrasyon `validated` değil; `gap_mm` null
- [ ] `tidl_dogrulandi` false

## V20 CPU pul adayı

Bu bölüm jüri `degerlendir.sh` koşusunun yerine geçmez. Model `gelistirme/v20/v20_cpu/v20_best.onnx` dosyasıdır. V21 paketi bu komutlarda kullanılmaz. Kart oturumunda kullanılacak güncel paket `DUP4_O1_V20_OTURUM.zip` dosyasıdır. Önceki adaylar `DUP4_O1_V20_ROI_ADAY.zip` ve `DUP4_O1_V20_ROI_ADAY_V2.zip` korunur; üzerlerine yazılmaz. V1 ve V2 aynı V20 ONNX dosyasını taşır. Hash farkı model değişimi değildir. V2, FPS/P95/RAM ölçümü ile CLOSE/RECHECK sırasını ekledi. Oturum paketi bunların üzerine ekranda model, donanım, FPS, P95, RAM, CPU, montaj hatası, düzeltme planı ve Verify sonucunu gösterir.

Kurulum internet açıkken, ölçüm internet kapalıyken yapılır. Pip ONNX Runtime kurulmaz. Önce `source /opt/t3-edgeai-env` çalıştırılır.

```bash
unzip -d /tmp/dup4-o1-oturum DUP4_O1_V20_OTURUM.zip
cd /tmp/dup4-o1-oturum/dup4-o1-oturum
bash kontrol.sh
bash kurulum.sh
bash test.sh
bash performans.sh
bash baslat.sh
bash sonuclari_paketle.sh
```

`kontrol.sh` makine adını, Python sürümünü, model dosyasını ve `cv2`, `numpy`, `onnxruntime` varlığını yazar. `performans.sh` `cikti/pul-performans.json` üretir. Alanlar `fps`, `p95_ms`, `ram_bayt` ve `verify` olur. Dosyadaki `o1_basari` ve `kart_olcumu` ancak koşu gerçekten O1 üzerinde yapıldıysa true yazılır. Bu depodaki mevcut dosya bu bilgisayarın kaydıdır ve ikisi de false kalır.

`baslat.sh` arayüzü kartta `http://127.0.0.1:8791/ui/demo.html` adresinde açar. Bu bilgisayardan tünel `8891` yerel portunu kullanır: `http://127.0.0.1:8891/ui/demo.html`. Ekran sentetik demonstrasyon der. Üç senaryo ayrı ayrı açılır. Sonuçlar `bash sonuclari_paketle.sh` ile `cikti/DUP4_OTURUM_SONUC.zip` ve `cikti/sonuclar.tgz` içine toplanır.

Saklanacak kart notu:

- `uname -m` çıktısı
- `kontrol.sh` çıktısı
- `cikti/pul-performans.json`
- sağlayıcı listesi
- `sonuclar.tgz`

Bu notlar yerel V19 kutu F1 tablosuna ve sentetik başarı cümlesine eklenmez. `tidl_dogrulandi` bu koşuda kendiliğinden true olmaz.
