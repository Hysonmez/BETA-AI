# GPS-Denied Edge Görsel Konumlandırma

T3 Gemstone O1 (T3-GEM-O1) üzerinde internet ve GNSS (GPS) sinyali olmadan, aşağı bakan kameradan aldığı kareyi TIDL yapay zekâ hızlandırıcısında 256 boyutlu kompakt vektöre dönüştürerek çevrimdışı uydu haritasında **hiç görülmemiş bölgelerde dahi (Zero-Shot)** gerçek zamanlı `(X, Y)` konumu üreten görsel konumlandırma sistemi.

## Problem ve kullanım senaryosu

İHA ve otonom araç operasyonlarında GNSS (GPS) sinyali elektronik karıştırma (jamming) veya aldatma (spoofing) nedeniyle kesintiye uğrayabilir. Bu koşullarda aracın harici sunucu, bulut servisi veya internet bağlantısı olmadan, yalnızca kendi üzerindeki aşağı bakan kamerasıyla haritadaki konumunu gerçek zamanlı kestirebilmesi kritik önem taşır.

Çözümümüz, yüksek çözünürlüklü uydu/ortofoto haritasını önceden `224×224` boyutunda sık örtüşmeli (`stride = 64 px`, %71 örtüşme, 900 karo) karolara bölerek kart üzerinde saklanan hafif bir vektör indeksine (`model/harita_indeksi.npz`, `417.6 KB`, float16) dönüştürür. Çıkarım sırasında her kamera karesi T3-GEM-O1'in TI AM67A NPU hızlandırıcısında (**16-bit TIDL**) kodlanır, CPU tarafında Galeri PCA Beyazlatma (Whitening) + tek matris çarpımı (`1.12 ms`) ile tüm harita karolarıyla kosinüs benzerliği üzerinden eşleştirilir; canlı kamerada ise Çift Hipotezli Bayesci Takipçi ve faz korelasyonlu yönlü optik akış öngörüsü (HOP) ile kararlı, sıçramasız konum izi üretilir.

## Donanım düzeneği

- **İşlem birimi:** T3 Gemstone O1 (`T3-GEM-O1`, TI AM67A SoC, 4 TOPS C7x/MMA TIDL hızlandırıcısı, 4 GB LPDDR4)
- **Çevre birimi:** Aşağı bakan USB kamera (Logitech Webcam C270, UVC, 1280×720 MJPG; V4L2 50 Hz şebeke titreme önleme, sabit enstantane `exposure_dynamic_framerate=0` ve otomatik oda ışığı beyaz dengesi kilidi, merkez kare kırpımı -> 224×224)
- **Canlı test yüzeyi:** Parlamayı önlemek için mat kâğıda büyük boy (60×60 cm / A3, eksiz) basılmış uydu ortofotosu (eğitimde hiç kullanılmamış bölge; repodaki açık lisanslı USGS referans haritası `docs/uydu_haritasi.jpg`)

![T3 Gemstone O1, Logitech C270 USB kamera, eksiz mat baskı uydu haritası ve çevrimdışı canlı takip arayüzü](docs/duzenek.jpg)

![Hiç görülmemiş haritada Zero-Shot yörünge takibi, hata analizi ve 14 şehir damıtma eğrisi](docs/prototip_sonuc.png)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai 11.0`.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır.

```bash
# 1) Referans ortamda TIDL artefakt kontrolü / derlemesi (hazır 16-bit artefaktlar model/tidl_artifacts/ altındadır)
bash kurulum.sh

# 2) T3-GEM-O1 Minimal OS üzerinde yerleşik web arayüzüyle canlı USB kamera & interaktif rota modu (--web)
sudo bash -c "source /opt/t3-edgeai-env && python3 src/canli_demo.py --kamera auto --harita docs/uydu_haritasi.jpg --web --port 8080"

# 3) HDMI masaüstü veya kamerasız uçuş simülasyonu
python3 src/canli_demo.py --simulasyon --harita docs/uydu_haritasi.jpg --video cikti/demo_sim.mp4
python3 src/interaktif_ucus.py --harita docs/uydu_haritasi.jpg

# 4) test-seti/ ile resmi çevrimdışı değerlendirme (repo kök dizininden; degerlendir.sh betiğini çalıştırır)
sudo python3 olcum/calistir.py --takim fokus
```

## Model

- **Mimari:** TIDL-dostu hafif öğrenci ağı — `ResNet-18` omurgası + doğrusal projeksiyon (`512 -> 256`), giriş boyutu `1×3×224×224`, çıkış `1×256` ham özellik vektörü (`training/mimari.py`). LayerNorm, GELU, SiLU veya Attention katmanı içermez. Eğitim sırasında aşırı uyumu (overfitting) önlemek için projeksiyon öncesinde `Dropout(0.2)` kullanılır; değerlendirme ve ONNX aktarımında grafikten tamamen kaldırılır.
- **Model biçimi:** Statik şekilli ONNX (opset 13, `43.13 MB`), önceden derlenmiş **16-bit TIDL** NPU artefaktları (`model/tidl_artifacts/`, `23.1 MB`) ve çevrimdışı float16 sıkıştırılmış sık-ızgara harita vektör indeksi (`model/harita_indeksi.npz`, `417.63 KB`, `stride = 64 px`, 900 karo).
- **Model dosyaları:** 14 farklı şehirde Zero-Shot DINOv2 damıtmasıyla eğitilmiş `model/student_geoloc.onnx`, 16-bit NPU artefaktları `model/tidl_artifacts/` ve eğitimde hiç görülmemiş test bölgesi için oluşturulan `model/harita_indeksi.npz` doğrudan `model/` klasöründedir. TIDL kalibrasyon yamaları (test seti dışı) `model/kalibrasyon/` altındadır.
- **Görev türü:** Görsel konumlandırma (sıfır-atış / Zero-Shot bilgi damıtmalı metrik öğrenme, galeri beyazlatmalı harita eşleştirme ve zamansal yörünge takibi).
- **Başarım metriği ve gerekçesi:** Birincil metrik `Recall@1 (112px)` — modelin ilk tahmin ettiği konumun gerçek koordinata karo yarım-genişliği (`112 px`) içinde kalma oranı. GPS-denied seyrüseferde yanlış bir ilk tahmin aracı farklı bir harita bölgesine yönlendireceğinden ilk tahmindeki mekânsal doğruluk en doğrudan başarı ölçütüdür. Yan metrikler olarak `Recall@5`, ortalama ve medyan piksel hatası, Bayesci zamansal filtreli yörünge başarımı, `FPS` ve ortalama/p95 gecikme (`ms`) raporlanır.
- **Eğitim verisi:** Coğrafi aşırı uyumu (tek harita ezberlemesini) tamamen engellemek amacıyla **coğrafi olarak %100 ayrık çok-bölgeli bölünme** kullanılmıştır. Eğitim havuzu, USGS The National Map High-Resolution Orthoimagery (Kamu Malı / Public Domain) servisinden indirilen **14 farklı ABD şehrinin** (Austin, Denver, Seattle, Chicago, Miami, Phoenix, Boston, Portland, Atlanta, Salt Lake, San Diego, Minneapolis, Dallas, Raleigh) `2048×2048` ortofotolarından oluşur. Doğrulama için eğitimde hiç bulunmayan **2 ayrı şehir** (Sacramento, Nashville) kullanılmıştır. Öğretmen ağ (`DINOv2`) temiz ve kuzey-yukarı yamaları alırken, öğrenci ağ aynı konumun geniş tampon bölgeden siyah köşesiz kesilmiş 0–360° döndürülmüş, `0.76–1.26` ölçekli, perspektif eğilmiş, mat baskı doygunluk/gamma kaymalı, el gölgesi aydınlatma eğimli, hareket bulanıklıklı, sensör gürültülü ve yerel tıkanmalı (Random Erasing) iki farklı görünümünü alır.
- **Test verisi:** `test-seti/` klasörü (`goruntuler/` + `etiketler.csv`), eğitim ve doğrulama havuzlarında **hiç yer almayan 17. bölge** olan San Francisco / Golden Gate Park (`docs/uydu_haritasi.jpg`) üzerinden üretilmiş 160 bağımsız Zero-Shot test görüntüsünden oluşur: galeri merkezlerinden uzakta rastgele seçilmiş 100 tekil sorgu (0–360° serbest açı, ±%18 ölçek, perspektif, ışık/bulanıklık) ve zamansal filtre doğrulaması için 2×30 karelik sürekli İHA uçuş yörüngesi.
- **Eğitim süreci:** Google Colab GPU (FP16 karma hassasiyet, 45 epoch, AdamW `weight_decay=1e-2`, erken katmanlarda `0.2x` diferansiyel LR, `Dropout=0.2`, gradient clipping `1.0`) üzerinde `training/colab_egitim.ipynb` / `training/egit_damitma.py` ile eğitilmiştir. Her batch `4 şehir × 16 konum = 64` örnekten oluşan **Aynı-Harita Zor Negatif (Same-Map Hard Negative)** yapısındadır. Kayıp fonksiyonu: temiz DINOv2 (`dinov2_vits14`, dondurulmuş öğretmen) temsillerine yaklaştıran Cosine Distillation Loss (`lambda=1.8`) + görünüm-görünüm ve sorgu-galeri hizalamasını birlikte optimize eden çoklu-harita maskeli Simetrik InfoNCE Loss (`lambda=1.0`, `sicaklik=0.09`). En iyi ağırlık 42. epoch'ta hiç görülmemiş Sacramento + Nashville doğrulama şehirlerinde elde edilmiştir (`Zero-Shot Val Recall@1 = %90.0`).
- **Hızlandırıcıya derleme:** `training/tidl_derle.py` (`x86_64` TI `edgeai-tidl-tools 11_00_06_00` / `TIDLCompilationProvider` ile `kurulum.sh` üzerinden) ONNX modelini **16-bit TIDL** (`tensor_bits=16`, `accuracy_level=1`, 12 harita kalibrasyon yaması, toplam `23.1 MB`) olarak `model/tidl_artifacts/` altına derler ve `model/tidl_derleme_raporu.json` raporunu üretir. INT8 (`tensor_bits=8`) derlemede son `MatMul(512->256)` projeksiyon katmanında `±0.0625` işaret kırpılması saptandığından FP32 ile `0.999999` kosinüs sadakatini koruyan `16-bit` profili seçilmiştir.
- **Hızlandırıcıda / CPU'da çalışan kısım:** ONNX grafiğinin tamamı (49/49 düğüm: 20 `Conv`, 17 `Relu`, 8 `Add`, 1 `MaxPool`, 1 `GlobalAveragePool`, 1 `Flatten`, 1 `MatMul`, **0 Dropout**) tek alt-graf (**%100 NPU offload**) olarak TI AM67A TIDL hızlandırıcısında çalışır (`docs/onnx_denetim.json`, `model/tidl_derleme_raporu.json`). Çıkarım sonrası CPU katmanında (toplam `1.12 ms`):
  - **Galeri PCA Beyazlatma (`src/eslestirme.py`, `eps=0.003`):** Çevrimdışı harita indeksinden öğrenilen kovaryans matrisiyle ortak arka plan/aydınlatma yönlerini bastırıp L2-normalize kosinüs benzerliğini keskinleştirir (test verisi kullanılmaz).
  - **Bayesci Mekânsal-Zamansal Filtre & Çift Hipotezli Canlı Takipçi (`src/zamansal_filtre.py`):** Değerlendirmede HMM tabanlı alt-karo yörünge takibi; canlı USB kamera akışında (`src/canli_demo.py`) Z-skor tabanlı gölge hipotez histerezisi, `cv2.phaseCorrelate` yönlü optik akış öngörüsü (HOP), Laplacian netlik/doku kapısı ve V4L2 50 Hz / otomatik AWB kilidi + harita renk hizalama uygulanır.
- **Hazır model kullanıldıysa:** Öğrenci omurgası başlangıç ağırlıkları `torchvision` ResNet-18 (BSD-3-Clause); damıtma öğretmeni Meta AI `DINOv2` `dinov2_vits14` (Apache-2.0, yalnızca eğitim aşamasında kullanılır, kartta çalışmaz).

## Sonuçlar

Eğitimde ve doğrulamada **hiç görülmemiş** San Francisco bölgesindeki 160 örneklik `test-seti/` (0–360° tam dönüş + ölçek + perspektif + ışık/bulanıklık) üzerinde gerçek **T3 Gemstone O1 (`T3-GEM-O1`, `edgeai 11_00_00`, `%100 çevrimdışı`)** donanımında `sudo python3 olcum/calistir.py --takim fokus` ve `src/degerlendir.py` ile elde edilen **%100 Zero-Shot** sonuçlar:

| Metrik | T3-GEM-O1 ARM CPU (FP32, `s112`) | T3-GEM-O1 TIDL INT8 (`tensor_bits=8`, `s112`) | **T3-GEM-O1 TIDL 16-bit (`tensor_bits=16`, aktif `s64` + PCA Whitening)** | Yerel PC CPU (FP32, aktif `s64` + PCA Whitening) |
|---|---|---|---|---|
| **`Recall@1 (112px)`** (Zero-Shot, tek kare) | 0.8438 (%84.38) | 0.7875 (%78.75) | **0.9812 (%98.12 — 157/160)** | 0.9812 (%98.12) |
| **`Recall@5 (112px)`** (Zero-Shot, tek kare) | 0.9750 (%97.50) | 0.9563 (%95.63) | **1.0000 (%100.00 — 160/160)** | 1.0000 (%100.00) |
| Medyan / Ortalama Hata (tek kare) | 48.79 / 118.18 px | 53.52 / 148.47 px | **31.43 / 35.35 px** | 31.57 / 35.79 px |
| Yörünge `Recall@1` / Medyan (Bayesci Filtre) | %88.33 / 36.23 px | %83.33 / 36.79 px | **%100.00 (60/60) / 22.53 px** | %100.00 / 22.54 px |
| **FPS** | 1.32 | 69.10 *(52.3×)* | **45.02** *(**34.1×** hızlanma vs ARM CPU)* | 60.28 |
| **Gecikme ortalama / p95 (ms)** | 760.30 / 976.05 | 14.47 / 14.79 | **22.21 / 23.00** | 16.59 / 21.54 |
| Kodlama / Harita Eşleştirme (ms) | 753.87 / 6.43 | 14.00 / 0.47 | **21.09 / 1.12** *(900 karo)* | 16.36 / 0.23 |
| NPU Offload (TIDL) | 0/49 düğüm (Yalnız CPU) | 49/49 düğüm, 1 alt-graf | **49/49 düğüm, 1 alt-graf (%100 NPU)** | — |
| İndeks Boyutu (`model/harita_indeksi.npz`) | 151.4 KB (324 karo) | 151.4 KB (324 karo) | **417.6 KB (900 karo, float16)** | 417.6 KB (900 karo) |

### Ablasyon ve Overfitting (Genelleme) Analizi

| Yapılandırma | Gördüğü Harita `R@1` | **Hiç Görmediği Harita (Zero-Shot) `R@1`** | Zero-Shot `R@5` | Zero-Shot Medyan / Ort. Hata | Yörünge (Ham → Bayesci Filtre) |
|---|---|---|---|---|---|
| ImageNet ResNet-18 (Damıtma Öncesi Referans) | — | 0.2562 | 0.4562 | 354.34 / — px | R@1: %30.0 → %43.3 \| Med: 297 → 143 px |
| v1.0 Tek-Harita Damıtma *(coğrafi ezberleme tespiti)* | 0.9812 | 0.7200 *(Austin)* | — | 67.00 / — px | Overfitting boşluğu: **-26.1 puan** |
| v2.0 14-Şehir Zero-Shot Damıtma (`s112`, 324 karo) | — *(ayrık)* | 0.8438 *(SF)* / 0.9000 *(Val)* | 0.9750 | 48.79 / 118.18 px | R@1: %81.7 → %88.3 \| Med: 46.3 → 36.2 px |
| + Galeri PCA Beyazlatma (`eps=0.003`, test verisiz) | — *(ayrık)* | 0.9000 *(+5.62 puan)* | 0.9938 | 48.76 / 94.45 px | R@1: %88.3 → %98.3 \| Med: 44.3 → 36.5 px |
| **+ Sık Örtüşmeli Izgara (`s64`, 900 karo) & 16-bit TIDL NPU** | — *(ayrık)* | **0.9812 *(+13.74 puan)*** | **1.0000** | **31.43 / 35.35 px** | **R@1: %98.3 → %100.0 \| Med: 32.3 → 22.5 px** |

- **Overfitting'in tespiti ve çözümü:** İlk deneyde (v1.0) tek haritada eğitim yapıldığında gördüğü haritada %98.12 elde edilirken hiç görmediği Austin haritasında başarım %72.00'ye düşerek `-26.1` puanlık coğrafi ezberleme açığa çıkmıştır. 14 şehre geçiş, Aynı-Harita Zor Negatif örnekleme, `Dropout(0.2)`, `weight_decay=1e-2`, diferansiyel LR ve mat-baskı artırmalarıyla Zero-Shot `Recall@1` başarımı %72.0 → %84.38 seviyesine taşınmış; ağır mat-baskı/gölge/hareket bulanıklığı stres testinde dahi %85.0 kararlılığı korunmuştur.
- **Eğitimsiz Çıkarım İyileştirmeleri (PCA Beyazlatma + `stride=64`):** Test setine dokunmadan yalnızca çevrimdışı harita vektör uzayında uygulanan Galeri PCA Beyazlatma (`+5.62` puan) ve %71 örtüşmeli `stride=64` sık ızgara (`+8.12` puan), tek-kare Zero-Shot `Recall@1`'i **%84.38 → %98.12**'ye, ortalama piksel hatasını **118.18 px → 35.35 px**'e (**3.3× azalma**) ve Yörünge Bayesci Filtre `Recall@1`'ini **%100.0 (22.53 px medyan)** düzeyine çıkarmıştır.
- **T3-GEM-O1 hızlandırıcı kazanımı ve INT8 → 16-bit yükseltmesi:** Gerçek T3-GEM-O1 üzerinde `CPUExecutionProvider` yalnız **1.32 FPS** (`760.30 ms`) verirken, INT8 (`tensor_bits=8`) TIDL hızı **69.10 FPS**'ye (`14.47 ms`) çıkarmış ancak son doğrusal projeksiyon katmanındaki (`MatMul`) `±0.0625` nicemleme kırpılması nedeniyle doğruluğu `-5.63` puan düşürmüştür. **16-bit TIDL** (`tensor_bits=16`, `49/49` düğüm %100 NPU offload) ile FP32'ye `0.999999` kosinüs sadakati korunarak gerçek kart üzerinde **sıfır doğruluk kaybıyla (`0.9812` R@1, `1.0000` R@5) 45.02 FPS (`22.21 ms`, ARM CPU'ya göre 34.1× hızlanma)** elde edilmiştir.

## Demo videosu

- **Canlı Çalışma Videosu (YouTube):** https://youtu.be/H4HHgrZElY8

Videoda T3 Gemstone O1 (`T3-GEM-O1`) kartı, aşağı bakan Logitech C270 USB kamera ve modelin eğitim/test setlerinde **hiç görmediği** eksiz mat baskı uydu haritası üzerinde 16-bit TIDL NPU ile (~25 FPS canlı akış + yerel Web HUD) %100 çevrimdışı (GPS ve internet olmadan) kesintisiz Zero-Shot görsel konumlandırma gösterilmektedir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde kod iskeletinin oluşturulması, TIDL uyumlu ONNX aktarım/denetim betiklerinin yazılması, çok-bölgeli Zero-Shot DINOv2 bilgi damıtma + zor negatifli InfoNCE eğitim boru hattının tasarımı, galeri beyazlatma / yönlü optik akışlı Bayesci takipçi geliştirilmesi ve dokümantasyonun hazırlanması için Google Antigravity yapay zekâ asistanından yararlanılmıştır.

## Takım ve lisans

- **Takım:** Fokus (`takimlar/fokus`)
- **Takım Kaptanı:** `@ozgeuzunharman`
- **Üyeler:** `@ozgeuzunharman`, `@IlkeAsan`
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - `torchvision` ResNet-18 — PyTorch / BSD-3-Clause
  - `DINOv2` (`dinov2_vits14`, yalnızca eğitim öğretmeni) — Meta AI / Apache-2.0
  - USGS The National Map High-Resolution Orthoimagery — ABD Jeoloji Araştırmaları Kurumu / Kamu Malı (Public Domain)
  - `ONNX Runtime` — Microsoft / MIT, `OpenCV` — Apache-2.0, `NumPy` — BSD-3-Clause
