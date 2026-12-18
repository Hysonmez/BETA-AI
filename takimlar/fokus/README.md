# GPS-Denied Edge Görsel Konumlandırma

T3 Gemstone O1 (T3-GEM-O1) üzerinde internet ve GNSS (GPS) sinyali olmadan, aşağı bakan kameradan aldığı kareyi TIDL yapay zekâ hızlandırıcısında 256 boyutlu kompakt vektöre dönüştürerek çevrimdışı uydu haritasında **hiç görülmemiş bölgelerde dahi (Zero-Shot)** gerçek zamanlı `(X, Y)` konumu üreten görsel konumlandırma sistemi.

## Problem ve kullanım senaryosu

İHA ve otonom araç operasyonlarında GNSS (GPS) sinyali elektronik karıştırma (jamming) veya aldatma (spoofing) nedeniyle kesintiye uğrayabilir. Bu koşullarda aracın harici sunucu, bulut servisi veya internet bağlantısı olmadan, yalnızca kendi üzerindeki aşağı bakan kamerasıyla haritadaki konumunu gerçek zamanlı kestirebilmesi kritik önem taşır.

Çözümümüz, yüksek çözünürlüklü uydu/ortofoto haritasını önceden 224×224 örtüşmeli karolara bölerek kart üzerinde saklanan hafif bir vektör indeksine (`.npz`, 151 KB) dönüştürür. Çıkarım sırasında her kamera karesi T3-GEM-O1'in TI AM67A NPU hızlandırıcısında (TIDL) kodlanır, CPU tarafında tek bir matris çarpımı (`~0.15 ms`) ile harita indeksindeki tüm karolarla kosinüs benzerliği üzerinden eşleştirilir ve Bayesci mekânsal-zamansal filtre ile kararlı alt-karo hassasiyetinde konum izi üretilir.

## Donanım düzeneği

- **İşlem birimi:** T3 Gemstone O1 (`T3-GEM-O1`, TI AM67A SoC, 4 TOPS C7x/MMA TIDL hızlandırıcısı, 4 GB LPDDR4)
- **Çevre birimi:** Aşağı bakan USB kamera (Logitech Webcam C270, UVC, 1280×720 MJPG, merkez kare kırpımı -> 224×224)
- **Canlı test yüzeyi:** Parlamayı önlemek için mat kâğıda büyük boy basılmış açık lisanslı USGS uydu ortofotosu (`docs/uydu_haritasi.jpg` — eğitimde hiç kullanılmamış bölge)

![Hiç görülmemiş haritada Zero-Shot yörünge takibi, hata analizi ve 14 şehir damıtma eğrisi](docs/prototip_sonuc.png)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai 11.0`.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır.

```bash
# 1) Referans ortamda TIDL artefakt derlemesi (kartta root + /opt/t3-edgeai-env ile)
bash kurulum.sh

# 2) USB kamera ile canlı görsel konumlandırma (mat baskı harita üzerinde)
python3 src/canli_demo.py --kamera 0 --harita docs/uydu_haritasi.jpg

# 3) Kamera olmadan harita üzerinde İHA uçuş simülasyonu (veya interaktif rota çizimi)
python3 src/canli_demo.py --simulasyon --harita docs/uydu_haritasi.jpg --video cikti/demo_sim.mp4
python3 src/interaktif_ucus.py --harita docs/uydu_haritasi.jpg

# 4) test-seti/ ile resmi değerlendirme (repo kök dizininden; degerlendir.sh betiğini çalıştırır)
sudo python3 olcum/calistir.py --takim fokus
```

## Model

- **Mimari:** TIDL-dostu hafif öğrenci ağı — `ResNet-18` omurgası + doğrusal projeksiyon (`512 -> 256`), giriş boyutu `1×3×224×224`, çıkış `1×256` ham özellik vektörü (`training/mimari.py`). LayerNorm, GELU, SiLU veya Attention katmanı içermez. Eğitim sırasında aşırı uyumu (overfitting) önlemek için projeksiyon öncesinde `Dropout(0.2)` kullanılır; değerlendirme ve ONNX aktarımında grafikten tamamen kaldırılır.
- **Model biçimi:** Statik şekilli ONNX (opset 13, 43.13 MB) + çevrimdışı float16 sıkıştırılmış harita vektör indeksi (`model/harita_indeksi.npz`, 151.44 KB).
- **Model dosyaları:** 14 farklı şehirde Zero-Shot DINOv2 damıtmasıyla eğitilmiş `model/student_geoloc.onnx` ve eğitimde hiç görülmemiş test bölgesi için oluşturulan `model/harita_indeksi.npz` doğrudan `model/` klasöründedir. TIDL kalibrasyon yamaları (test seti dışı) `model/kalibrasyon/` altındadır.
- **Görev türü:** Görsel konumlandırma (sıfır-atış / Zero-Shot bilgi damıtmalı metrik öğrenme ve harita eşleştirme).
- **Başarım metriği ve gerekçesi:** Birincil metrik `Recall@1 (112px)` — modelin ilk tahmin ettiği konumun gerçek koordinata karo yarım-genişliği (`112 px`, %50 örtüşme adımı) içinde kalma oranı. GPS-denied seyrüseferde yanlış bir ilk tahmin aracı farklı bir harita bölgesine yönlendireceğinden ilk tahmindeki mekânsal doğruluk en doğrudan başarı ölçütüdür. Yan metrikler olarak `Recall@5`, ortalama ve medyan piksel hatası, Bayesci zamansal filtreli yörünge başarımı, mat-baskı stres testi, `FPS` ve ortalama/p95 gecikme (`ms`) raporlanır.
- **Eğitim verisi:** Coğrafi aşırı uyumu (tek harita ezberlemesini) tamamen engellemek amacıyla **coğrafi olarak %100 ayrık çok-bölgeli bölünme** kullanılmıştır. Eğitim havuzu, USGS The National Map High-Resolution Orthoimagery (Kamu Malı / Public Domain) servisinden indirilen **14 farklı ABD şehrinin** (Austin, Denver, Seattle, Chicago, Miami, Phoenix, Boston, Portland, Atlanta, Salt Lake, San Diego, Minneapolis, Dallas, Raleigh) 2048×2048 ortofotolarından oluşur. Doğrulama için eğitimde hiç bulunmayan **2 ayrı şehir** (Sacramento, Nashville) kullanılmıştır. Öğretmen ağ (`DINOv2`) temiz ve kuzey-yukarı yamaları alırken, öğrenci ağ aynı konumun geniş tampon bölgeden siyah köşesiz kesilmiş 0–360° döndürülmüş, `0.76–1.26` ölçekli, perspektif eğilmiş, mat baskı doygunluk/gamma kaymalı, el gölgesi aydınlatma eğimli, hareket bulanıklıklı, sensör gürültülü ve yerel tıkanmalı (Random Erasing) iki farklı görünümünü alır.
- **Test verisi:** `test-seti/` klasörü (`goruntuler/` + `etiketler.csv`), eğitim ve doğrulama havuzlarında **hiç yer almayan 17. bölge** olan San Francisco / Golden Gate Park (`docs/uydu_haritasi.jpg`) üzerinden üretilmiş 160 bağımsız Zero-Shot test görüntüsünden oluşur: galeri ızgarası merkezlerinden en az 18 piksel uzakta rastgele seçilmiş 100 tekil sorgu (0–360° serbest açı, ±%18 ölçek, perspektif, ışık/bulanıklık) ve zamansal filtre doğrulaması için 2×30 karelik sürekli İHA uçuş yörüngesi.
- **Eğitim süreci:** Google Colab GPU (FP16 karma hassasiyet, 45 epoch, AdamW `weight_decay=1e-2`, erken katmanlarda `0.2x` diferansiyel LR, `Dropout=0.2`, gradient clipping `1.0`) üzerinde `training/colab_egitim.ipynb` / `training/egit_damitma.py` ile eğitilmiştir. Her batch `4 şehir × 16 konum = 64` örnekten oluşan **Aynı-Harita Zor Negatif (Same-Map Hard Negative)** yapısındadır. Kayıp fonksiyonu: temiz DINOv2 (`dinov2_vits14`, dondurulmuş öğretmen) temsillerine yaklaştıran Cosine Distillation Loss (`lambda=1.8`) + görünüm-görünüm ve sorgu-galeri hizalamasını birlikte optimize eden çoklu-harita maskeli Simetrik InfoNCE Loss (`lambda=1.0`, `sicaklik=0.09`). En iyi ağırlık 42. epoch'ta hiç görülmemiş Sacramento + Nashville doğrulama şehirlerinde elde edilmiştir (`Zero-Shot Val Recall@1 = %90.0`).
- **Hızlandırıcıya derleme:** `training/tidl_derle.py` (`x86_64` TI `edgeai-tidl-tools 11_00_06_00` / `TIDLCompilationProvider` ile `kurulum.sh` üzerinden) ONNX modelini **16-bit TIDL** (`tensor_bits=16`, `accuracy_level=1`, 12 harita kalibrasyon yaması, toplam `23.1 MB`) olarak `model/tidl_artifacts/` altına derler ve `model/tidl_derleme_raporu.json` raporunu üretir. INT8 (`tensor_bits=8`) derlemede son `MatMul(512->256)` projeksiyon katmanında `±0.0625` işaret kırpılması saptandığından FP32 ile `0.999999` kosinüs sadakatini koruyan `16-bit` profili seçilmiştir.
- **Hızlandırıcıda / CPU'da çalışan kısım:** ONNX grafiğinin tamamı (49/49 düğüm: 20 `Conv`, 17 `Relu`, 8 `Add`, 1 `MaxPool`, 1 `GlobalAveragePool`, 1 `Flatten`, 1 `MatMul`, **0 Dropout**) tek alt-graf (%100 offload) olarak TI AM67A TIDL hızlandırıcısında çalışacak şekilde doğrulanmıştır (`docs/onnx_denetim.json`). L2 normalizasyonu, `324×256` kosinüs benzerliği matris çarpımı (`0.15 ms`) ve Bayesci mekânsal-zamansal filtre (`src/zamansal_filtre.py`) bilinçli olarak ONNX grafiğinin dışında, CPU üzerinde tutulmuştur.
- **Hazır model kullanıldıysa:** Öğrenci omurgası başlangıç ağırlıkları `torchvision` ResNet-18 (BSD-3-Clause); damıtma öğretmeni Meta AI `DINOv2` `dinov2_vits14` (Apache-2.0, yalnızca eğitim aşamasında kullanılır, kartta çalışmaz).

## Sonuçlar

Eğitimde ve doğrulamada **hiç görülmemiş** San Francisco bölgesindeki 160 örneklik `test-seti/` (0–360° tam dönüş + ölçek + perspektif + ışık/bulanıklık) üzerinde gerçek **T3 Gemstone O1 (`T3-GEM-O1`, `edgeai 11_00_00`)** donanımında elde edilen **%100 Zero-Shot** sonuçlar (`olcum/calistir.py --takim fokus` ve `src/degerlendir.py`):

| Metrik | T3-GEM-O1 ARM CPU (FP32, `--sadece-cpu`) | T3-GEM-O1 TIDL NPU INT8 (`tensor_bits=8`) | T3-GEM-O1 TIDL NPU 16-bit (`tensor_bits=16`, aktif artefakt) | Yerel PC CPU (FP32) |
|---|---|---|---|---|
| `Recall@1 (112px)` (Zero-Shot, tek kare) | **0.8438** (%84.38) | 0.7875 (%78.75) | *`calistir.py` ile ölçülecek* *(FP32 kosinüs sadakati: 0.999999)* | 0.8438 (%84.38) |
| `Recall@5 (112px)` (Zero-Shot, tek kare) | **0.9750** (%97.50) | 0.9563 (%95.63) | *ölçülecek* | 0.9750 (%97.50) |
| Medyan / Ortalama Hata (tek kare) | **48.79 / 118.18 px** | 53.52 / 148.47 px | *ölçülecek* | 48.79 / 118.18 px |
| Yörünge `Recall@1` / Medyan (Bayesci Filtre) | **%88.33 / 36.23 px** | %83.33 / 36.79 px | *ölçülecek* | %88.33 / 36.23 px |
| **FPS** | **1.32** | **69.10** *(**52.3×** hızlanma)* | *ölçülecek* | 49.00 |
| **Gecikme ortalama / p95 (ms)** | **760.30 / 976.05** | **14.47 / 14.79** | *ölçülecek* | 20.41 / 24.76 |
| Kodlama / Harita Eşleştirme (ms) | 753.87 / 6.43 | 14.00 / 0.47 | *ölçülecek* | 20.26 / 0.15 |
| NPU Offload (TIDL) | 0/49 düğüm (Yalnız CPU) | **49/49 düğüm, 1 alt-graf (%100 NPU)** | **49/49 düğüm, 1 alt-graf (%100 NPU)** | — |
| Aşırı Mat-Baskı + Gölge Stres Testi `R@1` | **%85.00** (Medyan 55.07 px) | — | — | %85.00 (Medyan 55.07 px) |

### Ablasyon ve Overfitting (Genelleme) Analizi

| Yapılandırma | Gördüğü Harita `R@1` | **Hiç Görmediği Harita (Zero-Shot) `R@1`** | Zero-Shot `R@5` | Zero-Shot Medyan Hata | Yörünge (Ham → Bayesci Filtre) |
|---|---|---|---|---|---|
| ImageNet ResNet-18 (Damıtma Öncesi Referans) | — | 0.2562 | 0.4562 | 354.34 px | R@1: %30.0 → %43.3 \| Med: 297 → 143 px |
| v1.0 Tek-Harita Damıtma *(coğrafi ezberleme tespiti)* | 0.9812 | 0.7200 *(Austin)* | — | 67.00 px | Overfitting boşluğu: **-26.1 puan** |
| **v2.0 14-Şehir Zero-Shot Damıtma + Zor Negatif + Reg.** | — *(ayrık)* | **0.8438** *(SF)* / **0.9000** *(Val)* | **0.9750** | **48.79 px** | **R@1: %81.7 → %88.3 \| Med: 46.3 → 36.2 px** |

- **Overfitting'in tespiti ve çözümü:** İlk deneyde (v1.0) tek haritada eğitim yapıldığında gördüğü haritada %98.12 elde edilirken hiç görmediği Austin haritasında başarım %72.00'ye düşerek `-26.1` puanlık coğrafi ezberleme açığa çıkmıştır. 14 şehre geçiş, Aynı-Harita Zor Negatif örnekleme, `Dropout(0.2)`, `weight_decay=1e-2`, diferansiyel LR ve mat-baskı artırmalarıyla hiç görülmemiş haritalardaki Zero-Shot `Recall@1` başarımı **%72.0 -> %84.4–90.0** seviyesine taşınmış; ağır mat-baskı/gölge/hareket bulanıklığı stres testinde dahi **%85.0** kararlılığı korunmuştur.
- **Bayesci Mekânsal-Zamansal Filtre katkısı:** Hiç görülmemiş haritadaki İHA uçuş yörüngelerinde `Recall@1` oranını **%81.7 -> %88.3**'e çıkarıp medyan konum hatasını **46.29 px -> 36.23 px** (%22 azalma) indirmiştir.
- **T3-GEM-O1 hızlandırıcı kazanımı ve INT8 → 16-bit yükseltmesi:** Gerçek T3-GEM-O1 üzerinde `CPUExecutionProvider` yalnız **1.32 FPS** (`760.30 ms`) verirken, TIDL NPU tüm grafiği (`49/49` düğüm, tek alt-graf) devralarak hızı **69.10 FPS** (`14.47 ms`, **52.3×** hızlanma) seviyesine çıkarmıştır. Ancak INT8 (`tensor_bits=8`) ölçümünde son doğrusal projeksiyon katmanında (`MatMul`) `±0.0625` nicemleme kırpılması nedeniyle `Recall@1` **0.8438 → 0.7875** (-5.63 puan) gerilemiştir. Bunun üzerine `tidl_derle.py --tensor-bits 16` ile üretilen **16-bit TIDL** artefaktlarında FP32 ile **0.999999** kosinüs sadakati doğrulanmış (`model/tidl_derleme_raporu.json`) olup `sudo python3 olcum/calistir.py --takim fokus` son 16-bit NPU ölçümü tabloya eklenecektir.

## Demo videosu

Eğitilmiş v2.0 Zero-Shot modeliyle hiç görmediği San Francisco haritasında 120 karelik 0–360° dönen İHA uçuş simülasyonu `src/canli_demo.py --simulasyon` ve özel rota çizim aracı `src/interaktif_ucus.py` ile doğrulanmıştır. T3-GEM-O1 kartı ve mat kâğıda basılı uydu haritası üzerinde USB kamera ile çekilecek 30–90 saniyelik kesintisiz ve kurgusuz canlı çalışma videosunun YouTube bağlantısı final tesliminden önce bu bölüme eklenecektir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde kod iskeletinin oluşturulması, TIDL uyumlu ONNX aktarım/denetim betiklerinin yazılması, çok-bölgeli Zero-Shot DINOv2 bilgi damıtma + zor negatifli InfoNCE eğitim boru hattının tasarımı, Bayesci zamansal filtre geliştirilmesi ve dokümantasyonun hazırlanması için Google Antigravity yapay zekâ asistanından yararlanılmıştır.

## Takım ve lisans

- **Takım:** Fokus (`takimlar/fokus`)
- **Takım Kaptanı:** `@IlkeAsan`
- **Üyeler:** `@IlkeAsan` (bireysel katılım)
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - `torchvision` ResNet-18 — PyTorch / BSD-3-Clause
  - `DINOv2` (`dinov2_vits14`, yalnızca eğitim öğretmeni) — Meta AI / Apache-2.0
  - USGS The National Map High-Resolution Orthoimagery — ABD Jeoloji Araştırmaları Kurumu / Kamu Malı (Public Domain)
  - `ONNX Runtime` — Microsoft / MIT, `OpenCV` — Apache-2.0, `NumPy` — BSD-3-Clause
