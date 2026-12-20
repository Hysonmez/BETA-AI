# Çatlak Radarı

Beton ve sıva yüzeylerdeki çatlakları T3-GEM-O1'in yapay zekâ hızlandırıcısında (C7x/MMA), internetsiz ve gerçek zamanlı olarak piksel düzeyinde bölütleyen, her çatlağın yaklaşık uzunluğunu ve genişliğini ölçen kart üstü muayene uygulaması. Canlı kamerayla kartta ~30 FPS çalışır; model çıkarımı ~12 ms sürer.

## Problem ve kullanım senaryosu

Binalarda, köprülerde, tünellerde ve otoparklarda beton çatlak taraması bugün büyük ölçüde gözle yapılıyor. Bu yöntem yavaş, kişiye bağlı ve kayıt tutmaya elverişsiz. Çatlak Radarı, kameranın gördüğü yüzeyde çatlakları anında işaretleyerek uzmanın dikkat etmesi gereken yerleri gösterir ve her çatlağın yaklaşık uzunluğunu ve genişliğini verir.

**Neden kart üzerinde (uçta)?**

- **Bağlantı yok:** Bodrum katlar, tüneller, köprü altları ve afet sonrası hasarlı binalarda internet çoğunlukla yoktur ya da güvenilir değildir. Uygulama hiçbir sunucuya ihtiyaç duymaz.
- **Gerçek zamanlı geri bildirim:** Kullanıcı kamerayı yüzeyde gezdirirken sonucu anında görmelidir. Görüntüyü buluta gönderip beklemek muayeneyi yavaşlatır.
- **Taşınabilirlik ve güç:** Dizüstü bilgisayar ve GPU yerine avuç içi boyutunda, düşük güçlü bir kart; ileride bir drone'a ya da gezgin robota takılabilir.
- **Gizlilik:** Yapı görüntüleri cihazdan çıkmaz.

**Sınır:** Uygulama "bu yapı güvenlidir" kararı vermez; yalnızca uzmanın incelemesi gereken çatlakları işaretler ve ölçer.

**Veri seti ve geliştirme planı:** Yarışmaya 15 Aralık'ta katılma kararı aldık. Süre kısıtlı olduğu için 20 Aralık teslimine kadar hedefimiz, uçtan uca çalışan bir sistem kurmak ve kendi veri setimizi bu teslim için yeterli bir seviyeye getirmekti (63 etiketli fotoğraf + ODTÜ verisi). Bir sonraki aşamada veri setini farklı yüzeyler, ışık koşulları ve özellikle çatlağa benzeyen ama çatlak olmayan örneklerle (derz, kablo, gölge, boya izi) genişletmeyi planlıyoruz.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S; 4 × Arm Cortex-A53, 2 × C7x DSP + MMA derin öğrenme hızlandırıcısı)
- **Kamera:** Logitech C920 HD Pro, **USB** (UVC), MJPEG 864×480 @ 30 FPS (1280×720 de desteklenir)
- **Ekran:** HDMI monitör (canlı çıktı)
- **Çalışma mesafesi:** Kamera yüzeye yaklaşık dik, 30–60 cm uzaklıkta. Uzunluk ve genişliğin mm cinsinden yazılması için bu mesafede cetvelle ölçülen `--mm-per-px` değeri verilir; verilmezse değerler piksel cinsinden gösterilir.

## Kurulum ve çalıştırma

Ortam: şartnamedeki referans ortam (T3 Gemstone OS v2026.1, Ubuntu 22.04 + `t3-gem-o1-edgeai` 11.0, `/boot/uEnv.txt` içinde `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` overlay'i etkin). Kendi kartımızda çekirdek 6.12.24-ti, onnxruntime-tidl 1.15.0. Kurulumdan sonra uygulama internet bağlantısı olmadan çalışır; ek bir apt paketi ya da indirme gerekmez (model ve test verisi repodadır).

**Değerlendirme (Jüri Heyeti'nin kullandığı yol, repo kök dizininden):**

```bash
python3 olcum/kontrol.py --takim altai
sudo python3 olcum/calistir.py --takim altai      # degerlendir.sh → test-seti/ → sonuc.json
```

**Canlı uygulama (C920 kartın USB portuna takılıyken):**

```bash
# USB kamera sürücüsü: kendi kartımızın imajında yüklü değildi; modül paketi kurulup yüklendi (bir kez, internet gerekir)
apt-cache search --names-only "kernel-module" | grep -i uvc      # paket adını doğrulayın
sudo apt-get install -y kernel-module-uvcvideo-$(uname -r)
echo uvcvideo | sudo tee /etc/modules-load.d/uvc.conf && sudo modprobe uvcvideo

# Uygulama (TIDL hızlandırıcısı root yetkisi ister)
sudo su
source /opt/t3-edgeai-env
cd takimlar/altai
python3 src/canli.py --esik 1.5 --min-alan 40                    # isteğe bağlı: --mm-per-px 0.4
```

`src/canli.py` seçenekleri: `--model / --artifacts` (varsayılan `model/`, 288×512), `--kaynak` (kamera, video dosyası ya da görüntü klasörü), `--esik` (çatlak kararı için skor farkı eşiği; yanlış alarmı azaltır), `--min-alan` (küçük lekeleri gizler), `--mm-per-px`, `--kayit demo.mp4`, `--sessiz`, `--cpu` (yalnızca CPU ile karşılaştırma için). Uygulama açılışta kameranın loş ışıkta kare hızını düşürmesini kapatır (sabit 30 FPS).

**Kendi kartımızda karşılaştığımız iki sorun ve çözümü:**

- USB kamera `/dev/video*` olarak görünmedi: çekirdekte `uvcvideo` modülü yoktu, yukarıdaki 2. adımla çözüldü.
- Bir açılışta TIDL `IPC: ERROR: Unable to create TX channels for CPU [c7x_1]` verdi: C7x #1 haberleşme kanalını açmamıştı (`ls /sys/bus/rpmsg/devices/ | grep chrdev` listesinde eksikti). Kartı yeniden başlatmak sorunu giderdi.

## Model

- **Mimari:** DeepLabV3+-lite: MobileNetV2 omurgası (ImageNet ön eğitimli; adım 4 ve adım 16 özellikleri), hafif ASPP (1×1, 3×3 dilation 6 ve 12; 128 kanal), derinlemesine ayrılabilir evrişimlerle hafifletilmiş kod çözücü. Normalizasyon `(x − 128) / 64` modelin içinde sabit bir BatchNorm katmanıdır; kart girişe yalnızca 0–255 RGB verir. 0,85 M parametre, 432×768 girişte 2,14 GMAC.
- **Giriş boyutu:** Model 432×768 kırpmalarla eğitildi. Ağ tamamen evrişimli olduğu için aynı ağırlıklar iki giriş boyutunda derlendi:
  - `model/` → **288×512 (teslim edilen, `degerlendir.sh` ve canlı uygulama bunu kullanır)**
  - `model_432/` → 432×768 (karşılaştırma için)
  Kartta test setinde iki sürüm aynı doğruluğu verdi; 288×512 yarı gecikmeyle çalıştığı için seçildi (bkz. Sonuçlar).
- **Model biçimi:** ONNX (opset 11); TIDL ile derlenmiş dosyalar `artifacts/` altında. Model dosyaları: `model/model.onnx`, `model/artifacts/`.
- **Görev türü:** Anlamsal bölütleme, 2 sınıf: `arkaplan`, `catlak`.
- **Başarım metriği ve gerekçesi:** Ana metrik **çatlak sınıfı IoU'su**; ek olarak F1 (Dice), precision ve recall. Çatlak pikselleri görüntünün yaklaşık %1,5'i olduğu için piksel doğruluğu yanıltıcıdır: her pikseli "arkaplan" diyen bir model bile %98 doğruluk alır. IoU ve F1 doğrudan çatlak sınıfını ölçer; hem yanlış alarmları hem kaçırılan çatlakları cezalandırır. İnce yapılarda IoU serttir: 3–4 piksel genişliğindeki bir çatlakta 1 piksellik kenar kayması bile skoru belirgin düşürür.
- **Eğitim verisi:**
  - Özgenel (2019), *Concrete Crack Segmentation Dataset*: ODTÜ binalarında çekilmiş 458 fotoğraf ve çatlak maskeleri (CC BY 4.0); 412 eğitim, 46 doğrulama.
  - **Kendi verimiz:** Takımca telefonla çekilen 63 çatlaklı yüzey fotoğrafı (sıva, beton, taş, fayans), makesense.ai ile poligon olarak etiketlendi (COCO JSON → `training/coco_maske.py` ile PNG maske). 11'i test için ayrıldı; kalan 52 fotoğrafın yaklaşık 6'sı doğrulama, geri kalanı eğitim (eğitimde 4 kat ağırlıkla örneklendi).
  - Ham fotoğraflar ve ODTÜ verisi boyut nedeniyle repoda yoktur; ODTÜ verisi yukarıdaki DOI'den indirilebilir.
- **Test verisi:** Kendi fotoğraflarımızdan eğitimde ve doğrulamada hiç kullanılmayan 11 görüntü (5, 12, 18, 24, 30, 36, 42, 48, 55, 61, 67), 1280×720, segmentasyon biçiminde (`test-seti/goruntuler`, `test-seti/maskeler` 0/1, `test-seti/siniflar.txt`). Bölme fotoğraf numarasına göre yapıldı; bazı test fotoğrafları eğitimdeki fotoğraflarla aynı yüzeyden çekilmiş olabilir. Demo videosundaki duvar hiçbir sette yoktur. Görüntülerde kişisel veri yoktur.
- **Eğitim süreci:** Google Colab (NVIDIA GPU), `training/catlak_egitim.ipynb`. 60 epoch × 400 rastgele kırpma, batch 8, AdamW + OneCycle (lr 1e-3), karışık duyarlık. Kayıp: ağırlıklı Cross-Entropy (çatlak ağırlığı 5) + Dice. Veri artırma: çatlağa odaklı rastgele ölçekli kırpma, yatay/dikey çevirme, parlaklık/kontrast, bulanıklık, gürültü, JPEG izi. Eğitim birkaç dakika sürdü; en iyi doğrulama IoU'suna göre seçildi.
- **Hızlandırıcıya derleme:** PyTorch → ONNX (opset 11) → TIDL 11_00_06_00 (`edgeai-tidl-tools`, x86 Ubuntu 22.04 / WSL2) ile `training/tidl_derle.py`. 8 bit nicemleme, gelişmiş bias kalibrasyonu (`accuracy_level 1`, 5 tur), eğitim verisinden 20 kalibrasyon karesi, giriş/çıkış veri dönüşümü C7x'te (`add_data_convert_ops 3`). Bu son ayar sıfırken dönüşüm ARM'da yapılıyor ve çıkarım 25 ms sürüyordu; C7x'e alınınca 12 ms'ye indi.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Ağın tüm katmanları C7x/MMA'da çalışır (96/96 düğüm, tek alt graf). Ağ, sınıf skorlarını 1/4 çözünürlükte verir (288×512 girişte 2×72×128). Son ×4 bilineer büyütme ve iki skorun karşılaştırılması (ArgMax) Arm çekirdekte yapılır. Bunun iki sebebi var: ArgMax katmanı TIDL 11.0 derleyicisinde kalibrasyonu kilitledi (modeli parçalara bölüp her parçayı ayrı derleyerek bulduk), ayrıca büyütmeyi ARM'a almak hızlandırıcıdan aktarılan veriyi 16 kat azalttı. Bilineer büyütme doğrusal olduğu için sonuç birebir aynıdır (ONNX ile doğrulandı: maske uyumu %100). Kamera okuma/MJPEG çözme, ön işleme, iskelet çıkarma ile uzunluk/genişlik ölçümü ve çizim de CPU'dadır; bunlar üç iş parçacıklı bir boru hattında (kamera → model → ekran) ve arka plan ölçüm iş parçacığında paralel çalışır.
- **Hazır model kullanıldıysa:** Omurga için torchvision'ın ImageNet ön eğitimli MobileNetV2 ağırlıkları (BSD-3-Clause) kullanıldı. ASPP, kod çözücü ve tüm ağ çatlak verisiyle eğitildi.

## Sonuçlar

Kendi kartımızda, `degerlendir.sh`'in çalıştırdığı `src/degerlendir.py` ile `test-seti/` (11 görüntü) üzerinde ölçülen değerler (`sonuc.json`):

| | 288×512 (`model/`, teslim) | 432×768 (`model_432/`) |
|---|---|---|
| Çatlak IoU | **0,4305** | 0,4238 |
| F1 (Dice) | 0,6019 | 0,5953 |
| Precision / Recall | 0,596 / 0,608 | 0,716 / 0,510 |
| Model gecikmesi ort. / p95 (ms) | **11,4 / 11,6** | 21,0 / 21,5 |
| Uçtan uca, diskten JPEG okuma dahil (ms) | 82 (12,2 FPS) | 106 (9,4 FPS) |
| Hızlandırıcı | C7x/MMA (TIDL) | C7x/MMA (TIDL) |

11 görüntüde iki sürüm arasındaki IoU farkı anlamlı değildir; iki sürümün doğruluğunun aynı, 288×512'nin gecikmesinin yarı olduğunu söylemek doğrudur. Uçtan uca süre, 1280×720 JPEG'lerin diskten okunup çözülmesini de içerir.

- **Canlı uygulama (C920, 864×480):** 288×512 modelle ekranda ~25–30 FPS, çıkarım ~12 ms. 432×768 modelle 16–18 FPS. FPS, son 1 saniyede ekrana çizilen kare sayısıdır.
- **Nicemleme ve çözünürlük etkisi:** Aynı 11 görüntüde float PyTorch modeli (432×768, Colab, eğitimdeki ön işlemeyle) IoU 0,503 / F1 0,670 verdi. Kartta 8 bit TIDL ile IoU 0,42–0,43 oldu; aradaki farkın bir kısmı nicemlemeden, bir kısmı değerlendirme ön işlemesindeki farklardan kaynaklanır.
- **Veri etkisi (etki alanı farkı):** Yalnızca ODTÜ verisiyle eğitilen ilk model ODTÜ doğrulamasında IoU 0,775 alırken bizim 63 fotoğrafımızda 0,237'de kaldı. Önizlemelerde en büyük hata fayans derzlerini, taş arası harcı ve boruları çatlak sanmasıydı. Kendi fotoğraflarımız eğitime katılınca bu yanlış alarmlar büyük ölçüde kayboldu (11 test görüntüsünde float IoU 0,503). Test setleri farklı olduğu için bu iki sayı doğrudan karşılaştırılmamalıdır.
- **Sınırlar ve sonraki adımlar:** Test seti küçük (11 görüntü), sonuçlar gürültülüdür; veri seti genişletildiğinde test seti de büyütülecek ve ayrı yüzeylerden seçilecektir. Etiket çokgenleri çoğu yerde çatlaktan geniş çizildiği için IoU, görsel başarının altında kalır. Kablo, derz ve gölge gibi ince koyu çizgilerde yanlış alarm görülebilir; `--esik` ve `--min-alan` bunu azaltır. Uzunluk iskelet adımlarından hesaplandığı için eğik çatlaklarda en fazla ~%8 fazla çıkabilir; genişlik model pikseli çözünürlüğündedir.

## Demo videosu

[YouTube bağlantısı (liste dışı): EKLENECEK]

Videoda kart, C920 kamera ve monitör aynı kadrededir. Kamera, eğitim ve test setinde bulunmayan gerçek bir çatlaklı duvar boyunca gezdirilir; çatlaklar ekranda canlı olarak işaretlenir, uzunluk/genişlik ve FPS gösterilir, ekranda modelin C7x/MMA (TIDL) üzerinde çalıştığı yazar. Çekim kesintisiz ve kurgusuzdur.

## Bu yarışmadaki katkı

Proje bu yarışma için sıfırdan geliştirilmiştir. Bu yarışma süresinde yapılanlar:

- 63 fotoğraflık kendi çatlak veri setimiz (çekim, poligon etiketleme, maske dönüşümü)
- DeepLabV3+-lite modelinin tasarımı (TIDL'de tamamen hızlandırıcıya inen katmanlar, kart için hafifletilmiş kod çözücü), eğitimi ve etki alanı farkının ölçülmesi
- TIDL derleme hattı ve sorun giderme: ArgMax'ın kalibrasyonu kilitlediğinin modeli parçalara bölerek bulunması, veri dönüşümünün C7x'e alınması, iki giriş boyutunun karşılaştırılması
- Kart üzerinde gerçek zamanlı uygulama: çok iş parçacıklı boru hattı, çatlak uzunluğu/genişliği ölçümü (iskelet + mesafe dönüşümü), canlı kamerada ~2 FPS'ten ~30 FPS'e optimizasyon
- Kendi kartımızda USB kamera sürücüsü ve C7x haberleşme sorunlarının teşhisi ve çözümü

## Kullanılan yapay zekâ araçları

- **Claude (Anthropic):** Proje boyunca yoğun olarak kullanıldı. Şartnamenin ve referans reponun incelenmesi; proje fikrinin tartışılması; eğitim not defterinin (`training/catlak_egitim.ipynb`), `training/coco_maske.py`, `training/tidl_derle.py` ve kart kodunun (`src/`) yazılması; TIDL derleme, kamera ve C7x sorunlarının teşhisi; bu README'nin taslağı Claude ile yapıldı.
- **Takımın yaptıkları:** Proje ve yöntem kararları, fotoğrafların çekilmesi ve etiketlenmesi, Colab'da eğitimin yürütülmesi, TIDL derlemesinin yapılması, tüm kodun kartta çalıştırılıp test edilmesi, ölçümler ve demo çekimi. Tablodaki bütün sayılar takımın kendi kartında ve kendi eğitiminde ölçülmüştür.

## Takım ve lisans

- **Takım:** ALTAI
- **Takım Kaptanı:** hasanclkk
- **Üyeler:** hasanclkk, taha-coban, iremcakmk
- **Danışman:** [var / yok]
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - *Concrete Crack Segmentation Dataset*, Ç. F. Özgenel, Mendeley Data, 2019, DOI: [10.17632/jwsn7tfbrp.1](https://doi.org/10.17632/jwsn7tfbrp.1), CC BY 4.0. İlgili yayın: Özgenel, Ç.F., Gönenç Sorguç, A. "Performance Comparison of Pretrained Convolutional Neural Networks on Crack Detection in Buildings", ISARC 2018.
  - MobileNetV2 ImageNet ağırlıkları ve PyTorch / torchvision (BSD-3-Clause)
  - TI Edge AI SDK, edgeai-tidl-tools, onnxruntime-tidl (TI lisansları), ONNX Runtime (MIT)
  - OpenCV (Apache 2.0), NumPy (BSD-3-Clause)
