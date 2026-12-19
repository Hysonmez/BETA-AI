# Düşük Işıkta Gerçek Zamanlı Görüntü İyileştirme (T3-GEM-01)

T3 Gemstone O1 üzerindeki TIDL yapay zekâ hızlandırıcısı (NPU) kullanılarak düşük ışıklı kamera görüntülerinin gerçek zamanlı ve çevrimdışı olarak iyileştirilmesi.

## Problem ve kullanım senaryosu

İnsansız Hava Araçları (İHA) ile gece veya düşük ışıklı ortamlarda gerçekleştirilen otonom görevlerde (örneğin TEKNOFEST Sürü İHA yarışmasındaki renkli bölge tespiti ve QR kod okuma görevleri) ham kamera görüntüleri yetersiz kontrast ve karanlık nedeniyle algılama algoritmalarının başarımını ciddi ölçüde düşürmektedir. Görüntülerin uzak bir sunucuya veya yer istasyonuna aktarılıp işlenmesi hem yüksek gecikmeye hem de bağlantı kopması riskine yol açar. Bu nedenle iyileştirme işleminin internet bağlantısına ihtiyaç duymadan, doğrudan araç üzerindeki T3-GEM-01 kartında düşük gecikmeyle (uçta) çalışması gerekmektedir.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (AM67A, yerleşik TIDL NPU)
- **Kamera:** Raspberry Pi High Quality (HQ) Camera (IMX477 sensör)
- **Lens:** 6 mm IR CCTV lens (diyafram en açık konumda sabit)
- **Bağlantı:** Kamera karta MIPI CSI şerit kablo ile doğrudan bağlıdır. Geliştirme ve canlı önizleme sırasında bilgisayar yalnızca USB Type-C üzerinden güç ve SSH bağlantısı için kullanılmıştır; tüm yapay zekâ çıkarımı çevrimdışı olarak kart üzerinde çalışır.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Gerekli tüm Python kütüphaneleri (`opencv`, `numpy`, `onnxruntime`) referans ortamda hazır kurulu olduğundan ek `pip` veya `apt` paketi gerekmemektedir. Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır.

```bash
# 1. Repoyu klonlayın (ek Python veya sistem paketi kurulumu gerekmez)
git clone https://github.com/t3gemstone/challenge-01.git
cd challenge-01

# 2. Canlı kamera çıkarımını çalıştırma (takım klasörü içinden, root yetkisiyle)
cd takimlar/itu-cezeri
sudo bash -c 'source /opt/t3-edgeai-env && camera-isp-sdk setup && python3 src/live_enhance4.py --pkt model'

# 3. test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
cd ../..
sudo python3 olcum/calistir.py --takim itu-cezeri
```

## Model

- **Mimari:** Zero-DCE++ (Li et al., TPAMI 2021) makalesinden esinlenilerek PyTorch ile sıfırdan yazılmış `ZeroDCEPlusPlus` (`num_channels=32`, `scale_factor=2`, 7 katmanlı `DepthwiseSeparableConv` simetrik kodlayıcı-çözücü). Model giriş boyutu `512×384` (RGB, `[0, 1]`), çalışma çözünürlüğü `640×480`.
- **Model biçimi:** ONNX (`hib.onnx`, 48 KB) + TIDL derlenmiş INT8 artefaktları (`artifacts/`, 1,5 MB).
- **Model dosyaları:** Doğrudan `model/` klasöründe (`model/hib.onnx` ve `model/artifacts/`).
- **Görev türü:** Düşük ışık görüntü iyileştirme (Low-Light Image Enhancement).
- **Başarım metriği ve gerekçesi:** **PSNR (dB)** birincil metrik, **SSIM** ek metrik olarak kullanılmıştır. Piksel tabanlı iyileştirme görevlerinde PSNR, iyileştirilmiş görüntünün aydınlık referansa göre gürültü ve parlaklık yakınlığını doğrudan ölçer; SSIM ise yapısal detay ve okunabilirliğin (ör. QR kod, nesne kenarları) ne kadar korunduğunu doğrular.
- **Eğitim verisi:** Kaggle `soumikrakshit/lol-dataset` (`eval15`: 14 çift, `OUR485`: 94 çift; sayfa lisansı belirtilmemiş / Unknown) ve Hugging Face `okhater/lolv2-real` (1003 çift; Apache-2.0 lisansı) kaynaklarından derlenen `600×400` PNG iç mekan karanlık–aydınlık çiftleri (toplam 1111 ham çift) benzer/tekrarlı kareler elenerek temizlenmiş; **510 eğitim çifti** ve **63 doğrulama çifti** olarak ayrılmıştır. Eğitim verisi repoda paylaşılmamaktadır.
- **Test verisi:** `test-seti/` klasörü `girdi/` (karanlık) ve `hedef/` (aydınlık referans) alt klasörlerinden oluşan eşleştirilmiş görüntü çiftlerini içerir. Tüm test çiftleri eğitim ve kalibrasyon verisinden tamamen bağımsız olarak RPi HQ kamera ile yeni sahnelerden çekilmiştir. *(Kesin örnek sayısı test seti eklendiğinde güncellenecektir.)*
- **Eğitim süreci:** Kaggle üzerinde NVIDIA Tesla T4 GPU ile `640×480` çözünürlükte, 150 epoch (~40 dakika), `channels=32`, `scale_factor=2`, `normal_prob=0.25`, `w_exp=0.1` ayarlarıyla sıfırdan eğitilmiştir. Mimari ve derleme adımları `training/` altındadır.
- **Hızlandırıcıya derleme:** Ubuntu ana bilgisayarda TI `edgeai-tensorlab` / `gemstone-edgeai` ortamında `hib.onnx` (`512×384`) dosyası 8-bit (INT8) nicemleme ve 45 karanlık kalibrasyon görüntüsü (30 eğitim setinden, 15 kamera çekimi) ile TIDL NPU için derlenmiştir.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Eğri haritasını (`A`) üreten sinir ağı gövdesindeki **24/24 düğümün tamamı (1 alt grafik)** TIDL NPU üzerinde çalışır (~40 ms). Çıktı eğri haritasının çalışma çözünürlüğüne büyütülmesi ve 8 adımlı eğri formülünün (`I_n = I_{n-1} + A * (I_{n-1}^2 - I_{n-1})`) uygulanması CPU üzerinde 1024 seviyeli LUT ile yapılır.
- **Hazır model kullanıldıysa:** Hazır ağırlık kullanılmamıştır; model mimarisi makaledeki prensiplere göre sıfırdan yazılıp sıfırdan eğitilmiştir.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde elde edilecek kesin değerlendirme sonuçları test seti çekimi tamamlandıktan sonra bu tabloya eklenecektir. Canlı kamera çıkarımında TIDL NPU üzerinde tek kare çıkarım süresi ~40 ms, uçtan uca canlı akış hızı ~7 FPS olarak ölçülmüştür.

| Metrik | Değer |
|---|---|
| PSNR (dB) | Güncellenecek |
| SSIM | Güncellenecek |
| FPS | Güncellenecek |
| Gecikme ortalama / p95 (ms) | Güncellenecek |

Yalnızca CPU yerine 24/24 düğümün TIDL NPU'ya aktarılmasıyla model çıkarımı ~40 ms seviyesine indirilmiş, 8 adımlı eğri işleminin CPU'da LUT ile ayrılması sayesinde yüksek çözünürlükte keskinlik korunmuştur.

## Demo videosu

YouTube demo videosu bağlantısı yüklendikten sonra eklenecektir. Video; T3-GEM-01 ve 6 mm lensli RPi HQ kamera düzeneğini, atölye ışıklarının kapatılıp gerçek karanlıkta canlı NPU çıkarımı yapılmasını ve ham görüntüde okunamayan QR kodun iyileştirilmiş çıktı üzerinden telefonla anında okunmasını kesintisiz ve kurgusuz şekilde göstermektedir.

## Bu yarışmadaki katkı

Proje fikri, TEKNOFEST Sürü İHA yarışması hazırlıklarında gece uçuşlarında yaşanan düşük ışıkta renkli bölge ve QR kod algılama sorunundan doğmuştur. Model mimarisinin sıfırdan yazılması, eğitilmesi, 512×384 çözünürlükte TIDL NPU (INT8) için derlenmesi ve T3-GEM-01 üzerinde gerçek zamanlı LUT tabanlı çıkarım hattının geliştirilmesi tamamen bu yarışma kapsamında yapılmıştır.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde kod yazımı, hata ayıklama, TIDL optimizasyonu ve dokümantasyon hazırlığı için üretken yapay zekâ asistanlarından (Gemini vb.) faydalanılmıştır.

## Takım ve lisans

- **Takım:** İTÜ Cezeri
- **Takım Kaptanı:** `@sevvaltkn`
- **Üyeler:** `@kerimsyts`, `@cemalerkam`, `@bgurdal26-bip` *(son üye eklenecek)*
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - `okhater/lolv2-real` veri seti (Hugging Face) — Apache License 2.0
  - `soumikrakshit/lol-dataset` veri seti (Kaggle; özgün çalışma: Wei et al., BMVC 2018) — Kaggle sayfasında lisans belirtilmemiş (Unknown); eğitim verisi repoda dağıtılmamaktadır
  - Zero-DCE++ mimari referansı (Li et al., IEEE TPAMI 2021) — yalnızca mimari tasarım referans alınmış, kod sıfırdan yazılmıştır
  - PyTorch (BSD-3-Clause), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), ONNX Runtime (MIT), TI Edge AI / TIDL SDK