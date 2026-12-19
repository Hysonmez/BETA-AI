# Düşük Işıkta Gerçek Zamanlı Görüntü İyileştirme

T3 Gemstone O1 üzerindeki yerleşik TIDL derin öğrenme hızlandırıcısı kullanılarak düşük ışıklı kamera görüntülerinin gerçek zamanlı ve çevrimdışı olarak iyileştirilmesi.

## Problem ve kullanım senaryosu

Düşük aydınlatma koşulları, kamera tabanlı gömülü görme sistemlerinde kontrast kaybına ve yüksek gürültüye yol açarak algılama başarımını düşürür. Otonom kara araçlarının tünel giriş-çıkışlarında ve gece sürüşlerinde trafik levhası ile şerit algılaması, insansız hava araçlarının düşük ışıklı arama-kurtarma veya denetim görevleri ve yetersiz aydınlatmalı endüstriyel tesislerde güvenlik ile barkod/QR okuma süreçleri bu sorundan doğrudan etkilenir. Görüntülerin uzak bir sunucuya aktarılıp işlenmesi yüksek gecikmeye, bant genişliği kısıtlarına ve bağlantı kesintisi riskine neden olur. Bu nedenle görüntü iyileştirme işleminin internet bağlantısına ihtiyaç duymadan, doğrudan uç cihaz üzerinde düşük gecikmeyle gerçekleştirilmesi gerekir.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1, AM67A işlemci ve yerleşik TIDL derin öğrenme hızlandırıcısı
- **Kamera:** Raspberry Pi High Quality Camera, IMX477 sensör
- **Lens:** 6 mm IR CCTV lens
- **Bağlantı:** Kamera karta MIPI CSI şerit kablo ile doğrudan bağlıdır. USB Type-C bağlantısı yalnızca güç ve geliştirme erişimi için kullanılmaktadır; çıkarım süreci internet bağlantısı olmadan doğrudan kart üzerinde çalışır.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Gerekli tüm Python kütüphaneleri referans ortamda hazır bulunduğundan ek `pip` veya `apt` paketi gerekmez. Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır.

```bash
# 1. Repoyu klonlayın
git clone [https://github.com/t3gemstone/challenge-01.git](https://github.com/t3gemstone/challenge-01.git)
cd challenge-01

# 2. Canlı kamera çıkarımını çalıştırma
cd takimlar/itu-cezeri
sudo bash -c 'source /opt/t3-edgeai-env && camera-isp-sdk setup && python3 src/live_enhance4.py --pkt model'

# 3. test-seti/ ile değerlendirme
cd ../..
sudo python3 olcum/calistir.py --takim itu-cezeri
```

## Model

- **Mimari:** Zero-DCE++ yaklaşımından yararlanılarak PyTorch ile sıfırdan geliştirilmiş `ZeroDCEPlusPlus` ağı. 7 katmanlı derinlemesine ayrılabilir evrişim blokları, 32 kanal ve 2 ölçek faktörü içerir. Model giriş boyutu `512×384` RGB, çalışma çözünürlüğü `640×480`.
- **Model biçimi:** ONNX (`hib.onnx`, 48 KB) ve INT8 TIDL derleme çıktıları (`artifacts/`, 1,5 MB).
- **Model dosyaları:** `model/hib.onnx` ve `model/artifacts/`.
- **Görev türü:** Düşük ışık görüntü iyileştirme.
- **Başarım metriği ve gerekçesi:** Birincil metrik PSNR, ek metrik SSIM olarak belirlenmiştir. PSNR iyileştirilmiş görüntünün aydınlık referansa göre piksel düzeyindeki yakınlığını ve gürültü oranını ölçerken, SSIM kenar ve yapısal detayların korunma düzeyini doğrular.
- **Eğitim verisi:** Kaggle `soumikrakshit/lol-dataset` (`eval15`: 14 çift, `OUR485`: 94 çift; lisans belirtilmemiş) ve Hugging Face `okhater/lolv2-real` (1003 çift; Apache-2.0) kaynaklarından derlenen `600×400` PNG karanlık–aydınlık çiftleri dHash tabanlı benzerlik elemesinden geçirilerek **510 eğitim** ve **63 doğrulama** çiftine ayrılmıştır. Eğitim verisi repoda paylaşılmamaktadır.
- **Test verisi:** `test-seti/` klasörü `girdi/` ve `hedef/` alt klasörlerinden oluşan eşleştirilmiş görüntü çiftlerini içerir. Tüm test çiftleri eğitim ve kalibrasyon verisinden bağımsız olarak RPi HQ kamera ile yeni sahnelerden toplanmıştır. *(Kesin örnek sayısı test seti eklendiğinde güncellenecektir.)*
- **Eğitim süreci:** Kaggle üzerinde NVIDIA Tesla T4 GPU ile `640×480` çözünürlükte, 150 epoch, `batch_size=8`, `lr=2e-4` ve hibrit kayıp fonksiyonu (L1, SSIM, uzamsal tutarlılık, pozlama, renk sabitliği ve aydınlatma düzgünlüğü) kullanılarak sıfırdan eğitilmiştir. Eğitim ve derleme adımları `training/` altındadır.
- **Hızlandırıcıya derleme:** Ubuntu ortamında TI `edgeai-tensorlab` araçları ile `hib.onnx` dosyası 8-bit nicemleme ve 45 karanlık kalibrasyon görüntüsü kullanılarak TIDL için derlenmiştir.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Eğri haritasını üreten sinir ağı gövdesindeki 24 düğümün tamamı tek alt grafik olarak TIDL hızlandırıcısında çalışır. Eğri haritasının çalışma çözünürlüğüne ölçeklenmesi ve 8 adımlı eğri iyileştirme denkleminin uygulanması CPU üzerinde 1024 seviyeli arama tablosu ile gerçekleştirilir.
- **Hazır model kullanıldıysa:** Hazır ağırlık kullanılmamıştır; model sıfırdan yazılıp eğitilmiştir.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde elde edilecek kesin ölçüm sonuçları test seti eklendikten sonra güncellenecektir.

| Metrik | Değer |
|---|---|
| PSNR (dB) | Güncellenecek |
| SSIM | Güncellenecek |
| FPS | Güncellenecek |
| Gecikme ortalama / p95 (ms) | Güncellenecek |

Sinir ağı gövdesinin tamamının TIDL hızlandırıcısına aktarılmasıyla çıkarım süresi ~40 ms seviyesine indirilmiş, 8 adımlı eğri işleminin CPU üzerinde LUT ile ayrıştırılması sayesinde yüksek çözünürlükte görüntü keskinliği korunmuştur.

## Demo videosu

YouTube demo videosu bağlantısı yüklendikten sonra eklenecektir. Video; donanım düzeneğini, ortam ışıklarının kapatılarak düşük ışıkta gerçek zamanlı çıkarım yapılmasını ve ham görüntüde okunamayan detayların iyileştirilmiş çıktıda görünür hâle gelmesini kesintisiz biçimde göstermektedir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Model mimarisinin sıfırdan PyTorch ile tasarlanması, veri seti temizleme ve sahne bazlı bölme hattının kurulması, modelin eğitilmesi, ONNX dönüşümü, INT8 nicemleme ile TIDL derlemesi ve LUT tabanlı hibrit gerçek zamanlı çıkarım hattının T3 Gemstone O1 üzerinde geliştirilmesi bu yarışma kapsamında gerçekleştirilmiştir.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde mimari ve kod taslağı oluşturma, hata ayıklama, TIDL derleme ve çıkarım hattı optimizasyonu ile teknik dokümantasyonun düzenlenmesi aşamalarında Gemini ve Claude yapay zekâ araçlarından yararlanılmıştır.

## Takım ve lisans

- **Takım:** İTÜ Cezeri
- **Takım Kaptanı:** `@sevvaltkn`
- **Üyeler:** `@kerimsyts`, `@cemalerkam`, `@bgurdal26-bip` *(son üye eklenecek)*
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - `okhater/lolv2-real` veri seti, Hugging Face — Apache License 2.0
  - `soumikrakshit/lol-dataset` veri seti, Kaggle (Wei et al., BMVC 2018) — lisans belirtilmemiş; eğitim verisi repoda dağıtılmamaktadır
  - Zero-DCE++ mimari referansı (Li et al., IEEE TPAMI 2021) — yalnızca mimari prensipler referans alınmış, kod sıfırdan yazılmıştır
  - PyTorch (BSD-3-Clause), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), ONNX Runtime (MIT), TI Edge AI / TIDL SDK