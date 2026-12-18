# Güneş Paneli Kirlenme Kaynaklı Güç Kaybı Tahmini

Güneş panelinin kamera görüntüsünden toz ve kirin yol açtığı güç kaybını (yüzde) T3-GEM-O1'in yapay zekâ hızlandırıcısında, internetsiz ve gerçek zamanlı tahmin eden bir sistem.

## Problem ve kullanım senaryosu

Panellerde biriken toz, toprak ve kuş pisliği üretimi fark edilmeden düşürür; temizlik zamanı çoğunlukla göz kararıyla belirlenir. Sistem, panele bakan bir kameranın görüntüsünden anlık güç kaybını tahmin eder ve kayıp %10'u aştığında temizlik önerir.

Kirli alanın oranı tek başına yeterli değildir: seri bağlı hücrelerde tek bir hücreyi kapatan küçük bir leke bile akımı orantısız düşürebilir. Model, kirin miktarını, rengini ve dağılımını birlikte değerlendirir. Bunun klasik bir görüntü işleme yöntemine katkısı "Sonuçlar" bölümünde karşılaştırılır.

Uçta çalışmanın gerekçesi: güneş santralleri çoğunlukla kırsal alanlarda, kısıtlı ya da ücretli bağlantıyla çalışır. Görüntüleri buluta göndermek yerine panel başındaki düşük güçlü bir kartta çıkarım yapmak bant genişliği ve gecikme sorununu ortadan kaldırır.

## Donanım düzeneği

- **Kart:** T3-GEM-O1 (TI AM67A, C7x/MMA derin öğrenme hızlandırıcısı)
- **Görüntü kaynağı:** Panele bakan sabit RGB kamera. Geliştirme ve değerlendirme, DeepSolarEye veri setindeki gerçek panel kamerası kayıtlarıyla yapılmıştır (bkz. Model → Eğitim verisi).
- **Bağlantı:** Uzaktan erişim kartlarında çevre birimi bulunmadığından demo, eğitimde kullanılmayan bir günün kayıtlı kareleri gerçek zamanlı akış olarak verilerek çalıştırılmıştır (bkz. Demo videosu).

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (takım klasöründe)
pip install -r requirements.txt

# Uygulamayı çalıştırma: kart üzerinde web arayüzü (canlı akış ve görsel yükleme)
sudo su
source /opt/t3-edgeai-env
python3 src/web_demo.py --kareler ~/demo --model model
# Tarayıcıda http://localhost:8080 (uzaktan: ssh -p 2222 -L 8080:localhost:8080 <kullanici>@<sunucu>)
# Masaüstü penceresiyle alternatif: python3 src/canli_demo.py --kareler ~/demo --model model

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim haven
```

Model derlenmiş halde (`model/model.onnx` ve `model/artifacts/`) repoda bulunur; kartta derleme yapılmaz. `src/cikarim.py`, `TIDLExecutionProvider` mevcutsa ve `model/artifacts/` varsa modeli hızlandırıcıda, değilse CPU'da çalıştırır ve hangi sağlayıcının kullanıldığını her çalıştırmada yazdırır.

Edge AI paketi kurulu olmayan bir kartta (ör. uzaktan erişim kartları) yalnız CPU ile denemek için:

```bash
python3 -m pip install --target ~/ort-cpu onnxruntime numpy pillow   # yalnızca /home altına kurar
PYTHONPATH=~/ort-cpu python3 src/degerlendir.py --test-seti test-seti --model model --sonuc cikti/sonuc_cpu.json --cpu
PYTHONPATH=~/ort-cpu python3 src/web_demo.py --kareler ~/demo
```

## Model

- **Mimari:** MobileNetV2 (ImageNet ön eğitimli) + tek çıktılı regresyon başı; giriş 192×192 RGB. Normalizasyon modelin içinde 1×1 konvolüsyon olarak bulunur, çıktı sigmoid × 100.
- **Model biçimi:** ONNX (opset 11), TIDL ile 8 bit derlenmiş.
- **Model dosyaları:** `model/model.onnx`, `model/artifacts/`
- **Görev türü:** Görüntüden regresyon (güç kaybı, yüzde)
- **Başarım metriği ve gerekçesi:** Ortalama mutlak hata (MAE, yüzde puan). Tahminin gerçek güç kaybını ortalama kaç puan ıskaladığını doğrudan söyler ve temizlik kararına çevrilebilir. Ek olarak RMSE, R², kaybın %10'un üstünde olduğu kritik örneklerde MAE ve "temizlik önerilir" kararının doğruluğu raporlanır.
- **Eğitim verisi:** DeepSolarEye / Solar Panel Soiling Image Dataset (45.754 görüntü, 192×192). Etiketler fiziksel ölçümdür: kirletilen panelin gücü, yan yana duran temiz referans panelin gücüyle karşılaştırılarak yüzde kayıp hesaplanmıştır. Işınımı 0,1'in altındaki karanlık kareler atılmıştır. Veri günlere göre bölünmüştür; eğitim, doğrulama ve test farklı günlerden oluşur.
- **Test verisi:** `test-seti/` eğitimde ve doğrulamada hiç kullanılmamış iki günden, kayıp aralığına göre katmanlı örneklenmiş en fazla 480 görüntüdür (`ornekler/`, `etiketler.csv`: `dosya_adi,deger`; değer yüzde güç kaybıdır). Her örneğin kaynak dosyası ve zamanı `meta.csv` dosyasındadır. Art arda kareler birbirine çok benzediği için rastgele değil, güne göre bölme yapılmıştır.
- **Eğitim süreci:** `training/veri_hazirla.py` (güne göre bölme, test seti), `training/baseline.py` (klasik yöntem), `training/egit.py` (eğitim, test, ONNX). Huber kaybı, AdamW, OneCycle öğrenme oranı; her günden her 3. kare kullanılır. Son model, doğrulama günleri de eğitime katılarak (`--tum-veri --adim 4 --epok 5`) GPU'suz bir dizüstü bilgisayarın CPU'sunda eğitilmiştir. Test günlerine eğitim ve model seçimi sırasında hiç bakılmamış, test seti yalnızca bir kez, son modelin raporlanması için kullanılmıştır.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00, `c7x_firmware_version` 11_00_00_00, 8 bit, eğitim setinden rastgele seçilmiş 50 kalibrasyon görüntüsüyle (`training/tidl_derle.py`). Derleme kartta yapılamadığı için x86 Ubuntu 22.04 (WSL2) üzerinde yapılmıştır; giriş şekli derlemeden önce 1×3×192×192 olarak sabitlenmiştir (`training/sekil_duzelt.py`; hesabı değiştirmez, MAE aynı kalır). Üretilen `subgraph_0_tidl_net.bin` başlığı (`0x20250429`) 11.0 firmware ile uyumludur.
- **Hızlandırıcıda / CPU'da çalışan kısım:**

  | Birim | Çalışan kısım |
  |---|---|
  | C7x/MMA (TIDL) | Ağın tamamı, tek alt grafik: içe gömülü normalizasyon (1×1 konvolüsyon), MobileNetV2 gövdesi (Conv, Clip/ReLU6, Add), GlobalAveragePool, Flatten, Gemm, Sigmoid, ×100 çarpımı. Ayrıntılı liste: `model/artifacts/allowedNode.txt` |
  | CPU (Arm Cortex-A53) | JPEG okuma ve 192×192'ye ölçekleme, eksen düzenleme; dağılım dışı tespit için 1280 boyutlu öznitelik vektörünün 2.000 örneklik bankayla kosinüs benzerliği (NumPy); web arayüzü |
- **Dağılım dışı görüntü tespiti:** Model yalnızca sabit kameradan yakın çekilmiş tek panel görüntüleriyle eğitildi; havadan santral fotoğrafı gibi bambaşka görüntülerde tahmin anlamsızdır. Model ikinci bir çıktı olarak 1280 boyutlu öznitelik vektörünü verir; kartta bu vektörün eğitim görüntülerinden oluşan 2.000 örneklik bankaya ortalama kosinüs benzerliği (en yakın 5) hesaplanır. Eşik, günler birer birer bankadan çıkarılarak (leave-one-day-out) ölçülen benzerlik dağılımının alt ucundan seçilmiştir (ayrıntılar `model/dagilim_ozeti.json`). Benzerlik eşiğin altındaysa görüntü "desteklenmiyor" sayılır ve temizlik önerisi verilmez (`training/dagilim_disi.py`, `model/dagilim.npz`). Test setindeki MAE bu tespitten bağımsız olarak tüm örneklerle hesaplanır.
- **Geniş çekim görüntüler için iki aşamalı analiz (deneysel):** Dağılım dışı tespit bir görüntüyü yakın çekim tek panel olarak tanımazsa (ör. havadan santral fotoğrafı), web arayüzünde ikinci bir hat çalışır: (1) panel yüzeyleri renk kuralları ve morfolojik işlemlerle ayrılır; toprak, bitki, gölge ve gökyüzü elenir, panelle çevrili kirli yamalar maskeye katılır; (2) yalnızca panel piksellerinde toz/toprak rengi ve beyaz leke oranı ölçülür (`src/panel_bolme.py`). Bu çıktı bir güç kaybı tahmini değil, doğrulanmamış bir görsel kirlilik indeksidir; bu tür görüntüler için ölçülmüş etiket bulunmadığından jüri değerlendirmesine katılmaz. Panel kenarına taşan ya da panelin tamamını kaplayan kir eksik ölçülür.
- **Hazır model kullanıldıysa:** torchvision MobileNetV2 ImageNet ağırlıkları (BSD-3-Clause) başlangıç noktası olarak kullanılmış, model bu veri setiyle yeniden eğitilmiştir.

## Sonuçlar

Tüm sonuçlar `test-seti/` (eğitimde ve doğrulamada kullanılmamış iki günden 480 görüntü) üzerindedir. Gecikme, görüntü okuma + ön işleme + çıkarımı kapsar; 10 ısınma turundan sonra ölçülmüştür.

### Kart üzerinde (T3-GEM-O1, uzaktan erişim kartları, yalnız CPU)

| | Kart o1-14 | Kart o1-09 |
|---|---|---|
| MAE (yüzde puan) | **13,06** | **13,06** |
| RMSE / R² | 17,50 / 0,372 | 17,50 / 0,372 |
| MAE, kayıp ≥ %10 / < %10 | 14,59 / 4,91 | 14,59 / 4,91 |
| "Temizlik önerilir" (eşik %10) karar doğruluğu | %84,8 | %84,8 |
| FPS | 7,36 | 7,41 |
| Gecikme ortalama / p95 (ms) | 135,8 / 150,8 | 135,0 / 150,7 |
| Sağlayıcı | CPUExecutionProvider | CPUExecutionProvider |

İki farklı kartta sonuçlar birbirinin aynısıdır; ölçüm tekrarlanabilirdir.

### Klasik yöntem ile karşılaştırma (aynı test seti)

| Yöntem | MAE (yüzde puan) |
|---|---|
| Elle tasarlanmış renk (HSV) öznitelikleri + doğrusal regresyon (`training/baseline.py`) | 16,61 |
| **MobileNetV2 regresyon (bu proje)** | **13,06** (hatada %21 azalma) |

### TIDL (C7x) durumu

Model TIDL için derlenmiş ve repoya eklenmiştir (tek alt grafik, ağın tamamı C7x'te). Erişebildiğimiz uzaktan erişim kartlarında (o1-14, o1-01, o1-09) `t3-gem-o1-edgeai` paketi kurulu olmadığından (`/opt/t3-edgeai-env` yok) ve şartname uzak kartlarda sistem paketlerinin değiştirilmesini yasakladığından TIDL ölçümü yapılamamıştır. Referans ortamda (paket kurulu) kod `model/artifacts/` klasörünü otomatik olarak kullanır; kullanılan sağlayıcı `sonuc.json` içindeki `ek_metrikler.tidl_kullanildi` alanında görülür. 8 bit nicemlemenin doğruluğu bir miktar değiştirmesi, gecikmenin ise CPU'ya göre belirgin biçimde düşmesi beklenir; bu bir ölçüm değil, beklentidir.

### Sınırlamalar

- R² 0,37'dir: model temiz ve hafif kirli panelleri iyi ayırır (kayıp < %10 iken MAE 4,9), ağır kirlenmede hata büyür (MAE 14,6).
- Model tek bir sabit kamera kurulumunun verisiyle eğitilmiştir; farklı panel tipi, açı ve ışıkta tahminler doğrulanmamıştır. Bu tür görüntüler dağılım dışı tespitle ayıklanmaya çalışılır, ancak tespit kusursuz değildir.
- Gelecek çalışmalar: ardışık karelerde zamansal yumuşatma, farklı kurulumlardan veri, 16 bit TIDL derlemesiyle doğruluk/hız dengesi.

## Demo videosu

Video: [Demo videosu (65 sn)](https://github.com/furkanmetin0/heaven/blob/main/takimlar/heaven/docs/demo.mp4)

Fiziksel kartımız bulunmadığından demo, T3 uzaktan erişim kartında çekilmiştir (forumda uzaktan erişimle demo kaydına kısıtlama olmadığı belirtilmiştir). Web arayüzü kartta çalışır ve SSH tüneliyle görüntülenir; videoda kart terminali ve kullanılan çıkarım sağlayıcısı da gösterilir. Girdi olarak eğitimde ve doğrulamada kullanılmayan bir güne (22 Haziran 2017, test günü) ait gerçek panel kamerası kareleri zaman sırasıyla gerçek zamanlı akış olarak verilmiş; her karede tahmin edilen ve fiziksel olarak ölçülen güç kaybı aynı ekranda birlikte gösterilmiştir. Bu gün eğitimde kullanılmadığından modelin test verisinden avantaj sağlamadığı görülebilir. Uzak kartlarda Edge AI paketi bulunmadığından video CPU modunda çekilmiştir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): proje fikrinin değerlendirilmesi, kod iskeletinin (veri hazırlama, eğitim, TIDL derleme, değerlendirme ve demo betikleri) hazırlanması ve dokümantasyon.

## Takım ve lisans

- **Takım:** heaven
- **Takım Kaptanı:** furkanmetin0
- **Üyeler:**
Alkm-askn,
efe12200,
rabiaocal,
Sadikismail
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** DeepSolarEye / Solar Panel Soiling Image Dataset, Creative Commons Attribution-NonCommercial-ShareAlike 2.0 (test setindeki görüntüler bu lisansla paylaşılır). Kaynak: S. Mehta, A. P. Azad, S. A. Chemmengath, V. Raykar, S. Kalyanaraman, "DeepSolarEye: Power Loss Prediction and Weakly Supervised Soiling Localization via Fully Convolutional Networks for Solar Panels", IEEE WACV 2018. MobileNetV2 ağırlıkları: torchvision (BSD-3-Clause). PyTorch, ONNX Runtime, Pillow, NumPy, OpenCV.
