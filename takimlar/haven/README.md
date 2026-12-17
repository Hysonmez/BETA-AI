# Güneş Paneli Kirlenme Kaybı Tahmini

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

Model derlenmiş halde (`model/model.onnx` ve `model/artifacts/`) repoda bulunur; kartta derleme yapılmaz.

## Model

- **Mimari:** MobileNetV2 (ImageNet ön eğitimli) + tek çıktılı regresyon başı; giriş 192×192 RGB. Normalizasyon modelin içinde 1×1 konvolüsyon olarak bulunur, çıktı sigmoid × 100.
- **Model biçimi:** ONNX (opset 11), TIDL ile 8 bit derlenmiş.
- **Model dosyaları:** `model/model.onnx`, `model/artifacts/`
- **Görev türü:** Görüntüden regresyon (güç kaybı, yüzde)
- **Başarım metriği ve gerekçesi:** Ortalama mutlak hata (MAE, yüzde puan). Tahminin gerçek güç kaybını ortalama kaç puan ıskaladığını doğrudan söyler ve temizlik kararına çevrilebilir. Ek olarak RMSE, R², kaybın %10'un üstünde olduğu kritik örneklerde MAE ve "temizlik önerilir" kararının doğruluğu raporlanır.
- **Eğitim verisi:** DeepSolarEye / Solar Panel Soiling Image Dataset (45.754 görüntü, 192×192). Etiketler fiziksel ölçümdür: kirletilen panelin gücü, yan yana duran temiz referans panelin gücüyle karşılaştırılarak yüzde kayıp hesaplanmıştır. Işınımı 0,1'in altındaki karanlık kareler atılmıştır. Veri günlere göre bölünmüştür; eğitim, doğrulama ve test farklı günlerden oluşur.
- **Test verisi:** `test-seti/` eğitimde ve doğrulamada hiç kullanılmamış iki günden, kayıp aralığına göre katmanlı örneklenmiş en fazla 480 görüntüdür (`ornekler/`, `etiketler.csv`: `dosya_adi,deger`; değer yüzde güç kaybıdır). Her örneğin kaynak dosyası ve zamanı `meta.csv` dosyasındadır. Art arda kareler birbirine çok benzediği için rastgele değil, güne göre bölme yapılmıştır.
- **Eğitim süreci:** `training/veri_hazirla.py` (güne göre bölme, test seti), `training/baseline.py` (klasik yöntem), `training/egit.py` (eğitim, test, ONNX). Huber kaybı, AdamW, OneCycle öğrenme oranı; her günden her 3. kare kullanılır. Ortam ve süre: sonuçlar kesinleşince eklenecek.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00, `c7x_firmware_version` 11_00_00_00, 8 bit, eğitim setinden kalibrasyon görüntüleriyle (`training/tidl_derle.py`).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Normalizasyon dahil tüm ağ TIDL'de çalışacak şekilde tasarlanmıştır; CPU'da yalnızca JPEG okuma ve eksen düzenleme kalır. Derleme günlüğüne göre kesin dağılım sonuçlarla birlikte eklenecek.
- **Dağılım dışı görüntü tespiti:** Model yalnızca sabit kameradan yakın çekilmiş tek panel görüntüleriyle eğitildi; havadan santral fotoğrafı gibi bambaşka görüntülerde tahmin anlamsızdır. Model ikinci bir çıktı olarak 1280 boyutlu öznitelik vektörünü verir; kartta bu vektörün eğitim görüntülerinden oluşan 2.000 örneklik bankaya ortalama kosinüs benzerliği (en yakın 5) hesaplanır. Benzerlik, bankaya alınmayan eğitim karelerinin alt %0,5'lik eşiğinin altındaysa görüntü "desteklenmiyor" sayılır ve temizlik önerisi verilmez (`training/dagilim_disi.py`, `model/dagilim.npz`). Test setindeki MAE bu tespitten bağımsız olarak tüm örneklerle hesaplanır.
- **Geniş çekim görüntüler için iki aşamalı analiz (deneysel):** Dağılım dışı tespit bir görüntüyü yakın çekim tek panel olarak tanımazsa (ör. havadan santral fotoğrafı), web arayüzünde ikinci bir hat çalışır: (1) panel yüzeyleri renk kuralları ve morfolojik işlemlerle ayrılır; toprak, bitki, gölge ve gökyüzü elenir, panelle çevrili kirli yamalar maskeye katılır; (2) yalnızca panel piksellerinde toz/toprak rengi ve beyaz leke oranı ölçülür (`src/panel_bolme.py`). Bu çıktı bir güç kaybı tahmini değil, doğrulanmamış bir görsel kirlilik indeksidir; bu tür görüntüler için ölçülmüş etiket bulunmadığından jüri değerlendirmesine katılmaz. Panel kenarına taşan ya da panelin tamamını kaplayan kir eksik ölçülür.
- **Hazır model kullanıldıysa:** torchvision MobileNetV2 ImageNet ağırlıkları (BSD-3-Clause) başlangıç noktası olarak kullanılmış, model bu veri setiyle yeniden eğitilmiştir.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar, kart üzerinde ölçüldükten sonra eklenecek.

| | Değer |
|---|---|
| MAE (yüzde puan) | Ölçülecek |
| FPS | Ölçülecek |
| Gecikme ortalama / p95 (ms) | Ölçülecek |

Karşılaştırmalar (eklenecek): klasik yöntem ile sinir ağı; TIDL (8 bit) ile yalnız CPU (float) çalışmanın hız ve doğruluk farkı.

## Demo videosu

Bağlantı eklenecek. Fiziksel kartımız bulunmadığından demo, T3 uzaktan erişim kartının masaüstünde çekilmiştir. Girdi olarak eğitimde kullanılmayan bir güne ait gerçek panel kamerası kareleri zaman sırasıyla gerçek zamanlı akış olarak verilmiş; tahmin edilen ve ölçülen güç kaybı aynı ekranda birlikte gösterilmiştir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): proje fikrinin değerlendirilmesi, kod iskeletinin (veri hazırlama, eğitim, TIDL derleme, değerlendirme ve demo betikleri) hazırlanması ve dokümantasyon.

## Takım ve lisans

- **Takım:** haven
- **Takım Kaptanı:** furkanmetin0
- **Üyeler:** GitHub kullanıcı adları eklenecek
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** DeepSolarEye / Solar Panel Soiling Image Dataset, Creative Commons Attribution-NonCommercial-ShareAlike 2.0 (test setindeki görüntüler bu lisansla paylaşılır). Kaynak: S. Mehta, A. P. Azad, S. A. Chemmengath, V. Raykar, S. Kalyanaraman, "DeepSolarEye: Power Loss Prediction and Weakly Supervised Soiling Localization via Fully Convolutional Networks for Solar Panels", IEEE WACV 2018. MobileNetV2 ağırlıkları: torchvision (BSD-3-Clause). PyTorch, ONNX Runtime, Pillow, NumPy, OpenCV.
