# Bluefin – Deniz Ortamında Gerçek Zamanlı Şamandıra Tespiti

YOLOv8s tabanlı bir model ile deniz görüntülerinde şamandıraları (buoy) uçta, gerçek zamanlı olarak tespit eden nesne tespiti projesi.

## Problem ve kullanım senaryosu

Projenin amacı, deniz ortamında seyir yapan insansız deniz araçlarının (İDA) kamera görüntüsünden şamandıraları gerçek zamanlı tespit edebilmesidir. Şamandıralar parkur sınırlarını ve hedefleri belirlediği için tespit gecikmesi doğrudan seyir güvenliğini etkiler. Araç denizde bulutla ya da yer istasyonuyla güvenilir bir bağlantıya sahip olmayabileceğinden, çıkarım bilgisayarda ya da bulutta değil kartın kendisinde (uçta) ve internet bağlantısı olmadan çalışmalıdır; ayrıca düşük gecikme için çıkarım NPU (TIDL hızlandırıcı) üzerinde yapılır.

## Donanım düzeneği

T3 Gemstone O1 kartına USB ile bağlanan A4Tech FHD 1080p PC kamera ile görüntü alınır. Model, PC'de CPU ile de çalışacak şekilde yazılmıştır.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır; `degerlendir.sh` ve `src/degerlendir.py` içinde internet erişimi, model indirme ya da `pip install` yoktur. Model dosyası (`model/best.onnx`, yaklaşık 44 MB) reponun içindedir.

```bash
# Kurulum (numpy ve opencv requirements.txt ile kurulur; apt.txt boştur;
# onnxruntime, TIDL destekli sürümüyle kartta hazır gelir)
pip install -r requirements.txt

# Uygulamayı çalıştırma (PC'de test için onnxruntime gerekir: pip install onnxruntime)
python3 src/degerlendir.py --model model/best.onnx --test-seti test-seti --sonuc sonuc.json

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim bluefin
```

## Model

- **Mimari:** YOLOv8s (Ultralytics), giriş boyutu 640×640, tek sınıf (`buoy`)
- **Model biçimi:** ONNX, opset=12, sabit girdi boyutu
- **Model dosyaları:** `model/best.onnx`
- **Görev türü:** nesne tespiti
- **Başarım metriği ve gerekçesi:** mAP@0.5. Şamandıra tespitinde amaç, nesnenin konumunu seyir kararına yetecek doğrulukta bulmaktır; piksel düzeyinde hassas kutu uyumu (daha yüksek IoU eşikleri) gerekli değildir. mAP@0.5 hem tespit edilen nesne sayısını hem de güven skoruna göre sıralama kalitesini tek sayıda özetler. Ek metrik olarak Precision (yanlış alarm oranı: olmayan yerde şamandıra görmek) ve Recall (kaçırılan şamandıra oranı) raporlanır; iki hata türü de seyir için farklı risk taşıdığından ayrı izlenir.
- **Eğitim verisi:** Sentetik olarak üretilmiş 3.000 görsel, tek sınıf (şamandıra), YOLO etiket biçimi (`sınıf cx cy w h`, normalize). Üretim süreci: (1) şamandıra fotoğraflarının arka planı `rembg` (u2netp) ile temizlenip kırpıldı; (2) kırpılan şamandıralar deniz görüntülerinin üzerine, yalnızca su bölgesine ve ufuk çizgisine göre perspektife uygun ölçeklenerek (ufka yakın küçük, ön planda büyük) yapıştırıldı; her görselde 1–3 şamandıra bulunur, rastgele çevirme, parlaklık/kontrast değişimi ve uzak nesnelere hafif bulanıklık uygulandı; (3) etiketler yapıştırma konumundan otomatik üretildi. Veri %85 eğitim, %15 doğrulama olarak ayrıldı. Veri seti paylaşılmamıştır; üretim betikleri `training/` altındadır.
- **Test verisi:** `test-seti/` altında, aynı sentetik veri setinin doğrulama (val) bölümünden rastgele seçilmiş 100 görsel ve YOLO biçiminde etiketi (`images/` ve `labels/`) vardır; eğitimde kullanılan görseller (train) test setine konmamıştır.
- **Eğitim süreci:** Google Colab (GPU), Ultralytics ile COCO ön eğitimli YOLOv8s ağırlıklarından ince ayar; 640×640 girdi. Betikler `training/` altındadır.
- **Hızlandırıcıya derleme:** Çıkarım oturumu önce `TIDLExecutionProvider` ile açılır (`tidl_tools_path` ve `artifacts_folder` ayarlanır); sağlayıcı yoksa `CPUExecutionProvider` ile devam edilir. Model, TIDL uyumluluğu için opset 12 ve sabit girdi boyutuyla dışa aktarılmıştır.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Model katmanlarından TIDL tarafından desteklenenler NPU'da çalışır, desteklenmeyen katmanlar ONNX Runtime tarafından CPU'ya bırakılır. Ön işleme (letterbox, normalizasyon) ve son işleme (güven eşiği, NMS, mAP hesabı) CPU'da yapılır. Katman ayrımının ayrıntısı kart üzerinde ölçüm yapıldıktan sonra eklenecektir.
- **Hazır model kullanıldı mı:** Ultralytics YOLOv8s COCO ön eğitimli ağırlıkları başlangıç noktası olarak kullanılmış, kendi verimizle ince ayar yapılmıştır (Ultralytics, AGPL-3.0).

## Sonuçlar

Aşağıdaki değerler PC üzerinde, yalnızca CPU ile (`CPUExecutionProvider`) `src/degerlendir.py` çalıştırılarak `test-seti/` (100 görsel) üzerinde ölçülmüştür. Precision ve Recall, en yüksek F1 skorunu veren güven eşiğindeki değerlerdir. Kart (NPU/TIDL) üzerinde `olcum/calistir.py` ile alınacak sonuçlar ayrıca eklenecektir; hız değerleri karttaki sonuçlardan farklı olacaktır.

| | Değer (PC, CPU) |
|---|---|
| mAP@0.5 | 0.4161 |
| Precision | 0.3370 |
| Recall | 0.5874 |
| FPS | 1.86 |
| Gecikme ortalama / p95 (ms) | 537.79 / 629.56 |

Kart üzerindeki NPU ve yalnızca CPU ölçümleri: Ölçüm bekleniyor.
## Demo videosu

Demo videosu çekildiğinde YouTube bağlantısı buraya eklenecektir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

- **Antigravity (Google):** repo yapısının denetlenmesi, değerlendirme betiğinin ve belgelerin hazırlanması.
- **Gemini (Google):** sentetik veri üretimi, eğitim hattı ve değerlendirme betiği tasarımı.

## Takım ve lisans

- **Takım:** Bluefin
- **Takım Kaptanı:** huseyincls
- **Üyeler:** huseyincls
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Ultralytics YOLOv8 (model ve eğitim/dışa aktarım kütüphanesi): AGPL-3.0, https://github.com/ultralytics/ultralytics
  - OpenCV (`opencv-python-headless`): Apache-2.0
  - ONNX Runtime: MIT
  - NumPy: BSD-3-Clause
  - rembg (u2netp, yalnızca veri hazırlama): MIT (u2net modeli: Apache-2.0)
  - Pillow (yalnızca veri hazırlama): HPND
