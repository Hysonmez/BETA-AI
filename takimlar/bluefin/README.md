# Bluefin – Deniz Ortamında Gerçek Zamanlı Şamandıra Tespiti

Sinop Üniversitesi İnsansız Deniz Aracı / Otonom Sistemler takımı Bluefin'in, T3 Gemstone O1 kartında (TIDL NPU) deniz şamandıralarını (buoy) gerçek zamanlı tespit eden YOLOv8 tabanlı nesne tespiti projesi.

## Problem ve kullanım senaryosu

Otonom insansız deniz araçları (İDA), parkur sınırlarını ve hedefleri şamandıralara bakarak belirler. Şamandırayı geç ya da hiç görmek doğrudan seyir güvenliğini etkiler. Bu projenin amacı, deniz ortamında kamera görüntüsünden şamandıraları T3 Gemstone O1 kartı üzerinde, TIDL NPU hızlandırıcısı ile gerçek zamanlı tespit etmektir.

Çıkarımın bulutta ya da bilgisayarda değil kartın kendisinde (uçta) yapılması gerekir: araç denizde güvenilir bir ağ bağlantısına sahip olmayabilir, uzak bir sunucuya gidip gelen görüntü gecikme ekler ve karar döngüsü araç üzerinde kapalı çalışmalıdır. Bu nedenle uygulama kurulumdan sonra internet bağlantısı olmadan çalışır.

## Donanım düzeneği

T3 Gemstone O1 kartına USB ile bağlanan A4Tech FHD 1080p PC kamera ile görüntü alınır. Değerlendirme kodu PC'de CPU ile de çalışacak şekilde yazılmıştır.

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
- **Model biçimi:** ONNX, opset=12, sabit girdi boyutu; T3 Gemstone O1 üzerinde `TIDLExecutionProvider` ile uyumlu olacak şekilde dışa aktarıldı.
- **Model dosyaları:** `model/best.onnx`
- **Görev türü:** nesne tespiti
- **Başarım metriği ve gerekçesi:** mAP@0.5. Şamandıra tespitinde amaç, nesnenin konumunu seyir kararına yetecek doğrulukta bulmaktır; piksel düzeyinde hassas kutu uyumu (daha yüksek IoU eşikleri) gerekli değildir. mAP@0.5 hem tespit edilen nesne sayısını hem de güven skoruna göre sıralama kalitesini tek sayıda özetler. Ek metrik olarak Precision (yanlış alarm oranı: olmayan yerde şamandıra görmek) ve Recall (kaçırılan şamandıra oranı) raporlanır; iki hata türü de seyir için farklı risk taşıdığından ayrı izlenir.
- **Eğitim verisi:** Sentetik olarak üretilmiş 3.000 görsellik, tek sınıflı (şamandıra), YOLO etiket biçimli (`sınıf cx cy w h`, normalize) bir veri seti; %85 eğitim, %15 doğrulama. Veri setini paylaşmıyoruz; üretim betikleri `training/` altındadır. Veri üretim stratejisi ve gerekçesi aşağıda ayrıntılıdır.
  - **Neden sentetik veri?** Yarışma dönemi kış aylarına (Aralık) denk geldiği ve hava ile deniz koşulları elverişsiz olduğu için denize çıkıp gerçek saha ortamında şamandıra görüntüsü toplamak mümkün olmadı. Bu nedenle eldeki gerçek görsellerden sentetik bir eğitim verisi üretildi.
  - **Yöntem:** Açık kaynaklı deniz/şamandıra veri setlerine (Roboflow) ek olarak, kendi çektiğimiz fiziksel şamandıra fotoğraflarının (yaklaşık 2.966 ham fotoğraf) arka planları `rembg` (Python) ile otomatik temizlendi ve şamandıralar kırpıldı. Kırpılan şamandıralar, su seviyesi ve tekne bakış açısına uygun yaklaşık 5.000 gerçek deniz arka planı üzerine özel bir Python sentetik veri üretim hattı (`training/2_veri_uret.py`) ile yerleştirildi.
  - **Gerçekçilik ve etiketleme:** Şamandıralar yalnızca ufuk çizgisinin altındaki su yüzeyine yerleştirilir; boyut, ufka olan mesafeye göre (uzak küçük, yakın büyük) perspektife uygun ölçeklenir. Üst üste binme (overlap) kontrolü yapılır, her görselde 1–3 şamandıra bulunur; ayrıca yatay çevirme, parlaklık/kontrast değişimi ve uzak nesnelere hafif bulanıklık uygulanır. YOLO biçimindeki etiketler yerleştirme konumundan otomatik üretilir. Amaç, modelin gerçek deniz koşullarına genelleme yapabilmesidir.
- **Test verisi:** `test-seti/` altında, aynı sentetik veri setinin doğrulama (val) bölümünden rastgele seçilmiş 100 görsel ve YOLO biçimindeki etiketleri (`images/` ve `labels/`) vardır. Eğitimde kullanılan görseller (train) test setine konmamıştır. Test seti eğitim verisiyle aynı üretim hattından geldiği için gerçek saha başarımını doğrudan temsil etmez; gerçek deniz görüntüsüyle ölçüm henüz yapılmamıştır.
- **Eğitim süreci:** Google Colab (GPU) ortamında Ultralytics YOLOv8 ile COCO ön eğitimli YOLOv8s ağırlıklarından ince ayar, 640×640 girdi. Betikler `training/` altındadır.
- **Hızlandırıcıya derleme:** Çıkarım oturumu önce `TIDLExecutionProvider` ile açılır (`tidl_tools_path` ve `artifacts_folder` ayarlanır); sağlayıcı yoksa `CPUExecutionProvider` ile devam edilir. Model, TIDL uyumluluğu için opset 12 ve sabit girdi boyutuyla dışa aktarılmıştır. Değerlendirme hattı `takimlar/bluefin` altında yarışma standartlarına (`degerlendir.sh`, `sonuc.json` şeması) uygun yapılandırılmıştır.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modelin TIDL tarafından desteklenen katmanları NPU'da çalışır, desteklenmeyenler ONNX Runtime tarafından CPU'ya bırakılır. Ön işleme (letterbox, normalizasyon) ve son işleme (güven eşiği, NMS, mAP hesabı) CPU'da yapılır. Kart üzerinde ölçüm alınamadığı için katman ayrımı henüz doğrulanmamıştır (bkz. Sonuçlar).
- **Hazır model kullanıldı mı:** Ultralytics YOLOv8s COCO ön eğitimli ağırlıkları başlangıç noktası olarak kullanılmış, kendi verimizle ince ayar yapılmıştır (Ultralytics, AGPL-3.0).

## Sonuçlar

Aşağıdaki değerler PC üzerinde, yalnızca CPU ile (`CPUExecutionProvider`) `src/degerlendir.py` çalıştırılarak `test-seti/` (100 görsel) üzerinde ölçülmüştür. Precision ve Recall, en yüksek F1 skorunu veren güven eşiğindeki değerlerdir. Hız değerleri PC CPU'suna aittir; kart üzerinde farklı olacaktır.

| | Değer (PC, CPU) |
|---|---|
| mAP@0.5 | 0.4161 |
| Precision | 0.3370 |
| Recall | 0.5874 |
| FPS | 1.86 |
| Gecikme ortalama / p95 (ms) | 537.79 / 629.56 |

**Donanım erişim ve performans notu:** 20.12.2026 tarihli 23:00–00:00 uzaktan erişim randevumuzda sistem tarafından atanan `o1-15` kartı oturum boyunca "Kart hazırlanıyor..." aşamasında takılı kaldı (ekran görüntüleri destek ekibine iletilmiştir). Bu nedenle T3 Gemstone O1 üzerinde canlı TIDL NPU ölçümü alınamamış, NPU ve yalnızca CPU karşılaştırması yapılamamıştır. Model (`best.onnx`) ve betikler TIDL uyumlu olarak hazırlanmıştır. Kart erişimi sağlandığında `olcum/calistir.py` ile ölçüm alınıp bu tablo güncellenecektir.

## Demo videosu

YouTube (liste dışı): https://youtu.be/jwZOAGP5il4

Demo videosu kartta değil, PC üzerinde yerel ONNX Runtime (CPU, yaklaşık 4.0 FPS) ortamında çekilmiştir; kart (T3-GEM-01) üzerinde canlı TIDL NPU çalışması gösterilmemektedir (bkz. Sonuçlar, donanım erişim notu).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

- **Antigravity (Google):** repo yapısının denetlenmesi, değerlendirme betiğinin ve belgelerin hazırlanması.
- **Gemini (Google):** sentetik veri üretimi, eğitim hattı ve değerlendirme betiği tasarımı.

## Takım ve lisans

- **Takım:** Bluefin (Sinop Üniversitesi)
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
  - Roboflow açık kaynaklı deniz/şamandıra veri setleri (arka plan ve şamandıra görselleri): her veri setinin Roboflow Universe sayfasındaki lisans koşullarına tabidir
