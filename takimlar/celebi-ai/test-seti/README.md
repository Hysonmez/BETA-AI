# test-seti/

Jüri Heyeti'nin modeli test etmesi için QR tespit test seti, [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)
sayfasındaki nesne tespiti biçiminde:

```
test-seti/
  siniflar.txt          tek sınıf: qr (sınıf numarası 0)
  goruntuler/qr_NNN.jpg 174 görüntü
  etiketler/qr_NNN.txt  her görüntü için YOLO etiketi: "0 x_merkez y_merkez genişlik yükseklik" (0–1 arası)
```

- **Kaynak:** Roboflow projesi [`bs-workspace-6msz0/qr-code-ee1km-74faj`](https://universe.roboflow.com/bs-workspace-6msz0/qr-code-ee1km-74faj),
  sürüm 2 (15 Aralık 2026 dışa aktarımı, 1547 görüntü), herkese açık, lisansı **CC BY 4.0**. Yalnızca bu sürümün
  doğrulama (valid) bölmesi alındı; dışa aktarımdan sonra 1 görüntü elle çıkarıldı ve kalan 200 görüntü başlangıç
  noktası oldu. Bu klasördeki 174 görüntü, aşağıdaki değişikliklerden sonra kalanlardır. Eğitimde bu projenin
  hiçbir bölmesi kullanılmadı (eğitim verisi ayrı bir Roboflow projesidir, ana README). Görüntüler günlük
  ortamlardan: afiş, tabela, ambalaj, kartvizit, ekran, kumaş, sanatsal QR'lar; farklı çözünürlüklerde
  (640×480 – 4032×3024). Eğitim setimizden (İHA görüş açısına benzer basılı QR'lar) farklı ve daha zor bir dağılımdır.
- **174 görüntü, 250 QR kutusu**; her görüntüde en az bir QR var. Görüntüler artırma (augmentation) ya da
  yeniden boyutlandırma uygulanmadan YOLO biçiminde dışa aktarıldı; görüntü dosyalarının içeriği değiştirilmedi
  (SHA256 ile denetlendi), yalnızca `qr_001`…`qr_174` olarak yeniden adlandırıldı.
- **Eğitim verisinden ayrı:** dosya özetleri (SHA256) ve kaynak dosya adları eğitim/doğrulama setiyle karşılaştırıldı,
  çakışma yok.
- **Kişisel veri (şartname md. 8):** dışa aktarılan 200 görüntüden insan yüzü ya da kişiyi tanımlayabilecek biçimde
  insan görünen 26 görüntü, etiketleriyle birlikte çıkarıldı (OpenCV yüz algılayıcısı ile aday bulma ve tek tek
  gözle kontrol). Görüntülerde EXIF bilgisi yoktur.
- **Etiket düzeltmesi:** 9 görüntüde kutular görüntüyle uyuşmuyordu: etiketler görüntünün döndürülmüş haline göre
  kalmıştı (Roboflow'da yön bilgisiyle döndürülen telefon fotoğrafları). Kutular aynı dönüşümle geri hesaplandı:
  8 görüntüde 90° ((x, y) → (y, 1−x), genişlik ↔ yükseklik), 1 görüntüde 180° ((x, y) → (1−x, 1−y)). Dönüşüm,
  modelimizden bağımsız olarak OpenCV'nin QR konum bulucusunun kutularıyla doğrulandı (7 görüntüde örtüşme
  0,04–0,41'den 0,65–0,89'a çıktı); kalan 2 görüntü gözle kontrol edildi. Diğer etiketlere dokunulmadı.
- `degerlendir.sh` bu klasörü okur: mAP@0.5 (ana metrik), mAP@0.5:0.95, precision/recall, FPS ve gecikme.
