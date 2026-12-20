# Proje mimarisi

Bu belge V1.3 hattının mevcut sınırıdır. Kart, kamera ve model başarısı yazılmaz.

## Amaç

Tek enerjisiz redüktör alt montajı, tek sabit kamerayla izlenir. Sistem dört hatayı ayırır: eksik pul veya segman (E01), kısmi oturmuş rulman (E02), sıra ihlali (E03) ve doğrulanmadan kapatma (E04). Operatör hata kodunu, gerekçeyi ve en az işlemli düzeltme adımını görür. Sistem emniyet kontrolünün yerine geçmez.

Puan, karar noktasındaki hata kodu kümesinin Micro F1 değeridir. MCRA başarısı ve Verify bu sayıya eklenmez.

## Özgün katkı

- Montaj durumu bir YOLO sınıfı değildir. Beş sınıf parçayı adlandırır. Durum, görünürlük kuralı ve reçete ile karar katmanında kurulur.
- E02 bir geometri ölçüsüdür. Kalibrasyon doğrulanmadan `gap_mm` null kalır. Milimetre limiti reçetededir ve ölçülmeden yazılmaz.
- Düzeltme, eşit maliyetli BFS ile aranır. Her izinli işlem bir maliyet taşır.
- Dört çalışma mesajı dondurulmuş şemalardadır. `expected.json` bu mesajlara ve çıkarım yoluna girmez.

## Teknolojiler

| Katman | Seçim | Bu depodaki durum |
| --- | --- | --- |
| Dil | Python 3.10 | Geliştirme komutları `py -3` ile çalışır |
| Eğitim | PyTorch, Ultralytics, YOLO. Kişisel bilgisayar CPU ve bir GPU koşusu kayıtlı. Colab defterleri var | Eğitim kayıtları `docs/EGITIM_VE_KART.md` içindedir. Fiziksel montaj verisi yok |
| Görüntü | OpenCV, NumPy | Uyarlama kodu var. Jüri `requirements.txt` sabit sürüm kurar |
| Kart | ONNX, ONNX Runtime, TIDL, AM67A O1 | Jüri kutu değerlendirmesi O1 ARM CPU üzerinde çalıştı. TIDL derlemesi yok |
| Ekran | Statik HTML, CSS ve JavaScript | `127.0.0.1` üzerinden kayıt okur |
| Sözleşme denetimi | jsonschema | Karar ve doğrulama şeması. `requirements.txt` içinde |

TensorFlow, Keras, TFLite, MobileNet, Next.js, FastAPI ve SQLite bu sürümde yoktur. Arama Dijkstra veya A* değildir.

## Sistem

```text
kare
  -> görüntü uyarlaması (Observation)
  -> karar motoru (Decision)
  -> MCRA ve Recover (Recovery)
  -> Verify (Verification)
  -> operatör kaydı
```

`src/app.py` bu dört mesajı taşır. Algoritma yazmaz. `representative` modu örnek reçete ve örnek mesaj kullanır. `production` modu model, kamera, görüntü modülü, karar motoru veya doğrulanmış üretim reçetesi eksikse durur ve mesaj üretmez.

Görüntü bağlantısı `GorselBaglanti.gozlem` içindedir. Modül yokken `gorsel_modul_yok` üretir. Modül verilirse pilot satırları `src/vision/adapter.py` ile Observation 1.3.0 kaydına çevrilir. Karar bağlantısı `KararBaglanti.karar` içindedir ve `karar_motoru_yok` üretir.

O1 kaydı `src/edge/healthcheck.py` içindedir. `cikarim_yapildi` false ve `metrik` null kalır. `edge/o1_probe.py` dosya izi arar. `tidl_dogrulandi` false kalır.

Değerlendirme `src/evaluation/` altındadır. A, B, C ve D aynı karar noktalarında puanlanır. Hazır `sonuc.json` gövdesi D deneyinin Micro F1 değeridir. Jüri hâlâ `degerlendir.sh` çağırır. Hazırlık betiği `degerlendir_v13.sh` dosyasıdır.

## Ölçüm sınıfları

Üç kayıt birbirinin yerine yazılmaz.

| Sınıf | Ne sayılır | Bu depodaki durum |
| --- | --- | --- |
| Fiziksel | Kameradan alınan montaj ve doğrulanmış reçete | Kamera bağlı değil. Üretim reçetesi `UNVERIFIED`. `gercek_basari` yazılmaz |
| Sentetik | Blender veya temsilî oturum | V20 CPU pul demonstrasyonu bu sınıftadır. Resmî skor değildir |
| O1 | Kartta, internetsiz, jüri veya kart kaydı | 20 Aralık jüri koşusu: V19 kutu F1, ARM CPU, `docs/O1_CPU_KAYITLARI.md`. Yerel FPS, P95 ve RAM bu sınıfa girmez |

## Model ayrımı

Jüri betiği `model/v19_best.onnx` kullanır. Pul demonstrasyonu `gelistirme/v20/v20_cpu/v20_best.onnx` dosyasına sabitlenir. `configs/gelistirme_model.json` içindeki `aktif: v21` seçimi bu demonstrasyonu değiştirmez. V21 aday paketi ayrıdır ve demo videosuna girmez.

## Tamamlanan modüller

- Dört mesaj şeması, sınıf eşlemesi ve sözleşme testleri
- Karar paketi `src/decision` altındadır. Pul demonstrasyonu onu temsilî reçeteyle kullanır. Üretim kapısı doğrulanmamış reçeteyle açılmaz. Çekirdek kapı model veya reçete yokken durur
- Montaj reçetesi. Üretim kapısı doğrulanmamış reçeteyle açılmaz
- Durum grafiği, MCRA, Recover ve Verify
- V19 ONNX ve `degerlendir.sh` kutu değerlendirmesi
- V20 CPU ve sabit ROI pul demonstrasyonu. Sentetiktir
- Oturum veri denetimi, O1 ve kenar kapıları
- A–D metrikleri ve değerlendirme çalıştırıcısı
- Merkezi uygulama ve canlı operatör ekranı

## Bekleyen modüller

- Fiziksel kamera oturumu ve doğrulanmış piksel–milimetre ölçeği
- Bağımsız sıralı test oturumu ve `expected.json`
- TIDL derlemesi ve O1 kart oturumu
- Karar noktası Micro F1 ölçümü
- Kartta üretilmiş `sonuc.json`
