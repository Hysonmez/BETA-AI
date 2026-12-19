# Mimari

Uygulama tek bir Python programıdır ve tamamı O1'de çalışır. İşi iki birim paylaşır: Cortex-A53 çekirdekleri görüntüyü hazırlar ve sonucu yorumlar, C7x/MMA hızlandırıcısı modeli çalıştırır. Bilgisayar yalnız sayfayı açmak içindir; kapansa da kartta tespit sürer.

## Blok diyagramı

```mermaid
flowchart TB
  subgraph kamera_b["USB kamera"]
    K["Logitech Brio 100<br/>MJPEG 1280×720, 30 kare/sn"]
  end
  subgraph o1["T3 Gemstone O1 (AM67A)"]
    subgraph a53["4× Cortex-A53"]
      C["camera.py<br/>yakalama ve JPEG çözme"]
      P["preprocess.py<br/>720 kare kesme, 640 ölçekleme, tensör"]
      S["postprocess.py<br/>çıktı denetimi, piksele çevirme"]
      T["kit.py<br/>1 sn ortanca sayım, kart tanıma"]
      V["demo.py Viewer<br/>kutu çizme, JPEG"]
      H["stream.py<br/>HTTP 127.0.0.1:8080"]
    end
    subgraph c7x["C7x + MMA"]
      M["TIDL INT8<br/>YOLOX-tiny-lite"]
    end
  end
  B["Tarayıcı<br/>arayuz.html"]
  K -- "USB 2.0 UVC" --> C
  C -- "uint8 BGR 1280×720×3" --> P
  P -- "float32 1×3×640×640" --> M
  M -- "dets N×5, labels N" --> S
  S -- "float64 N×6" --> T
  C -- "son kare" --> V
  S -- "son kutular" --> V
  T -- "sayım, kart" --> H
  V -- "JPEG" --> H
  H -- "SSH tüneli: MJPEG ve JSON" --> B
```

## Bir karenin yolu

```mermaid
sequenceDiagram
  participant Kam as Kamera iş parçacığı
  participant Tes as Tespit döngüsü
  participant Gor as Görüntü iş parçacığı
  participant Tar as Tarayıcı
  Kam->>Kam: yalnız en yeni kareyi tutar
  Tes->>Kam: bir sonraki taze kare
  Tes->>Tes: hazırla, C7x'te çalıştır, kutuları çöz
  Tes->>Gor: son kutular ve durum (tek nesne olarak)
  Gor->>Kam: her taze kare
  Gor->>Tar: son kutularla çizilmiş kare
  Tar->>Gor: GET /durum (300 ms'de bir)
```

Ekrandaki görüntü tespitin bitmesini beklemez; her yeni kareye en son bulunan kutular çizilir. Bu yüzden görüntü akıcıdır, ama kart hızla hareket ettirilirse kutular biraz geriden gelir. Sayfa, kutuların kaç milisaniye önce hesaplandığını "tespitin yaşı" olarak gösterir.

## Modüller

| Modül (`src/devregoz/`) | Sorumluluk | Giriş | Çıkış |
|---|---|---|---|
| `camera.py` | Kamerayı açar, yalnız en yeni kareyi tutar, koparsa 0,5/1/2 s aralıkla yeniden bağlanır | V4L2 aygıt yolu | `(uint8 H×W×3 BGR, sıra no, yakalama zamanı ns)` |
| `camera_ctrl.py` | 50 Hz ve sabit 30 kare/sn kamera ayarını uygular, geri okuyup denetler | aygıt yolu | kilitlenen değerler |
| `preprocess.py` | Ortadaki 720×720 kareyi keser, 640×640 yapar, tensöre çevirir; kutuları geri taşır | BGR kare | `float32 1×3×640×640`, geometri |
| `runtime.py` | ONNX Runtime oturumu: TIDL ya da yalnız işlemci. İstenen sağlayıcı yoksa hata verir, sessizce işlemciye düşmez | tensör | `dets`, `labels` |
| `postprocess.py` | Çıktının biçimini denetler, sıralar, kırpar; geçersiz değerde hata verir | `dets N×5`, `labels N` | `float64 N×6` `[x1,y1,x2,y2,skor,sınıf]` |
| `detector.py` | Tek çıkarım yolu: demo, değerlendirme ve benchmark aynı kodu kullanır | BGR kare, eşik | kutular ve adım süreleri (ms) |
| `kit.py` | 1 saniyelik ortanca sayım, sayımdan kart tanıma, beklenen sayıyla karşılaştırma | sınıf sayıları | kart, eşleşme, satırlar |
| `usage.py` | Uygulama belleği, işlemci yükü, çip sıcaklığı | `/proc`, `/sys` | MB, %, °C |
| `stream.py`, `arayuz.html` | Yerel HTTP sunucusu ve sayfa; dış kaynak kullanmaz | JPEG, durum | MJPEG, JSON |
| `manifest.py`, `verify.py` | Kod ile model arasındaki tek sözleşme; SHA256 denetimi | `model/manifest.json` | doğrulanmış ayarlar |
| `dataset.py`, `metrics.py`, `evaluate.py`, `report.py` | Test setini okur, mAP@0.5 hesaplar, `sonuc.json` yazar | `test-seti/` | `sonuc.json` ve ayrıntı dosyaları |
| `annotate.py`, `bench.py`, `log.py` | Tek seferlik işaretleme, CPU/TIDL karşılaştırması, olay kaydı | görüntüler | JPEG, JSON, CSV |

`training/` veri ayrımı, eğitim, dışa aktarma ve derlemeyi; `scripts/` kart kurulumu ve kart testlerini; `tests/` donanımsız testleri içerir.

## İş parçacıkları

| İş parçacığı | Sayı | Görevi |
|---|---|---|
| Kamera | 1 | Kareyi alır, yalnız en yenisini tutar, kopmada yeniden bağlanır |
| Tespit döngüsü (ana) | 1 | Kareyi hazırlar, modeli çalıştırır, sayar, kartı tanır |
| Çizim | 2 | Her yeni kareye son kutuları çizer, JPEG'e sıkıştırır |
| HTTP | bağlantı başına 1 | Sayfayı, görüntü akışını ve durumu sunar |

Paket biçimleri, JSON alanları ve çıkış kodları: [haberlesme.md](haberlesme.md).

## Kart tanıma

Ayrı bir model yoktur. Son bir saniyenin ortanca parça sayımı, `model/beklenen.json` içindeki dört kartla karşılaştırılır:

`eşleşme = ortak parça sayısı / iki listedeki en büyük sayıların toplamı`

Kart, eşleşme en az 0,65 ve ikinci karttan en az 0,10 önde ise tanınır; tanınan kart 0,55'in altına düşene kadar korunur. Koşul sağlanmazsa sayfa "Bilinmeyen kart" yazar ve yalnız sayar. Beklenen sayımlar birbirine en çok 0,60 benzer (NUCLEO ile Uno).

## Hata ayıklama

| Belirti | Bakılacak yer |
|---|---|
| "Karta ulaşılamıyor" benzeri uyarı | Uygulama çalışıyor mu: `curl -s http://127.0.0.1:8080/durum`; SSH tüneli açık mı |
| "İşlemci (CPU)" rozeti ya da çıkış kodu 3 | `bash scripts/kart_ortam.sh model/manifest.json`; `source /opt/t3-edgeai-env` root kabuğunda yapıldı mı |
| Kamera yok (çıkış kodu 6) | `lsmod \| grep uvcvideo`, `ls /dev/v4l/by-id/` |
| Kutu yok | Parça yeşil karenin içinde mi; model yalnız o alanı görür |
| `verify` hatası | Model dosyası bozuk ya da eksik: `model/SHA256SUMS` |

Her olay `zaman DÜZEY modül olay anahtar=değer` biçiminde tek satır yazılır; `--log-seviye DEBUG` ayrıntıyı açar.
