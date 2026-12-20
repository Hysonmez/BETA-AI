# Haberleşme: hangi veri, hangi paketle gidiyor

Devregoz'da veri dört sınırdan geçer: kameradan karta, işlemciden hızlandırıcıya, iş parçacıkları arasında ve karttan tarayıcıya. Ayrı bir mesaj kuyruğu, veri tabanı ya da bulut servisi yoktur.

```mermaid
flowchart LR
  K["Kamera"] -- "USB 2.0, UVC<br/>MJPEG kare" --> A["A53<br/>Python, OpenCV"]
  A -- "Paylaşılan DDR<br/>float32 tensör" --> C["C7x/MMA<br/>TIDL"]
  C -- "kutular ve sınıflar" --> A
  A -- "Bellek içi tek yuva<br/>en yeni kare ve durum" --> H["HTTP sunucusu<br/>127.0.0.1:8080"]
  H -- "SSH tüneli üzerinden<br/>MJPEG ve JSON" --> B["Tarayıcı"]
```

## 1. Kamera → O1

| Katman | Ayrıntı |
|---|---|
| Fiziksel hat | USB 2.0 High Speed, 480 Mbit/s |
| Aktarım türü | İzokron: her karenin zamanında gelmesi önceliklidir, kaybolan paket yeniden istenmez |
| Aygıt sınıfı | UVC; Linux'ta `uvcvideo` sürücüsü, `/dev/video0` (V4L2) |
| İçerik | MJPEG, 1280×720, 30 kare/sn; her kare bağımsız bir JPEG'dir |
| Uygulamaya giriş | GStreamer: `v4l2src → jpegdec → queue → videoconvert → appsink` |
| Uygulamanın aldığı | `uint8` BGR dizi, 720×1280×3, sıra numarası, alınma zamanı (ns) |

`appsink` yalnız en yeni kareyi tutar. Tespit yavaşladığında eski kareler birikmez, atlanır ve `atlanan_kare` sayacına yazılır. Kamera görüntüsünde gecikme bu yüzden büyümez.

## 2. A53 ↔ C7x/MMA

| Yön | Veri | Tür ve biçim | Boyut |
|---|---|---|---|
| Giriş | `input` | `float32`, 1×3×640×640, BGR, 0-255 | 4.915.200 bayt |
| Çıkış | `dets` | `float32`, N×5: `x1, y1, x2, y2, skor` (640 piksellik giriş koordinatı) | N × 20 bayt |
| Çıkış | `labels` | N sınıf numarası, 0-13 | - |

İletişimi ONNX Runtime'ın TIDL sağlayıcısı yürütür; iki taraf aynı DDR belleği paylaşır. N en çok 200'dür. Uygulama çıkışı kullanmadan önce biçimi, sonlu olmayan değerleri ve sınıf aralığını denetler.

## 3. Uygulama içi

| Üreten | Tüketen | Veri | Kural |
|---|---|---|---|
| Kamera iş parçacığı | Tespit döngüsü, iki çizim iş parçacığı | son kare | tek yuva, yenisi eskinin yerine geçer |
| Tespit döngüsü | Çizim | `(kutular, durum)` | tek nesne olarak değişir; kutu ile durum birbirinden ayrılamaz |
| Çizim | HTTP sunucusu | JPEG ve durum | tek yuva ve sıra numarası |

Yavaş ya da kapanmış bir tarayıcı tespiti durduramaz, çünkü yayıncı tarafta beklenen bir kuyruk yoktur.

## 4. O1 → tarayıcı

Sunucu yalnız `127.0.0.1` adresini dinler. Bilgisayardan erişim SSH tüneliyledir, yani ağdan geçen her şey şifrelidir. Ağ katmanları: Ethernet (MTU 1500) → IP → TCP → SSH → HTTP.

| İstek | Yanıt | Sıklık |
|---|---|---|
| `GET /` | sayfa (HTML, CSS ve betik tek dosyada) | açılışta |
| `GET /siniflar` | sınıf adı, Türkçe etiket, renk | açılışta |
| `GET /stream` | `multipart/x-mixed-replace; boundary=kare` | her yeni kare bir kez |
| `GET /durum` | JSON | yanıttan 300 ms sonra yeniden |
| `POST /goruntu` | yüklenen görüntünün boyutu | yalnız görüntü modunda; yüklenen görüntü klasörün yerine geçer |

### Görüntü paketi

```text
--kare
Content-Type: image/jpeg
Content-Length: 63170

<63.170 bayt JPEG, 720×720>
```

63.170 baytlık bir kare, 1.460 baytlık TCP yüküyle yaklaşık 44 paket eder (hesap, SSH yükü hariç).

### Durum paketi

Kartta kaydedilmiş gerçek bir örnek; `sayim` listesi 14 sınıfın hepsini içerir, burada kısaltıldı:

```json
{
  "kaynak": "kamera",
  "kamera": "streaming",
  "seq": 18546,
  "t_capture_ns": 14468691855461,
  "t_publish_ns": 14468769927958,
  "islenen_kare": 8764,
  "kutulu_kare": 8485,
  "atlanan_kare": 9782,
  "saglayici": "TIDL",
  "fps": 15.45,
  "gecikme_ms": {"pre": 27.83, "infer": 27.74, "post": 3.03, "total": 58.6, "draw": 39.49},
  "kart": {"ad": "o1", "etiket": "T3 Gemstone O1", "eslesme": 1.0},
  "kullanim": {"bellek_mb": 295.5, "islemci_yuzde": 74.3, "sicaklik_c": 71.7},
  "sayim": [{"sinif": "entegre", "bulunan": 9, "beklenen": 9, "durum": "ok"}],
  "jpeg_bytes": 63170,
  "goruntu_fps": 30.1,
  "tespit_yasi_ms": 129
}
```

| Alan | Anlamı |
|---|---|
| `kamera` | `streaming`, `lost`, `reopening` gibi kamera durumu |
| `seq`, `atlanan_kare` | karenin sıra numarası; tespite girmeden geçilen kareler |
| `saglayici` | modeli çalıştıran birim: `TIDL` ya da `CPU` |
| `fps`, `goruntu_fps` | saniyedeki tespit; saniyede çizilen görüntü |
| `gecikme_ms` | hazırlama, model, kutu çözme, toplam ve çizim süreleri |
| `kart` | tanınan kart ve eşleşme (0-1); tanınmadıysa `null` |
| `sayim[].durum` | `ok`, `eksik`, `fazla` ya da kart tanınmadıysa `sayim` |
| `tespit_yasi_ms` | ekrandaki kutuların yaşı |

### Hata yanıtları

| Kod | Durum |
|---|---|
| 400 | Gövde boş ya da dosya çözülebilir bir görüntü değil |
| 404 | Adres yok ya da uygulama kamera modunda olduğu için yükleme kapalı |
| 413 | Dosya 20 MiB'den büyük |

## Bağlantı koptuğunda

| Olay | Davranış |
|---|---|
| Kamera çıkarılırsa | Sayfa "kamera yok" gösterir, eski kutular silinir, uygulama 0,5 / 1 / 2 sn aralıkla yeniden dener |
| Ağ kablosu çıkarsa | Kartta tespit sürer; sayfa uyarı verir ve bağlantı gelince kendiliğinden devam eder |
| Uygulama durursa | Sayfa yayın beklediğini yazar; ekranda kalan son bilgiler bağlantı gelince yenilenir |

## Çıkış kodları

| Kod | Anlamı |
|---|---|
| 0 | Başarılı |
| 2 | Yanlış kullanım ya da bozuk yapılandırma |
| 3 | Model ya da hızlandırıcı açılamadı |
| 4 | Test seti ya da girdi görüntüsü geçersiz |
| 5 | Sonuç dosyası yazılamadı |
| 6 | Kameradan ilk kare gelmedi |
