# src/

Kart üzerinde çalışan kod. Tamamı T3 Gemstone O1'de, internet olmadan çalışır.

| Dosya | İçerik |
|---|---|
| `qr_model.py` | Ortak model kodu: TI YOLOX ön işlemesi (416×416, en-boy korunur, sağ/alt 114 dolgu, BGR 0–255), onnxruntime + TIDLExecutionProvider oturumu, kutuların görüntü koordinatına çevrilmesi, zbar ile QR çözme |
| `qr_cam.py` | Canlı kamera uygulaması |
| `baslat.sh` | Kamera uygulamasını başlatan betik (root) |
| `kamera/` | IMX477 kamera dosyaları (`../kurulum.sh` kurar): `imx477.ko` sürücüsü (çekirdek 6.12.24-ti), camera-isp-sdk paketi (araç, sensör tanımı, ISP ayarları, overlay'ler), IMX477 sensör tanımını okuyabilen tiovxisp eklentisi (`libgsttiovx*`) |
| `tidl_deneme.py` | Tek görüntüyle deneme çıkarımı: model C7x'te yükleniyor ve yanıt veriyor mu (`../kurulum.sh` ve `../degerlendir.sh` 120 sn süre sınırıyla çağırır) |
| `degerlendir.py` | `test-seti/` üzerinde metrikleri ölçüp `sonuc.json` yazan betik (`../degerlendir.sh` çağırır) |

## Canlı uygulamanın akışı

```
IMX477 (CSI0, 1920×1080 RAW12) ─► VPAC: ISP (tiovxisp) + ölçekleme (tiovxmultiscaler) ─► 1280×720 NV12
  ─► A53: NV12→BGR, 416×416 ön işleme
  ─► C7x/MMA (TIDL): YOLOX-tiny-lite, kutu çözümü + NMS dahil
  ─► A53: kareler arası kutu eşleme; her QR bir kez, arka plan iş parçacığında zbar ile çözülür
  ─► çizim (sarı hedef vuruş alanı, kırmızı kilitlenme dörtgeni + QR metni, FPS, ms'li saat)
     QR metni Türkçe harf içerebildiği için OpenCV'nin FreeType modülüyle (DejaVu Sans) çizilir
  ─► terminal + tarayıcı (MJPEG, http://<kart-ip>:8080/)
```

Kamera hattı, IMX477 sensörü için [camera-isp-sdk](https://github.com/t3gemstone/camera-isp-sdk) aracının ürettiği
GStreamer hattıdır (`camera-isp-sdk pipeline imx477`).
