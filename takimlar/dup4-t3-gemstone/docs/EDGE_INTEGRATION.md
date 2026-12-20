# Kenar entegrasyonu

Yazılım kapıları `src/edge/` altındadır. Ortam izi `edge/o1_probe.py` içindedir ve yeniden yazılmaz. `src/edge/init.py` bu denetimi yükler.

| Bileşen | Dosya | Bu makinedeki sonuç |
| --- | --- | --- |
| O1 dosya izi | `edge/o1_probe.py` | kart değil |
| ONNX Runtime | `src/edge/environment.py` | paket varsa ad listelenir; hızlandırma `NOT_TESTED` |
| TIDL sağlayıcı adı | `src/edge/environment.py` | ad görülse de hızlandırma `NOT_TESTED` |
| GStreamer kamera | `src/edge/camera.py` | akış açılmaz, `NOT_TESTED` |
| 320×320 beyan | `configs/edge_config.json` | beyan 320×320; ölçülmüş girdi yok |
| Model girdi ve çıktı | `src/edge/inference.py` | dosya yoksa `MODEL_YOK` |
| Çevrimdışı çıkarım | `src/edge/inference.py` | oturum çalıştırılmaz |
| Kalibrasyon | `src/edge/calibration.py` | `NOT_TESTED`, sayı taşınmaz |
| Birleşik kayıt | `src/edge/healthcheck.py` | `cikarim_yapildi` false, `metrik` null |

`NOT_TESTED`, kart, kamera veya model oturumu gerektiren işin burada yapılmadığı anlamına gelir. Geliştirme makinesindeki paket içe aktarımı kart doğrulaması değildir.

YOLO sınıfları ve Observation mesajı bu katmanda üretilmez. Geometri ve karar döngüsü ayrı kalır.

Takım klasöründen:

```bash
py -3 tests/test_o1_probe.py
py -3 tests/test_edge.py
```
