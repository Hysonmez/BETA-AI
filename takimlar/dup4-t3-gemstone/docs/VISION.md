# Görüntü uyarlaması

Bu dosya `origin/feature/ai-vision` pilotunun V1.3 kopyasıdır. Dal merge edilmedi. `decision_demo.py` ve pilotun `tests/test_pipeline.py` dosyası alınmadı.

Kaynak fonksiyonlar `src/vision/runtime.py`, `capture.py`, `calibrate.py` ve `events.py` içindedir. `src/vision/adapter.py` bu çıktıyı dondurulmuş Observation şemasına çevirir. Şema dosyası değişmez.

## Eşleme

Beş sınıf sırası 0 mil, 1 rulman, 2 pul, 3 segman, 4 kapaktır. Model girişi 320×320 kalır. Pilot yuva adları reçetedeki tek parça kimliğine bağlanır: `S1` `shaft_1`, `B1` `bearing_1`, `W1` `washer_1`, `C1` `circlip_1`, `K1` `cover_1`. Aynı parçaya iki tespit düşerse kutu seçilmez ve görünürlük `UNKNOWN` olur. Kutusu olmayan parça eksik sayılmaz.

Pilot kutusu sol, üst, sağ, alttır. Şema sol, üst, genişlik, yükseklik ister. `frame_id` metindir. `decision_point_id` çağıran kayıtta durur. Kalibrasyon yoksa veya `validated` değilse `gap_mm` null kalır.

`GorselBaglanti()` modül yokken `gorsel_modul_yok` üretir. Modül verildiğinde `gozlem` uyarlanmış Observation döner. Karar motoru bu pakette yoktur.

## Bağımlılık ve lisans

Jüri `requirements.txt` dosyasını kurar. `apt.txt` kurulacak satır içermez. O1 üzerindeki TI ONNX Runtime yerine pip paketi kurulmaz. Geliştirme aralıkları `requirements-vision.txt` dosyasındadır.

| Paket | Lisans | Kullanım |
| --- | --- | --- |
| numpy | BSD-3-Clause | dizi |
| opencv-python | Apache-2.0 | görüntü ve NMS |
| onnxruntime | MIT | geliştirme makinesindeki ONNX oturumu |
| jsonschema | MIT | yerel şema denetimi |

Ultralytics YOLO ağırlıkları AGPL-3.0 kapsamındadır. Ürün dosyası `model/v19_best.onnx` dosyasıdır. Model dosyası yoksa oturum açılmaz. Yerel FPS, P95 ve RAM O1 ölçümü ve yarışma sonucu değildir.

`events.py` `expected.json` okumaz. Olay listesinde bu alan varsa satır reddedilir.
