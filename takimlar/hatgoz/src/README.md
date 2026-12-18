# src/

Kart üzerinde çalışan kod. Üçü de TIDL'li ONNX Runtime ile C7x + MMA kullanır ve TIDL'e bağlanamazsa sessizce CPU'ya düşmek yerine durur. TIDL `/dev/mem` ve rpmsg aygıtlarını kullandığı için root ister.

| Dosya | Ne yapar | Nasıl |
|---|---|---|
| `degerlendir.py` | `test-seti/` üzerinde toplu mIoU, boru IoU, arka plan IoU, Dice, piksel doğruluğu; çıkarım ve uçtan uca süre; isteğe bağlı A53 CPU karşılaştırması. `$CIKTI_DIZINI/sonuc.json` ve `tahminler/` yazar | `degerlendir.sh` üzerinden, `sudo python3 olcum/calistir.py --takim hatgoz` |
| `canli_demo.py` | SJ4000'den (USB UVC) canlı görüntü alır, C7x'te bölütler, boruyu maviyle ve hat yönünü sarıyla çizer, `http://<kart-ip>:8080` adresinde MJPEG akışı ve canlı ölçüm paneli sunar | `sudo -E python3 src/canli_demo.py` |
| `kartta.py` | Geliştirme sırasındaki ölçüm aracı: gecikme dağılımı, IoU ve CPU hızlanması | `sudo -E python3 src/kartta.py --onnx model/model.onnx --artifacts model/artifacts --girdi test-seti/goruntuler --maskeler test-seti/maskeler --cpu-karsilastir` |

Ön işleme sözleşmesi üç dosyada ve `training/veri.py` içinde birebir aynıdır: RGB, 512×512, /255, ImageNet ortalaması `(0.485, 0.456, 0.406)` ve standart sapması `(0.229, 0.224, 0.225)`. Canlı demo küçültmede OpenCV `INTER_AREA` kullanır; eğitimdeki PIL `BILINEAR` ile ortalama 0,2 gri seviye farkla aynı girdiyi üretir.
