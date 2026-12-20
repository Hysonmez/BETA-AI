# AssemblyVision • YOLO79 v2

Bu klasör 416 × 416 girişli iki deneysel parça dedektörü içerir. Mevcut 320 × 320 O1 yapılandırması ve v19 ağırlıkları korunmuştur. O1 ve TIDL üzerinde denenmedi.

| Model | Güven eşiği | Doğru | Yanlış alarm | Kaçan | Mikro F1 |
|---|---:|---:|---:|---:|---:|
| Önceki yerel YOLO79 | 0,25 | 25 | 15 | 7 | %69,4 |
| Ana model, 18. tur | 0,25 | 28 | 4 | 4 | %87,5 |
| Alternatif, 8. tur | 0,60 | 28 | 3 | 4 | %88,9 |

79 dosyadan 10 birebir kopya ayrıldı. Yaklaşık kutularla etiketlenen 57 kare eğitimde, 12 kare doğrulamada kullanıldı. Eğitim sırasında masadaki pul ve segman örnekleri daha sık gösterildi. Doğrulama kareleri hem ağırlık hem eşik seçiminde kullanıldı. Alternatif modelin 0,25 eşiğindeki sonucu %81,2 oldu. Benzer kadrajlar ve etiket belirsizliği nedeniyle bağımsız oturumlarda sonuç değişebilir. 028 ve 029 numaralı karelerdeki kapak etiketleri ayrıca incelenmelidir.

Sınıflar sırayla mil, rulman, pul, segman ve kapaktır. Sınıf eşleşmesi ve en az 0,50 IoU ile bire bir kutu eşleştirmesi uygulanır. Masadaki parçalar da sayılır. Bu ölçüm montaj doğruluğunu veya yarışmadaki karar noktası F1 puanını göstermez.

## Yerel deneme

Python 3.13 ortamında bu klasörden çalıştırın.

```sh
python -m pip install -r requirements.txt
python predict.py fotograf.jpg
python alternatif/predict.py fotograf.jpg
```

Her iki klasörde de PT ve ONNX ağırlıkları ile sınıf bazlı metrics.json bulunur. Ham kamera kareleri bu depoya eklenmedi. Yerel YOLO79 v2 paketinin data/images/val ve data/labels/val klasörleri çalışma dizinindeyse aşağıdaki komutları sırayla çalıştırabilirsiniz.

```sh
python evaluate.py best.pt best.onnx
python alternatif/evaluate.py alternatif/best.pt alternatif/best.onnx
```
