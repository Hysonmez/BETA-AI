# AssemblyVision • YOLO104

Bu dizin AssemblyVision-104.zip paketindeki second modelini içerir. YOLO79 v2 üzerinden 10 tur ek eğitim yapıldı. Yerel dosya yolları model üst verilerinden kaldırıldı. PT ağırlıkları ve ONNX hesaplama grafiği korundu.

## Ölçüm

104 dosyadan 10 birebir kopya çıkarıldı. Kalan 94 karenin 69'u önceki veri setinde de vardı. 71 kare eğitim, 15 kare doğrulama ve 8 yeni E03 karesi son ölçüm için ayrıldı. Kutular yaklaşık olarak elle işaretlendi. Güven eşiği 0,25 ve IoU eşiği 0,50 ile sınıf bazında bire bir eşleştirme yapıldı.

| Grup | Doğru | Yanlış alarm | Kaçan | Mikro F1 |
| --- | --- | --- | --- | --- |
| Doğrulama | 42 | 8 | 6 | %85,7 |
| E03 tekrar ölçümü | 34 | 5 | 6 | %86,1 |

İlk ölçümdeki hatalar ikinci eğitimde örnek seçimini yönlendirdi. Sekiz kare eğitime girmedi ancak tekrar ölçümü bağımsız bir test sayılmaz. Mil sınıfının F1 değeri %50 kaldı. Parça tespiti puanı montaj sırası veya yarışma karar noktası başarısını göstermez. Kart ve TIDL üzerinde denenmedi.

## Kullanım

Girdi 416 × 416 RGB, sınıf sırası mil, rulman, pul, segman, kapak. Python 3.13 ortamında bu dizinden çalıştırın.

```sh
python -m pip install -r requirements.txt
python predict.py fotograf.jpg
```

Ölçüm için yerel paketin data/images ve data/labels klasörleri çalışma dizininde bulunmalıdır. Ham görüntüler depoya eklenmedi.

```sh
python evaluate.py val 0.25 best.pt best.onnx
python evaluate.py test 0.25 best.pt best.onnx
```

metrics.json sınıf sonuçlarını, results.csv eğitim turlarını içerir.
