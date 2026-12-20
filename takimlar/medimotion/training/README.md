# training/

Bu klasör modelin eğitim, veri hazırlama ve AM67A derleme betiklerini içerir. Ham eğitim görüntüleri repoya eklenmez; kaynaklar ana README'de belirtilir.

## Gerçek YOLOX kasis iyileştirmesi

`yolox_kasis_exp.py`, TI YOLOX Nano Lite için üç sınıflı ince ayar deneyidir.
`egit.py` ve `sentetik.py` eski sentetik sınıflandırıcıya aittir; YOLOX eğitimini çalıştırmaz.

- TI eğitim kodu: `TexasInstruments/edgeai-yolox`, commit `cbdd9d85def4e55e3fbbf38c155e183e90ed5cc6`.
- Python 3.10, PyTorch 2.6.0/cu126, torchvision 0.21.0, NumPy 1.26.4.
- Sınıflar: 0 `cukur`, 1 `kasis`, 2 `arac`; BGR, ham 0–255 float32 giriş, 416×416.
- Başlangıç: önceki `best_ckpt.pth`; yeni eğitimde `--resume` kullanılmaz. Yalnız kesilen yeni eğitime devam ederken `--resume` kullanılır.
- Batch 64, 12 epoch, FP16, toplam başlangıç öğrenme oranı 0,00025; seed 42.
- Eğitim kaynakları RDD2022 D40, COCO val2017 araçları ve Roboflow Speed Bump v3 (CC BY 4.0).
- Orijinal notebook bölümleri yeniden oluşturulur. Test kaynakları önce ayrılır; bunlarla aynı dosya içeriği veya aynı Roboflow kaynak adına sahip varyantlar eğitimden çıkarılır. Dosya adları çakışabileceğinden bu gruplama muhafazakârdır.
- Geniş görünüm artırması yalnız eğitim kasis görüntülerine uygulanır; kutular aynı yatay ölçekle dönüştürülür. Yeni eğitim 4.991, geliştirme 884 görüntüdür; iç testteki 666 görüntü korunur (663 benzersiz dosya içeriği).
- Mevcut checkpoint önceki eğitimin bilgisini taşır. Bu eğitim oturumundaki epoch/ağırlık seçimi geliştirme COCO AP'siyle yapıldı. Daha sonraki ana/yeni teslim sürümü kararı ise 493/666 iç sonuçlarını kullandı; bu veriler seçim sonrası bağımsız nihai kanıt değildir. Pilot da daha önce incelendiği için yeni kör test sayılmaz.

İlgili oturum betikleri `iyilestirme/` altında saklanır. Bunlar kullanılan yerel WSL dizinlerini içerir: `/tmp/medimotion-work`, `/tmp/medimotion-data`, `/tmp/medimotion-edgeai-yolox` ve `/tmp/medimotion-training-output`. Başka bir makinede çalıştırmadan önce bu yolları uyarlayın. Ham görüntüler ve veri arşivleri repoya eklenmez.

ONNX dışa aktarımındaki güven/NMS eşikleri TIDL prototxt ile 0,01/0,65 olarak eşleştirilir. Derleme ayrı Python 3.10 ortamında, TI `edgeai-tidl-tools` 11_00_06_00, AM67A, 8 bit ve yalnız eğitimden seçilen 40 kalibrasyon görüntüsü ile yapılır. ONNX veya ağırlık değiştiğinde eski TIDL artifacts kullanılamaz.

Tam kare çıkarımı `src/tam_kare.py` içinden paylaşılır. Geniş karelerde letterbox ve kareye ölçeklenmiş iki görünüm, özgün koordinatlara dönüştürülüp sınıf bazında NMS ile birleştirilir. Kare görüntülerde aynı çıkarım tekrar edilmez. Bu yaklaşım FPS maliyeti taşır; bildirilen FPS bütün görünümleri ve son işlemeyi kapsar.

Kod kontrolleri:

```bash
python -m unittest discover -s takimlar/medimotion/training -p 'test_*.py'
```

Jüri değerlendirmesinde görüntü/etiket dosyaları, IoU=0,50, sınıf ortalaması ve 0,05 sonuç filtresi korunur. Model ve çıkarım yöntemi değişebilir; bu değişiklikler sonuçla birlikte kaydedilmelidir.

## Teslim karşılaştırması

`teslim_karsilastirma.py`, mevcut kart paketleriyle çalışan karşılaştırma betiğidir; kurulum yapmaz. `iyilestirme/` betikleri önceki yerel eğitim/derleme oturumunu kaydeder ve /tmp dizinleri gibi yerel yollar içerir; jüri çıkarımı bunları çalıştırmaz. Başka ortamda yeniden eğitim için yollar ve veri erişimi uyarlanmalıdır. İlk checkpointten aktarılan öğrenme nedeniyle 666 iç test bağımsızlığı iddia edilmez.
