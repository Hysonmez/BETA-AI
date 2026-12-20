# test-seti/

Nesne tespiti biçiminde ([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)) 63 görsel:

- `siniflar.txt`: `arama_kurtarma` (0), `insan` (1)
- `goruntuler/test_001.jpg ... test_063.jpg`
- `etiketler/test_001.txt ...`: YOLO biçimi `sınıf x_merkez y_merkez genişlik yükseklik` (0-1 arası); nesne yoksa boş dosya

Toplam 181 kutu: arama_kurtarma 143, insan 38. Proje araç sınıfını kullanmadığı için kaynaktaki yalnız araç içeren 9 görsel alınmadı. Eğitim ve doğrulama setinde olmayan görsellerdir
(Roboflow'da ayrı tutulan "SON" seti, `training/coco_to_testseti.py` ile çevrildi). Görsellerde gerçek kişi
ya da kişisel veri yoktur; tamamı maket, oyuncak ve figür görüntüleridir.
