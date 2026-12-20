# Engelsiz Rota test seti

Test seti, ekibimizin `otonom_014_ham.avi` kampüs kaydından seçtiği 197 görüntü ve 197 eşleşen maskeden oluşur. Bu kayıt, v04 eğitiminde kullanılan iki kampüs videosundan ayrıdır.

| Dosya | İçerik |
|---|---|
| `goruntuler/otonom_014_NNNN.jpg` | 960 × 600 piksel kamera görüntüsü |
| `maskeler/otonom_014_NNNN.png` | Aynı boyutta, tek kanallı 8 bit sınıf maskesi |
| [siniflar.txt](siniflar.txt) | Modelin 0–7 arasındaki sınıf sırası |

Dosya adındaki `NNNN`, kaynak videoda sıfırdan başlayan kare numarasıdır. [Kaynak tablosunda](../docs/test_seti_kaynaklari.csv) her karenin CVAT sırası ve maske bilgisi yer alır.

## Etiketleme ve değerlendirme

V3 sürümünde 118 maskeyi CVAT’ta düzelttik. Diğer 79 maske V2 sürümüyle aynı kaldı.

[Değerlendirme betiği](../src/degerlendir.py) `255` değerli pikselleri hesap dışında tutar. Test maskelerinde su/çamur ve çukur etiketleri bulunmadığı için mIoU diğer altı sınıf üzerinden hesaplanır.
