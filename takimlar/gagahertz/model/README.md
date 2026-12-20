# model/

Karta giden öğrenci modeli (`training/ogrenci/disa_aktar.py` ve `training/tidl/derle.py` üretir):

- `ogrenci.onnx`: küçük CNN, girdi `logmel` [1, 1, 64, 250] float32 (src/onisleme.girdi), çıktı `logit` [1, 51].
  CPU yedeği için de kullanılır.
- `ogrenci-tidl.tar`: edgeai-tidl-tools 11_00_06_00 (AM67A) ile derlenmiş 8-bit TIDL artifact'ları;
  `kurulum.sh` bunu `model/ogrenci-tidl/` altına açar. Son katmanın çıkışı
  16-bit'tir ([neden](../README.md#tidl-bulgusu)).
- `siniflar.txt`: çıktı sırası (50 tür + `kus_yok`).

Kaynak checkpoint: 96-192-384-768 kanallı, alfa 0,5, tohum 2 (37. dönem, doğrulama makro AUC 0,987). Öğretmen Perch v2 karta
gitmez; kodu ve lisansı `training/ogretmen/` altındadır.
