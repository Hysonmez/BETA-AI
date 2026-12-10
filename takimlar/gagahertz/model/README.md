# model/

Karta giden öğrenci modeli burada olacak:

- `ogrenci.onnx`: küçük CNN, log-mel giriş, sabit giriş şekli (CPU yedeği için de kullanılır).
- `ogrenci-tidl.tar`: x86'da `edgeai-tidl-tools` 11_00 ile derlenmiş TIDL artifact klasörü;
  `kurulum.sh` bunu `model/ogrenci-tidl/` altına açar.

Henüz eğitilmiş öğrenci modeli yok (geçiş aşaması). Öğretmen model Perch v2 karta gitmez;
kodu ve lisansı `training/ogretmen/` altındadır.
