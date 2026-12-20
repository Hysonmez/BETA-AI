# test-seti/

Bu klasör, TAYF modelinin (`model/model_v2b.onnx`) değerlendirilmesi için ayrılmış **270** adet
etiketli RF IQ penceresini içerir.

- **Biçim:** `ornekler/ornek_001.npy` – `ornek_270.npy`, `int16` türünde `(25000, 2)` dizisi
  (`[I, Q]` kanalları, tam ölçek `±32767` → `[-1.0, +1.0]`).
- **Örnekleme ve pencere:** 50 kS/s, ±22 kHz FIR süzgeçli, 0,5 s pencere (25 000 karmaşık örnek).
- **Sınıf dengesi:** 9 sınıfın her birinden 30 pencere (`seed = 42`).
- **Bölünme ve anonimlik:** Tüm pencereler eğitim ve doğrulamada hiç kullanılmamış iki ayrı
  ölçüm konumundan (`konum_A`, `konum_B`) alınmıştır. Dosya adlarında ve `etiketler.csv`
  (`dosya,sinif,konum`) dosyasında tarih, saat, koordinat veya yer adı bulunmaz.
- **Etik:** Yalnızca sinyal türü etiketlenmiştir; demodülasyon yapılmaz, paket içeriği çözülmez.
  Ses içeren `am_ses` pencereleri 0,5 s uzunluğundadır ve kimlik bilgisi içermez.
