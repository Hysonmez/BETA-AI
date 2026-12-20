# YOLO veri seti iskeleti

Fiziksel redüktör görüntüleri henüz yoktur. Bu klasör eğitim başlatmaz ve görüntü üretmez.

Sınıflar kilitlidir: 0 `shaft`, 1 `bearing`, 2 `washer`, 3 `circlip`, 4 `cover`. `FULL`, `PARTIAL`, `MISSING` ve `UNKNOWN` etiket sınıfı değildir.

Etiket satırı: `sınıf merkez_x merkez_y genişlik yükseklik`. Dört sayı 0 ile 1 arasındadır. Kutu çerçeve içinde kalmalıdır.

Ayrım oturum bazlıdır: train yüzde 70, validation yüzde 10, test yüzde 20. Aynı oturum iki gruba yazılmaz. On oturumdan az kayıt bu oranı doldurmaz; betik uyarı verir. Sıralama oturum kimliğine göredir ve tekrar çalıştırınca değişmez.

Bağımsız yarışma oturumları `test-seti/session_*/frames` ve `expected.json` düzenindedir. `expected.json` yalnız puanlama içindir. `training/sekil.py` ile üretilen kare ve daire görüntüleri bu sete ait değildir ve taşınmaz.

Takım klasöründen:

```bash
py -3 tests/test_dataset.py
```
