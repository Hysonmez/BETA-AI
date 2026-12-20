# test-seti/

Nesne tespiti biçimi ([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)):

- `siniflar.txt`: tek sınıf, `insan` (indeks 0)
- `goruntuler/*.jpg`: 150 dron görüntüsü, en uzun kenar 1280 piksel
- `etiketler/*.txt`: YOLO biçimi, `0 cx cy w h` (0-1 normalize); insansız görüntüde boş dosya
- `kaynak_listesi.txt`: her görüntünün VisDrone'daki özgün adı

Kaynak: VisDrone2019-DET test-dev bölümü, `training/test_seti_hazirla.py --sayi 150 --tohum 2026` ile üretildi. Bu bölüm eğitimde ve doğrulamada kullanılmadı. VisDrone'un "yok sayılan bölge" kutuları görüntüde griyle örtüldü. Görüntüler yüksekten çekildiği için kişiler tanınamaz; yine de yüz ya da plaka seçilebilen görüntü varsa çıkarılmalıdır.

Lisans: görüntüler ve etiketler VisDrone2019-DET'ten türetilmiştir, CC BY-NC-SA 3.0 (AISKYEYE, Tianjin Üniversitesi).
