# test-seti/

Bu klasörde jürinin modeli test etmesi için 240 PCB görüntüsü ve kusur maskeleri var. PCB1, PCB2, PCB3 ve PCB4 türlerinin her birinden 30 normal ve 30 kusurlu görüntü seçtim. Biçim segmentasyon: her görüntü `goruntuler/<ad>.jpg`, maskesi `maskeler/<ad>.png`. Maskede kusurlu pikseller 1, geri kalanı 0.

## Kaynak ve lisans

- **Veri seti:** VisA (Visual Anomaly), Amazon. İndirme adresi: <https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar> (proje sayfası: <https://github.com/amazon-science/spot-diff>).
- **Lisans:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Bu klasördeki görüntüler ve maskeler VisA'dan türetilmiştir ve aynı lisansla dağıtılır.
- **Atıf:** Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang, Onkar Dabeer. *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation.* ECCV 2022.

## Yapılan değişiklikler

- **Seçim:** yalnız VisA'nın resmî `split_csv/1cls.csv` dosyasında `split=test` olan satırlar kullanıldı. Model bu satırlarla eğitilmedi; eşikler de bu satırlardan hesaplanmadı. Her kategoriden 30 normal ve 30 kusurlu görüntü, tohum 2026 ile rastgele seçildi.
- **Görüntüler:** uzun kenar 512 px olacak biçimde çift doğrusal (bilinear) yöntemle küçültüldü ve JPEG kalite 92 ile kaydedildi. Model girişi 256 × 256 olduğu için küçültme ön işlemin bir parçasıdır.
- **Maskeler:** VisA maskesi ikili yapıldı (kusur = 1, arka plan = 0) ve görüntüyle aynı boyuta en yakın komşu yöntemiyle küçültüldü. Normal görüntülerin maskesi tümüyle 0'dır.
- **Adlandırma:** dosyalar `<kategori>_<sıra>` biçiminde yeniden adlandırıldı. Sıra karıştırıldığı için dosya adından etiket anlaşılmaz.

Seçimi yeniden üretmek için: `python training/degerlendir/test_seti_sec.py --veri <VisA kökü> --cikti test-seti`.

## kaynak.json

Her test görüntüsünün VisA'daki kaynağını kaydeder:

- `tohum`: seçimde kullanılan rastgele tohum (2026).
- `ornekler[]`: her test görüntüsü için bir kayıt:
  - `ad`: bu klasördeki dosya adı, uzantısız (`goruntuler/<ad>.jpg`, `maskeler/<ad>.png`),
  - `kaynak`: VisA kökündeki özgün görüntünün yolu (ör. `pcb1/Data/Images/Anomaly/046.JPG`),
  - `kategori`: `pcb1` … `pcb4`,
  - `etiket`: `normal` ya da `anomaly`.

Kişisel veri yoktur: görüntülerde yalnız baskılı devre kartları bulunur.
