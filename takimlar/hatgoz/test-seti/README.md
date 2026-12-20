# test-seti/

Jüri Heyeti'nin modeli test edeceği veri. Biçim, yarışmanın segmentasyon test seti biçimidir.

| Yol | İçerik |
|---|---|
| `siniflar.txt` | 0. satır `arka_plan`, 1. satır `boru` |
| `goruntuler/ornek_NNN.jpg` | 110 görüntü, 2704×1520 RGB |
| `maskeler/ornek_NNN.png` | Görüntüyle aynı boyutta, tek kanallı 8 bit PNG; piksel değeri sınıf numarası (0 arka plan, 1 boru) |
| `kaynak_eslesme.csv` | Her örneğin SubPipeMini'deki özgün dosya adı (zaman damgası) |
| `kaynak.txt` | SubPipe atıf metni |

## Kaynak ve eğitimden ayrım

Görüntüler [SubPipe](https://zenodo.org/records/12666132) veri setinin bölütleme alt kümesi SubPipeMini'den gelir. SubPipeMini tek ve kesintisiz bir dalıştır; 647 etiketli kare zamana göre sıralanıp bölünmüştür:

| Bölüm | Kare | Kullanım |
|---|---:|---|
| Eğitim, ilk yüzde 65 | 420 | Eğitim ve TIDL kalibrasyon kareleri |
| Tampon | 20 | Hiçbir yerde kullanılmaz |
| Doğrulama, sonraki yüzde 15 | 77 | En iyi kontrol noktasının seçimi, eşik taraması |
| Tampon | 20 | Hiçbir yerde kullanılmaz |
| **Test, son yüzde 20** | **110** | **Bu klasör.** Eğitimde, model seçiminde ve kalibrasyonda kullanılmadı |

Ardışık kareler aynı sahneyi paylaştığı için rastgele bölme test skorunu şişirirdi; zamansal bölme ve tamponlar bunu önler. 110 karenin 2'sinde boru yoktur; boru pikselleri toplamın yüzde 16,4'üdür. Klasör `training/test_seti_olustur.py` ile, eğitimdeki bölme fonksiyonunun aynısı kullanılarak üretilmiştir.

## Lisans ve atıf

SubPipe, CC BY 4.0 lisanslıdır. İstenen atıf metni:

> SubPipe is a public dataset of a submarine outfall pipeline, property of Oceanscan-MST. This dataset was acquired with a Light Autonomous Underwater Vehicle by Oceanscan-MST, within the scope of Challenge Camp 1 of the H2020 REMARO project.
