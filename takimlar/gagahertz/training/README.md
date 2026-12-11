# Eğitim (yalnız PC/GPU)

Bağımlılıklar: [requirements.txt](requirements.txt) (jüri kurmaz; kartta gerekmez).

- `ogretmen/`: Google Perch v2 (TensorFlow). Eğitim kliplerine yumuşak etiket üretir ve PC'de
  referans skor verir. Karta gitmez.
- `veri/`: Xeno-canto'dan veri seçimi ve indirme (`xc_indir.py`, yalnız Python standart kütüphanesi).
  Seçilen türler `turler.csv`'de, kullanılan kayıtlar (atıf bilgileriyle) `kayitlar.csv`'de.
  Ham ses repoya girmez; `~/.cache/gagahertz/veri` altına iner (`--veri-dizini` ile değişir).
- `ogrenci/`, `tidl/`: hazırlanıyor.

## Veri

Yalnız **CC0 ve CC-BY** kayıtlar kullanılır. Xeno-canto'daki Türkiye kuş kayıtlarının neredeyse
tamamı NC/ND lisanslı (11 Aralık 2026: 2400 kayıttan 1'i CC0/CC-BY). Bu yüzden tür listesi
**Türkiye'de Xeno-canto kaydı olan türlerden** alınır, ama kayıtlar Avrupa/Asya/Afrika'daki açık
lisanslı kayıtlardır (çoğu Fransa). Bu bir alan kayması: model Türkiye'de sahada doğrulanmadı.

Seçim ölçütü: alan kaydı (`field recording`), kalite A–D, en az 15 kayıt ve en az 3 farklı
kaydeden; bunu sağlayan 65 türden kaydeden çeşitliliği en yüksek 50'si alındı.

```bash
export XC_API_KEY=...            # https://xeno-canto.org/account; dosyaya yazmayın
python3 training/veri/xc_indir.py meta    # kayıt bilgileri (önbellekli)
python3 training/veri/xc_indir.py sec     # turler.csv, kayitlar.csv
python3 training/veri/xc_indir.py indir   # sesler; yarıda kalırsa yeniden çalıştırın
```
