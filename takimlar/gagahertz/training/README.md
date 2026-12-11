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

**"Kuş yok" sınıfı (`kus_yok`):** dünya genelindeki CC0/CC-BY çekirge, kurbağa, yarasa ve kara
memelisi kayıtları (arka planında başka tür işaretli olanlar ve 10 dakikadan uzunlar hariç; 589 kayıt).
Ayrıca öğretmen etiketlemesinden sonra kuş kayıtlarının kuşsuz kesitleri eklenecek.

Sunucuda artık bulunmayan kayıtlar (404) `haric.txt`'ye yazılır ve seçimde atlanır.

```bash
export XC_API_KEY=...            # https://xeno-canto.org/account; dosyaya yazmayın
python3 training/veri/xc_indir.py meta    # kayıt bilgileri (önbellekli)
python3 training/veri/xc_indir.py sec     # turler.csv, kayitlar.csv
python3 training/veri/xc_indir.py indir   # sesler; yarıda kalırsa yeniden çalıştırın
python3 training/veri/bol.py              # bolme.csv, docs/veri-atiflari.csv
```

### Bölme (`bol.py`, deterministik)

- **Test: kaydeden bazında ayrık.** Aynı kişinin farklı yazımları ("Philippe Grange" /
  "GRANGE_philippe") ve ortak kayıtlar ("A, B") tek kaydeden grubunda birleştirilir; bir grup ya
  tamamen testte ya tamamen dışındadır. Test grupları açgözlü seçilir: sınıf başına en az 4 kayıt,
  eğitimde sınıf başına en az 8 kayıt kalır, 1 Eylül 2025 sonrası yüklenenler (Perch 2.0
  makalesinden sonra; öğretmenin eğitim verisinde olamaz) tercih edilir, 150'den çok kaydı olan
  kaydedenler teste alınmaz.
- **Doğrulama: eğitim kaydedenlerinden kayıt bazında** (~%12). Eğitimin çoğu iki kaydedenden
  geldiği için kaydeden ayrımı burada mümkün değil; doğrulama yalnız erken durdurma ve ayar içindir,
  iyimser sonuç verir. Asıl ölçüm test setidir.

| Bölüm | Kayıt | Saat | Kaydeden grubu | Sınıf başına kayıt (min / medyan) | 2025-09 sonrası yüklenen |
| --- | --- | --- | --- | --- | --- |
| Eğitim | 1831 | 15,1 | 87 | 7 / 17 | %53 |
| Doğrulama | 246 | 1,9 | 20 | 1 / 2 | %53 |
| Test | 429 | 3,7 | 14 | 2 / 7 | %60 |

Testte hedefin altında kalan iki sınıf var: *Muscicapa striata* (2 kayıt) ve *Cisticola juncidis*
(3 kayıt). Test kayıtlarının %40'ı 2025-09 öncesi yüklendi; bunlar Perch'ün eğitim verisinde
olabilir (öğretmen skorları bu kayıtlarda iyimser olabilir; öğrenci için sızıntı değildir).
Test setinin kendisi (en çok 500 adet 5 sn klip) bu kayıtlardan sonraki adımda kesilecek.
