# Eğitim (yalnız PC/GPU)

Bağımlılıklar: [requirements.txt](requirements.txt) (jüri kurmaz; kartta gerekmez).

- `ogretmen/`: Google Perch v2 (TensorFlow). Eğitim kliplerine yumuşak etiket üretir ve PC'de
  referans skor verir. Karta gitmez.
- `veri/`: veri seçimi ve indirme (yalnız Python standart kütüphanesi): Xeno-canto (`xc_indir.py`),
  iNaturalist/GBIF (`inat_indir.py`), bölme (`bol.py`). Seçilen türler `turler.csv`'de, kayıtlar
  `kayitlar.csv` / `inat_kayitlar.csv` / `inat_egitim_kayitlar.csv`'de, bölme `bolme.csv`'de.
  Ham ses repoya girmez; `~/.cache/gagahertz/veri` altına iner (`--veri-dizini` ile değişir).
- `ogrenci/`: öğrenci (küçük CNN). `pencere_cikar.py` eğitim/doğrulama kayıtlarından 5 sn pencere,
  log-mel ve Perch logitleri (yumuşak etiket) üretir (önbellekli); `egit.py` CE + damıtma (KL) ile eğitir;
  `disa_aktar.py` ONNX'e aktarır (`model/ogrenci.onnx`).
- `tidl/`: TIDL 8-bit derleme (Docker, edgeai-tidl-tools 11_00_06_00), bkz. [tidl/README.md](tidl/README.md).

## Veri

Durum 12 Aralık 2026. Türkiye için hazır kuş sesi kaynağı az: GBIF'teki 3.076 Türkiye kuş sesinin
2.132'si Xeno-canto, 880'i iNaturalist, kalan 64'ü Observation.org ve Animal Sound Archive.
Bu yüzden eğitim verisi Türkiye ve komşulardan alınıp Avrupa'dan tamamlanır; test Türkiye'dir.

**Lisans.** CC0, CC-BY, CC-BY-SA, CC-BY-NC, CC-BY-NC-SA. ND (türetme yok) hiçbir yerde
kullanılmaz: klip kesmek türetmedir. Yarışma ticari değildir; her kaydın atfı ve lisansı
[docs/veri-atiflari.csv](../docs/veri-atiflari.csv)'dedir. Eğitim kayıtlarının çoğu CC-BY-NC-SA
olduğu için bu veriyle eğitilen ağırlıklar da ticari olmayan kullanım içindir.

**Tür listesi (50 tür + `kus_yok`, `xc_indir.py sec --secim yayginlik`).** GBIF'te Türkiye'deki
kuş gözlem sayısına göre en yaygın 150 tür içinden, iNaturalist Türkiye'de en az 3 test kaydı ve
2 gözlemcisi olanlar, yaygınlık sırasıyla. Seçilenler en yaygın 115 tür içinde (sıra medyanı 48).
Bu ölçütü sağlayan 55 türden yaygınlık sırası en geride olan 5'i alınmadı.

**Eğitim kaynakları:**

| Kaynak | Kayıt | Not |
| --- | --- | --- |
| Xeno-canto, altı ülke (TR, GR, BG, GE, CY, AM) | 2.512 kuş (724'ü Türkiye) | Uygun kayıtların hepsi |
| Xeno-canto, Avrupa geneli | 2.523 kuş | Altı ülkede 100'den az kaydı olan türler 100'e tamamlanır |
| iNaturalist, komşu ülkeler (GR, BG, CY, GE, AM) | 1.400 | Telefon kayıtları; test ile kayıt ortamı farkını azaltır |
| Xeno-canto kuş dışı (`kus_yok`) | 800 | Çekirge, kurbağa, yarasa, kara memelisi |

Ölçütler: alan kaydı (`field recording`), kalite A–D, Avrupa'dan eklenenlerde en çok 300 sn.
Avrupa'dan tamamlama önce kaliteye bakar, kaydedenler arasında sırayla seçer (çeşitlilik) ve
deterministiktir. Tür başına kayıt medyanı 100 (Xeno-canto). 100'ün altında kalanlar Avrupa'da da
az kaydı olan türler: *Spilopelia senegalensis* (19), *Pycnonotus xanthopygos* (25),
*Vanellus spinosus* (32), *Sitta neumayer* (91).

Bu bir alan kayması: kayıtların yarısı Türkiye dışından (Avrupa'dakilerin çoğu Fransa, İspanya,
Almanya). Model Türkiye'de sahada doğrulanmadı.

**Test: iNaturalist Türkiye** (`inat_indir.py`, araştırma düzeyi gözlemler). Seçili türlerde
606 ses kaydı, 182 gözlemci; tür başına en az 3, medyan 7 kayıt. Lisans: 470 CC-BY-NC, 111 CC-BY,
24 CC0, 1 CC-BY-NC-SA (seçili türler; tüm türlerde 783 kayıt, 219 gözlemci). Hiçbiri eğitime girmez. Test gözlemcilerinin Xeno-canto ve
komşu ülke iNaturalist kayıtları eğitimden çıkarılır (kaydeden ayrıklığı, ad eşleşmesiyle).
Test seti (en çok 500 adet 5 sn klip) bu kayıtlardan kesilir: `test_seti_yap.py`, ayrıntı
[test-seti/README.md](../test-seti/README.md).

**Test "kuş yok": iNaturalist Türkiye kuş dışı** (`inat_indir.py --kume kusdisi`): 95 ses kaydı
(56 böcek, 20 memeli, 17 amfibi, 2 sürüngen; 25 takson, 54 gözlemci). Lisans: 74 CC-BY-NC, 15 CC-BY,
6 CC0. Hiçbiri eğitime girmez; gözlemcisi eğitim verisinde kaydı olanlar test seçiminde atlanır.

**"Kuş yok" sınıfı (`kus_yok`):** altı ülke ve dünya genelindeki çekirge, kurbağa, yarasa ve kara
memelisi kayıtları (arka planında başka tür işaretli olanlar ve 10 dakikadan uzunlar hariç; gruplar
arasında dengeli en çok 800 kayıt). Kuş kayıtlarının kuşsuz kesitleri ayrı
örnek olarak eklenmedi; bu pencerelerde öğretmen hedefi olasılığı `kus_yok`'a kaydırır (`training/ogrenci/egit.py`).

Sunucuda artık bulunmayan kayıtlar (404) `haric.txt`'ye yazılır ve seçimde atlanır.

```bash
export XC_API_KEY=...                                  # https://xeno-canto.org/account; dosyaya yazmayın
python3 training/veri/inat_indir.py meta               # iNat Türkiye (test), önce bu
python3 training/veri/inat_indir.py --kume egitim meta # iNat komşu ülkeler (eğitim)
python3 training/veri/xc_indir.py meta                 # Xeno-canto + GBIF yaygınlık + Avrupa (önbellekli)
python3 training/veri/xc_indir.py sec                  # turler.csv, kayitlar.csv
python3 training/veri/xc_indir.py indir                # sesler; yarıda kalırsa yeniden çalıştırın
python3 training/veri/inat_indir.py indir              # iNat sesleri -> WAV (ffmpeg)
python3 training/veri/inat_indir.py --kume egitim indir
python3 training/veri/inat_indir.py --kume kusdisi meta   # iNat Türkiye kuş dışı (test kus_yok)
python3 training/veri/inat_indir.py --kume kusdisi indir
python3 training/veri/bol.py                           # bolme.csv, docs/veri-atiflari.csv
```

### Test setinde konuşma kontrolü (elle dinleme)

Perch'ün insan sesi sırası sınırda olan pencereler (`konusma_sinirda.csv`) dinlenene kadar test setine
**alınmaz**; dinlemek için WAV'ları `~/.cache/gagahertz/veri/test_seti/dinle/` altındadır.
`konusma_kontrol.csv`'de her klibin `karar` sütununa `temiz` ya da `konusma` yazın (boş = dinlenmedi;
başka değer hata verir). Test setindeki herhangi bir klip de `konusma` işaretlenebilir.

```bash
py=~/.cache/gagahertz/venv-egitim/bin/python
$py training/veri/test_seti_yap.py yaz      # çıkan/giren klipleri raporlar; test-seti/ yeniden yazılır
$py training/sonuclari_hesapla.py           # (a) Perch, (b) öğrenci CPU, (c) TIDL emülasyonu → tablo
```

`konusma` işaretlenen klip çıkar, yerine aynı sınıftan sıradaki aday girer (seçim deterministik;
diğer klipler değişmez). `temiz` işaretlenen klip aday olur: sınıfı 10'dan azsa eklenir, doluysa
sırası gelirse o sınıfın son klibinin yerini alır. Öğretmen etiketleri ve öğrenci eğitimi test setinden
bağımsızdır (test kayıtları ve gözlemcileri eğitimden zaten çıkarılmıştır); yeniden eğitim gerekmez.

Ek olarak `konusma_tara.py` test kliplerini Silero VAD ve YAMNet ile tarar; ikisinin birden konuşma bulduğu
klipler `konusma_otomatik.csv`'ye yazılır ve alınmaz. Bu otomatik bir elemedir, dinleme yerine geçmez. Aynı ses
farklı türlerle yüklenmişse kayıtların hepsi, aynı türle yüklenmişse biri dışındakiler elenir.

### Bölme (`bol.py`, deterministik)

- **Test: kaydeden bazında ayrık.** Aynı kişinin farklı yazımları ("Philippe Grange" /
  "GRANGE_philippe") ve ortak kayıtlar ("A, B") tek kaydeden grubunda birleştirilir; bir grup ya
  tamamen testte ya tamamen dışındadır. Test grupları açgözlü seçilir: sınıf başına en az 4 kayıt,
  eğitimde sınıf başına en az 8 kayıt kalır, 1 Eylül 2025 sonrası yüklenenler (Perch 2.0
  makalesinden sonra; öğretmenin eğitim verisinde olamaz) tercih edilir, 150'den çok kaydı olan
  kaydedenler teste alınmaz.
- **Doğrulama: eğitim kaydedenlerinden kayıt bazında** (~%12). Aynı kaydedenin kayıtları hem
  eğitimde hem doğrulamada olabilir; doğrulama yalnız erken durdurma ve ayar içindir, iyimser sonuç
  verir. Asıl ölçüm test setidir.

Komşu ülke iNaturalist kayıtları bölünmez, tümü eğitime girer (Xeno-canto test kaydedenlerininkiler hariç).
Buradaki Xeno-canto testi ikincil, kaynak içi bir ölçümdür; asıl test iNaturalist Türkiye'dir.

| Bölüm | Kayıt | Saat | Kaydeden grubu | Sınıf başına kayıt (min / medyan) | 2025-09 sonrası yüklenen |
| --- | --- | --- | --- | --- | --- |
| Eğitim (Xeno-canto) | 4786 | 80,9 | 697 | 13 / 83 | %21 |
| Eğitim (iNat komşu) | 1400 | — | 315 gözlemci | 0 / 22 | — |
| Doğrulama | 650 | 11,3 | 240 | 2 / 11 | %16 |
| Test (Xeno-canto, ikincil) | 399 | 4,5 | 28 | 4 / 7 | %43 |

iNaturalist komşu kaydı olmayan 3 sınıf var. 2025-09 öncesi yüklenen Xeno-canto kayıtları Perch'ün
eğitim verisinde olabilir (öğretmen skorları bu kayıtlarda iyimser olabilir; öğrenci için sızıntı değildir).
