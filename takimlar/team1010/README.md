# Kayıp Pencere

**Nem sensöründen veri gelmediğinde son ölçümü korumak yeterli mi?**
Kayıp Pencere, T3 Gemstone O1 üzerinde son 60 saniyenin sıcaklık ve nem
ölçümlerinden çevrimdışı tahmin üretir. Kesintide en fazla 30 saniye
**TAHMİN** gösterir. Kesinti sürerse **BİLİNMİYOR** yazar.

- **[SHT35 testi](#sonuçlar):** Eğitimden ayrılan 1.920 pencerede modelin
  30. saniyedeki ortalama mutlak hatası doğrusal trende göre **%55,71 daha düşüktü**.
- **[O1 işlemcisinde tekrar](docs/o1-sonuclar.md#hazır-verinin-o1de-tekrarı):**
  Aynı testten seçilen 480 örnekte **14.400 tahminin tamamı** bilgisayardaki
  tahminlerle bire bir eşleşti.
- **[İlk canlı HDC2010 provası](docs/o1-sonuclar.md#kontrollü-maskeleme):**
  Eğitim aralığı dışındaki 10 pencerede en düşük ortalama mutlak hatayı
  **son ölçümü koruyan yöntem** verdi. Model her seferinde nemi ölçülenden
  yüksek tahmin etti.

[Çalıştırma](#kurulum-ve-çalıştırma) · [Model](#model) · [Sonuçlar](#sonuçlar) · [Demo videosu](#demo-videosu)

## Problem ve kullanım senaryosu

Kart, gelecek 30 saniyenin her biri için ayrı bir bağıl nem tahmini üretir.
Hesaplama sensörün bağlı olduğu kartta yapılır. Böylece tahmin için
ölçümleri başka bir bilgisayara göndermek gerekmez.

- **Gerçek okuma kaybı (`kart.py --izle`):** İlk eksik okumadan önce
  60 kesintisiz ölçüm varsa kart bir kez hesap yapar ve değerleri **TAHMİN**
  etiketiyle gösterir. Geçmiş yetersizse hemen, kesinti sürerse 31. saniyede
  **BİLİNMİYOR** yazar. Veri geri geldiği anda **ÖLÇÜM** gösterilir.
  Bir sonraki tahmin için 60 yeni ve ardışık gerçek okuma gerekir. Geçersiz
  değer, izin veya saat hatasında izleme durur.
- **Kontrollü gizleme (`demo.py --canli`, isteğe bağlı `--panel`):**
  Sensör çalışmaya devam eder.
  Kart, üç yöntemin tahminlerini yeni okumaları almadan önce sabitler.
  Sonraki 30 okumayı modelden gizler ve süre sonunda tahminleri ölçümle
  karşılaştırır. Gerçek bir okuma hatasında demo durur.

[Geçici okuma hatası ve ölçüme dönüş](test_prova.py#L135-L151) ile
[30 saniye sınırı ve yeniden hazırlık](test_prova.py#L175-L198) yalnızca
birim testlerinde sınandı. Kart provasında sensörün fiziksel bağlantısı
kesilmedi. Gerçek kayıpta ölçüm olmadığı için tahmin hatası hesaplanamaz.

## Donanım düzeneği

T3 Gemstone O1 Obsidian üzerindeki [HDC2010](https://docs.t3gemstone.org/tr/boards/o1/peripherals/i2c)
sensörü I²C ile bağlıdır. [Linux IIO okuyucusu](src/README.md) kartın yakın
çevresindeki sıcaklığı ve bağıl nemi saniyede bir okur. **1 Hz** uygulamanın
okuma sıklığıdır. Sera koşulları sınanmadı.

![İşleyiş şeması: HDC2010 → I²C / Linux IIO → 60 sıcaklık ve nem çifti → O1 CPU → 30 tahmin](docs/duzenek.png)

*İşleyiş şemasında t, son gerçek ölçümün alındığı andır. Yeşil bölüm
modelin kullandığı geçmişi, mavi bölüm tahmin edilen 30 saniyeyi gösterir.*

## Kurulum ve çalıştırma

Yetkili O1'de `challenge-01` kökünden çalıştırın. Model depoda; çıkarım
için Python 3.10+ standart kütüphanesi yeterli. Ek paket, eğitim CSV'si
ve indirme gerekmez. [Resmî betik](../../olcum/calistir.py) Bash, `unshare`
ve `ip` kullanır. Referans ortam T3 Gemstone OS Minimal v2026.1
(Ubuntu 22.04) + `t3-gem-o1-edgeai` 11.0'dır.

```bash
# Sensör ve saat kontrolü
python3 -B takimlar/team1010/kart.py --kontrol

# Kontrollü maskeleme: 10 sabit pencere, yaklaşık 15 dakika
python3 -B takimlar/team1010/kart.py --prova

# Hazır test kümesini ayrı çalıştırın. Yalnız yetkili ortamda:
sudo python3 olcum/calistir.py --takim team1010 --cikti "$HOME/team1010-juri-$(date +%s%N)"
```

### Canlı gösterim

Ön kontrolde 10/10 okuma beklenir. Kimlik, ölçek veya zaman hatasında
canlı çalışmayı durdurun. Gösterim için aşağıdaki komutlardan **birini** seçin.

**Klasik görünüm** (varsayılan):

```bash
python3 -B takimlar/team1010/demo.py --canli
```

**Renkli panel** ([O1 web terminalindeki arayüz provası, 146 × 30](docs/teslim.md#panel-provası)):

```bash
python3 -B takimlar/team1010/demo.py --canli --panel
```

İki görünümde de **60/60** ve **HAZIR** göründükten sonra bir kez Enter'a
basın. Beklerken son 60 okuma güncellenir. Enter'dan sonra kart tahminleri
bir kez sabitler. Sonraki 30 saniyenin ölçümleri süre sonunda açılır.
İkinci Enter sonuç ekranını kapatır.

- Gizleme sırasında panelin solunda **son ölçüm**, sağında **+30 saniye
  için sabit tahmin** büyük rakamlarla gösterilir. Süre bitince solda
  **gerçek ölçüm** açılır. Sağdaki tahmin değişmez.
- Üç hata çubuğu aynı pencerenin en büyük mutlak hatasına göre ölçeklenir.
  Aynı görünen hataların çubukları eşit uzunluktadır. En düşük hatalar
  ekrandaki hassasiyetle ayırt edilemiyorsa panel **Ayrışmıyor** yazar.
- Panel için UTF-8 destekli, en az 80 sütun ve 24 satırlık bir terminal
  kullanın. `NO_COLOR=1` renkleri kapatır. Küçük ekranda, sıcaklık eksiye
  düştüğünde veya uyarılar sığmadığında ilgili ekran kısa metinle gösterilir.
  Çok dar terminallerde satırlar kayabilir. Uyarılar korunur.
  `DOSYA OYNATMA` ve `YAPAY TEST` çevrimdışı kaynaklardır.

Gerçek okuma kaybını izlemek için ayrı komut:
`python3 -B takimlar/team1010/kart.py --izle`.
[İzlemenin sınırları](src/README.md#gerçek-okuma-kaybı) ·
[Prova çıktıları ve yerel oynatma](src/README.md#hazır-test-ve-yerel-oynatma)

## Model

- **Görev ve mimari:** Çok ufuklu regresyon. Gelecek 30 saniyenin her biri
  için ayrı bir `HistGradientBoostingRegressor` eğittik. Her modelde 96,
  **30 modelde toplam 2.880 karar ağacı** var. Modeller aynı 60 ölçüm
  çiftinden çıkarılan [20 özelliği](src/tahmin.py) kullanır: 10 sıcaklık,
  10 bağıl nem özelliği. Her model mutlak hata kaybıyla `RH(t+h) − RH(t)`
  farkını öğrenir. Tahmin edilen farkı son ölçüme ekleriz.
  Bir saniyenin tahmini sonraki modele girdi olmaz. Hazır model kullanılmadı.
- **Dosya ve işlemci:** [nem.json](model/nem.json) (2.120.958 bayt, yaklaşık
  2,02 MiB) ağaçları, eğitim sınırlarını ve deneysel aralıkları içerir.
  Özellikler ve tüm çıkarım O1 CPU üzerinde saf Python ile hesaplanır.
  Hızlandırıcıya derleme yapılmadı; TIDL kullanılmadı.
- **Ölçüt:** +30 s ortalama mutlak hata (MAE), bağıl nem yüzde puanı.
  Beklenen boşluğun sonundaki sapmayı doğrudan sensör biriminde gösterir.
  Düşük değer daha iyidir. P95, ilgili ölçütün 95. yüzdeliğidir.
- **Eğitim verisi:** [Pieters vd. (2020)](https://doi.org/10.5281/zenodo.3897242),
  yetiştirme odasında [SHT35](https://pmc.ncbi.nlm.nih.gov/articles/PMC7309107/).
  `processed-data.csv`: 555.960.178 bayt, 1.185.366 satır. Girdiler `temp`
  ve `rh`; satır sayacından türetilen nominal 1 Hz zaman yalnız sıralama içindir.
- **Eğitim:** Windows x64, Python 3.15.1, tek iş parçacığı, tohum 1010.
  İki eğitim ve doğrulama çalışması 44,74 ve 46,67 s sürdü. 20–28 Aralık
  2019 eğitim, 29 Aralık kalibrasyon, 30–31 Aralık doğrulama. Bölümler
  arasında 90 s boşluk var. [Protokol ve ayarlar](training/README.md).
- **Test verisi:** 1–2 Ocak 2020. [Paylaşılan alt küme](test-seti/README.md)
  her dördüncü pencereyi içerir: 480 örnek, 759.820 bayt CSV. Girdi başına
  60 satır `saniye,temp,rh`. Ayrı `etiketler.csv` dosyasında `dosya_adi,deger`;
  hedef aynı sensörün son girdiden 30 s sonraki okumasıdır.

## Sonuçlar

Her pencerede son girdiden **30 saniye sonraki** sensör okumasıyla tahmin
arasındaki mutlak farkı aldık. Tablo bu farkların ortalamasını (+30 s MAE)
bağıl nem yüzde puanı olarak gösterir. **Düşük değer daha iyidir.**
Sensörün kendi doğruluğu bu karşılaştırmanın kapsamı dışındadır.

| Deney | Pencere sayısı | Model | Son ölçüm | Doğrusal trend |
|:---|---:|---:|---:|---:|
| Ayrılmış SHT35 testi | 1.920 | 0,2232 | 0,5992 | 0,5041 |
| O1 CPU, hazır örnekler | 480 | 0,200187 | 0,5567 | 0,4940 |
| HDC2010, ilk canlı kontrollü prova | 10 | 0,4275 | 0,3183 | 0,3310 |

**Son ölçüm** yöntemi nemin değişmeyeceğini varsayar. **Doğrusal trend**
son 30 nem ölçümüne bir doğru uydurur ve doğruyu hedef saniyeye uzatır.
SHT35 testinde ayrıca **son 10 nem ölçümünün ortalamasını** kullandık.

### SHT35 testinde 1–30 saniye

Her hedef saniye için aynı 1.920 penceredeki mutlak hataların ortalamasını
aldık. **Model, 30 hedefin her birinde üç basit yöntemden de daha düşük
ortalama mutlak hata verdi.** Tek tek pencerelerde sıralama değişti.
Örneğin [480 örneklik alt kümede](docs/denetim.md) 30. saniyedeki ölçüme
359 kez model, 121 kez trend daha yakındı.

![SHT35 testinde dört yöntemin 1–30 saniye arası ortalama mutlak hatası. Modelin 30. saniyedeki hatası 0,2232 yüzde puanı.](docs/tahmin-hatasi.png)

Grafiğin kaynağı: [1–2 Ocak 2020 test sonuçları](docs/test.json),
`ufuklar[].mae` alanı. Dördüncü saniyede son ölçüm ve trend çizgileri
üst üste görünür. Kayıtlı değerlere göre basit yöntemler arasında ilk
dört saniyede son ölçüm, sonraki 26 saniyede trend öndedir.

+30 saniyede modelin MAE'si trende göre **%55,71**, son ölçüme göre
**%62,74** daha düşüktü. Bu oranları yalnızca ayrılmış iki test günü için
yuvarlanmamış değerlerle hesapladık: `(referans MAE − model MAE) / referans MAE × 100`.
Modelin mutlak hata P95'i 0,7788 puandı. Değişimin yüksek olduğu
[207 pencerede](docs/denetim.md) bu değer 2,4182 puana çıktı.

### O1 üzerinde tekrar ve canlı prova

- **O1 CPU:** İlk satırdaki 1.920 pencerenin her dördüncüsü
  [önceden belirlenen kurala göre](test-seti/README.md) seçildi. Bu 480 örnek
  aynı testin alt kümesidir. Takımın [resmî betikle yaptığı çevrimdışı
  provada](docs/o1-sonuclar.md) kartın ürettiği 14.400 tahmin (480 × 30)
  yerel tekrarla bire bir eşleşti. Bu eşleşme, aynı girdilerle çıkarımın
  tekrarlanabildiğini gösterir. Resmî jüri sonucu henüz yok.
- **HDC2010:** [İlk canlı provada](docs/o1-sonuclar.md#kontrollü-maskeleme)
  **900/900 okuma** alındı. On pencerenin tamamında hem eğitim aralığı
  hem de HDC2010'un tipik doğruluk bölgesi uyarısı görüldü. Trend 6 kez
  ölçüme en yakın yöntemdi. On pencerenin ortalamasında en düşük hata
  **son ölçümdeydi**. [Bu koşullarda](docs/o1-sonuclar.md#ölçüm-sınırları)
  modelin üstünlüğü gösterilemedi.

**Gecikme (yalnızca 480 hazır örnek):** O1 CPU'da pencere başına 30 tahminin
birlikte hesaplanması ortalama **22,497 ms** sürdü. P95 **26,183 ms** idi.
[Süreye](src/README.md) dosya okuma ve puanlama dahil değildir. FPS ölçülmedi.
TIDL kullanılmadı. Kartta Edge AI paketi ve `/opt/t3-edgeai-env`
bulunmadığından tam referans ortamı doğrulanmadı.

## Demo videosu

**[Kayıp Pencere’yi O1 üzerinde canlı izleyin · 1 dk 26 sn](https://www.youtube.com/watch?v=Lr7fUVf7bjA)**

[00:31](https://www.youtube.com/watch?v=Lr7fUVf7bjA&t=31s) — Kart, son 60 sıcaklık ve nem ölçümünden
30 tahmin üretir. HDC2010 okumaya devam eder. Sonraki ölçümler
karşılaştırma için saklanır ve modele verilmez.

[01:01](https://www.youtube.com/watch?v=Lr7fUVf7bjA&t=61s) — Kartın 30 saniye önce sabitlediği tahmin
%20,8919, ölçülen bağıl nem %21,0510. Bu pencerede en düşük mutlak
hata modeldeydi (0,1591 yüzde puanı). Ekrandaki uyarı, koşulların
eğitim aralığı dışında olduğunu gösteriyor.

Bu tek gösterimi [ilk 10 pencerelik canlı provaya](docs/o1-sonuclar.md#kontrollü-maskeleme)
eklemedik. [Gösterim adımları ve teslim kontrolü](docs/teslim.md).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Çalışma; nem tahmin modelini,
kartta saf Python çıkarımını, kayıp izlemeyi ve kontrollü gizleme panelini
kapsar. Modeli SHT35 testinde üç basit yöntemle, canlı provada son ölçüm
ve doğrusal trendle karşılaştırdık.

## Kullanılan yapay zekâ araçları

- **OpenCode (OpenAI GPT-6.3 Astra):** Kaynak inceleme, Python ve Bash
  geliştirme, eğitim, test, yetkili O1 terminalinde ölçüm, sonuç doğrulama
  ve Türkçe belge hazırlama. Beş alt ajan salt okunur inceleme yaptı.
  Panel kodunu inceledi, ekran sorunlarını düzeltti, ek birim testleri
  yazdı ve paneli yetkili O1 oturumunda başlattı. Grafiği ve sayısal
  iddiaları kayıtlı sonuçlarla karşılaştırdı.
- **ChatGPT/Codex:** Değerlendirme, sonuç kontrolü, Türkçe belgeler ve
  düzenek şemasının hazırlanmasına destek verdi. Panelin ilk kodu ve
  yedi testi Codex çalışma alanından alınan yamayla geldi. README özeti
  ve kayıtlı sonuçlardan üretilen hata grafiği de Codex desteğiyle hazırlandı.

Karttaki çıkarım sırasında asistan veya çevrimiçi hizmet gerekmez.

## Takım ve lisans

- **Takım:** Team1010, bireysel. **Takım Kaptanı / Üyeler:** tek katılımcı,
  GitHub fork hesabı `burak-dev-sys`. **Danışman:** yok.
- **Lisans:** Team1010 kodu ve çalışma dosyaları [MIT](LICENSE).
- **Üçüncü taraf veri:** Olivier Pieters, Tom De Swaef, Peter Lootens,
  Michiel Stock, Isabel Roldán-Ruiz ve Francis wyffels (2020),
  [Zenodo 3897242](https://zenodo.org/records/3897242),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Bu lisans
  [dönüştürülmüş jüri verisinde](test-seti/README.md) de korunur.
- **Kütüphaneler:** Python standart kütüphanesi (PSF); masaüstünde
  [scikit-learn](https://github.com/scikit-learn/scikit-learn),
  [SciPy](https://github.com/scipy/scipy), [joblib](https://github.com/joblib/joblib)
  ve [threadpoolctl](https://github.com/joblib/threadpoolctl) (BSD-3-Clause),
  [narwhals](https://github.com/narwhals-dev/narwhals) (MIT),
  [NumPy](https://github.com/numpy/numpy) (BSD-3-Clause, dağıtımda ayrıca
  0BSD, MIT, Zlib, CC0-1.0).
  [Sürümler](training/requirements.txt). Bu paketler model dosyasına gömülmez.
