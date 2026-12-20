# Kayıp Pencere

Sensör okunamadığında o anki bağıl nem bilinmez.
Kayıp Pencere, T3 Gemstone O1 üzerinde internete bağlanmadan nem tahmini üretir.
Gerçek bir okuma kaybında kart en fazla 30 saniye boyunca tahmin gösterir.

## Problem ve kullanım senaryosu

Model son 60 saniyenin sıcaklık ve bağıl nem ölçümlerini kullanır.
Gelecek 30 saniyenin her biri için ayrı bir nem tahmini üretir.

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

**Aday panel** (yerelde sınandı, gerçek O1 provası bekliyor):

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

- **Görev ve mimari:** Çok ufuklu regresyon. `HistGradientBoostingRegressor`
  ile +1…30 s için ayrı ayrı `RH(t+h) − RH(t)` öğrenilir. Her ufukta 96
  ağaç, aynı 60 sıcaklık/nem çiftinden çıkarılan 20 özellik ve mutlak hata
  kaybı kullanılır. Tahmine son nem eklenir. Hazır model kullanılmadı.
- **Dosya ve işlemci:** [nem.json](model/nem.json) ağaçları, eğitim sınırlarını
  ve deneysel aralıkları içerir. Özellikler ve tüm çıkarım O1 CPU üzerinde
  saf Python ile hesaplanır. Hızlandırıcıya derleme yapılmadı; TIDL kullanılmadı.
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

Her yöntem için son girdiden **30 saniye sonraki** tahmin, o andaki gerçek
ölçümle karşılaştırıldı. Tabloda ortalama mutlak hata (+30 s MAE) bağıl nem
yüzde puanı olarak verilmiştir. **Düşük değer daha iyidir.**

| Deney | Pencere sayısı | Model | Son ölçüm | Doğrusal trend |
|:---|---:|---:|---:|---:|
| Ayrılmış SHT35 testi | 1.920 | 0,2232 | 0,5992 | 0,5041 |
| O1 CPU, hazır örnekler | 480 | 0,200187 | 0,5567 | 0,4940 |
| HDC2010, ilk canlı kontrollü prova | 10 | 0,4275 | 0,3183 | 0,3310 |

**Son ölçüm** yöntemi nemin değişmeyeceğini varsayar. **Doğrusal trend**
son 30 nem ölçümüne bir doğru uydurup bu doğruyu 30 saniye ileri uzatır.

- **SHT35:** Modelin trende göre **%55,71** hata düşüşü yalnızca
  [eğitimden ayrılan son iki tam günün testinde](docs/test.json) ölçüldü.
  Modelin mutlak hata P95'i 0,7788 puandı. Değişimin yüksek olduğu
  [207 pencerede](docs/denetim.md) bu değer 2,4182 puana çıktı.
- **O1 CPU:** İlk satırdaki 1.920 pencerenin her dördüncüsü
  [önceden belirlenen kurala göre](test-seti/README.md) seçildi. Bu 480 örnek
  aynı testin alt kümesidir. Takımın [resmî betikle yaptığı çevrimdışı
  provada](docs/o1-sonuclar.md) kartın ürettiği 14.400 tahmin (480 × 30)
  yerel tekrarla bire bir eşleşti. Bu eşleşme, aynı girdilerle çıkarımın
  tekrarlanabildiğini gösterir. Resmî jüri sonucu henüz yok.
- **HDC2010:** [İlk canlı provada](docs/o1-sonuclar.md#kontrollü-maskeleme)
  900/900 okuma ve 10 geçerli pencere kaydedildi. En düşük ortalama hata
  **son ölçümdeydi**.
  Model her pencerede yüksek tahmin verdi. On pencerenin tamamı eğitim
  aralığı dışındaydı. [Bu tek prova](docs/o1-sonuclar.md#ölçüm-sınırları)
  farkın nedenini belirlemeye yetmez.

**Gecikme (yalnızca 480 hazır örnek):** O1 CPU'da pencere başına 30 tahminin
birlikte hesaplanması ortalama **22,497 ms** sürdü. P95 **26,183 ms** idi.
[Süreye](src/README.md) dosya okuma ve puanlama dahil değildir. FPS ölçülmedi.
TIDL kullanılmadı. Kartta Edge AI paketi ve `/opt/t3-edgeai-env`
bulunmadığından tam referans ortamı doğrulanmadı.

## Demo videosu

Nihai demo videosu henüz yok. [Tek çekim metni ve teslim kontrolü](docs/teslim.md).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Çalışma; nem tahmin modelini,
kartta saf Python çıkarımını, kontrollü maskelemeyi, kayıp izlemeyi
ve aynı geçmişe dayanan iki basit yöntemle karşılaştırmayı kapsar.

## Kullanılan yapay zekâ araçları

- **OpenCode (OpenAI GPT-6.3 Astra):** Kaynak inceleme, Python ve Bash
  geliştirme, eğitim, test, yetkili O1 terminalinde ölçüm, sonuç doğrulama
  ve Türkçe belge hazırlama. Beş alt ajan salt okunur inceleme yaptı.
  Aday panel için yerel kod incelemesi, ekran düzeltmeleri, ek birim
  testleri ve kayıtlı O1 verileriyle karşılaştırma yapıldı.
- **ChatGPT/Codex:** Değerlendirme, sonuç kontrolü, Türkçe belgeler ve
  düzenek şemasının hazırlanmasına destek verdi. Panelin ilk kodu ve
  yedi testi Codex çalışma alanından alınan yamayla geldi.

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
