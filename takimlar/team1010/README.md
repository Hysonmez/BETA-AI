# Kayıp Pencere

Kayıp Pencere, T3 Gemstone O1 üzerinde son 60 saniyenin sıcaklık ve bağıl
nem ölçümlerinden gelecek 30 saniyenin nemini tahmin eder.
[İlk kart deneyinde](docs/o1-sonuclar.md) en düşük ortalama hata, son
ölçümü koruyan yöntemdeydi.

## Problem ve kullanım senaryosu

Kısa bir okuma kaybında kart, buluta bağlanmadan geçici bir nem tahmini
gösterebilir. Sulama veya havalandırma kararı vermez.

- **Kontrollü maskeleme:** Sensör çalışır. Gelecek okumalar modelden gizlenir;
  30 saniye sonra üç yöntem gerçek ölçümle karşılaştırılır. Okuma hatası
  olursa etkileşimli demo durur.
- **Gerçek kayıp izleme:** `kart.py --izle` ilk eksikte 60 ardışık okuma
  varsa bir kez tahmin üretir. 30 saniyeden sonra **bilinmiyor** yazar.
  Ölçüm dönünce yeni bir tahmin için 60 gerçek okuma daha gerekir.

## Donanım düzeneği

T3 Gemstone O1 Obsidian üzerindeki [HDC2010](https://docs.t3gemstone.org/tr/boards/o1/peripherals/i2c)
sensörü I²C ile bağlıdır. [Linux IIO okuyucusu](src/README.md) kartın yakın
çevresindeki sıcaklığı ve bağıl nemi saniyede bir okur. Sera koşulları sınanmadı.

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

# Etkileşimli gösterim
python3 -B takimlar/team1010/demo.py --canli
```

Ön kontrolde 10/10 okuma beklenir. Kimlik, ölçek veya zaman hatasında
canlı çalışmayı durdurun. Demo sırasında **HAZIR** göründükten sonra Enter'a
basın. 30 saniye sonra ölçüm ve üç mutlak hata açılır. İkinci Enter çıkış
yapar. [Prova çıktıları ve yerel oynatma](src/README.md).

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
  Düşük değer daha iyidir. P95 mutlak hatanın 95. yüzdeliğidir.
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

1. **SHT35, 1.920 pencere.** Aynı deneyin eğitimden ayrılmış son iki tam
   gününde +30 s MAE modelde **0,2232**, doğrusal trendde **0,5041**.
   Trende göre **%55,71** hata azalması yalnız [bu zamansal test](docs/test.json)
   için geçerli. Model P95'i 0,7788; yüksek değişimli 207 pencerede 2,4182.
2. **O1 CPU, 480 hazır örnek.** Takımın resmî betikle çevrimdışı tekrarında
   bu testin önceden seçilen alt kümesi **0,20018708983554218** MAE verdi.
   Yereldeki 14.400 tahminle bire bir eşleşti. Çıkarım ortalama 22,497 ms,
   P95 26,183 ms. FPS ölçülmedi. Edge AI paketi ve `/opt/t3-edgeai-env` yoktu;
   tam referans imaj eşdeğerliği doğrulanmadı. Bu, takımın kendi provasıdır.
3. **O1 HDC2010, ilk canlı prova.** 900/900 okuma, 10 geçerli pencere.
   +30 s MAE: **son değer 0,3183**, trend 0,3310, model 0,4275. Sensör
   çalışmaya devam etti. 10/10 pencere eğitim aralığı dışındaydı. Model
   her seferinde yüksek tahmin verdi. [Pencere sonuçları ve sınırlar](docs/o1-sonuclar.md).

## Demo videosu

Canlı gösterimin YouTube bağlantısı bekleniyor. [Tek çekim planı ve teslim adımları](docs/teslim.md).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Çalışma; nem tahmin modelini,
kartta saf Python çıkarımını, kontrollü maskelemeyi, kayıp izlemeyi
ve aynı geçmişe dayanan iki basit yöntemle karşılaştırmayı kapsar.

## Kullanılan yapay zekâ araçları

OpenCode içinde OpenAI GPT-6.3 Astra; kaynak inceleme, Python ve Bash
geliştirme, eğitim, test, yetkili O1 terminalinde ölçüm, sonuç doğrulama
ve Türkçe belgelerde kullanıldı. Beş alt ajan salt okunur inceleme yaptı.
Çıkarım sırasında asistan veya çevrimiçi hizmet gerekmez.

## Takım ve lisans

- **Takım:** Team1010, bireysel. **Takım Kaptanı / Üyeler:** tek katılımcı,
  GitHub fork hesabı `burak-dev-sys`. **Danışman:** yok.
- Katılımcı KYS takım ve başvuru bilgilerini güncellediğini bildirdi.
  Konu değişikliğinin resmî kabulü ve forum üyeliği doğrulanmadı.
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
