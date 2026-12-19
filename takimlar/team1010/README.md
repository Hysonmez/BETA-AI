# Kayıp Pencere

Team1010, son 60 saniyenin sıcaklık ve bağıl nem ölçümlerinden gelecek
30 saniyenin nem eğrisini hesaplar. **Yerel teslim adayı. Kart doğrulaması bekliyor.**

## Problem ve kullanım senaryosu

Bir sera sensörünün iletişimi kısa süre kesildiğinde grafikteki boşluk için
geçici bir tahmin gösterilir. Ölçüm geri geldiğinde tahmin onunla karşılaştırılır.
30 saniyeyi aşan boşlukta yeni ölçüme kadar durum **bilinmiyor** olur.
Sistem sulama, havalandırma veya başka bir kontrol kararı vermez.

Yerel hesap, bağlantı kaybolduğunda bulut ya da başka bilgisayar gerektirmez.
Deney verisi bir yetiştirme odasından gelir. Sera sahasında veya farklı bir
sensörde benzer başarım gösterildiğine ilişkin kanıt yoktur.

## Donanım düzeneği

Hedef: T3 Gemstone O1'in [yerleşik HDC2010 sıcaklık ve nem sensörü](https://docs.t3gemstone.org/tr/boards/o1/peripherals/i2c)
(I²C). Kartın yakın çevresini ölçer. [Salt okunur Linux IIO okuyucusu](src/README.md)
1 Hz hedefler. Kart adı, aygıta erişim, örnekleme aralıkları ve zaman damgaları
gerçek O1'de **DOĞRULANMADI**. Okuma hatasında canlı mod durur.

## Kurulum ve çalıştırma

Komutlar repo kökünden çalışır. Referans ortam: T3 Gemstone OS Minimal
v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0. Çıkarım için Python 3.10+
standart kütüphanesi ve Bash yeterli. Model depodadır. Jüri ortam kurulumunu
otomatik yapar; ek apt/pip paketi veya model indirmesi gerekmez. Ayrı bir
sanal ortamda kurulum kontrolü: `python3 -m pip install --no-index -r takimlar/team1010/requirements.txt`.
Paylaşımlı kartın imajını, overlay ayarlarını veya sistem paketlerini değiştirmeyin.

```bash
# 1. Windows, masaüstü: kaynak CSV İndirilenler'deyken yeniden eğit
py -B takimlar/team1010/egit.py --tam

# 2. Yetkili O1 referans ortamı: jüri değerlendirmesi
sudo python3 olcum/calistir.py --takim team1010

# 3. O1 terminali: ön veri hazır olduğunda Enter ile kontrollü kesinti
python3 -B takimlar/team1010/demo.py --canli
```

- Masaüstü eğitim ortamı ve özetler: [eğitim notu](training/README.md).
  Eğitim geçici bir dizine çıkar, paket modelini değiştirmez. Betiğin gösterdiği
  dizindeki `oynat.csv` ile Windows provası:
  `py -B takimlar/team1010/demo.py --dosya "oynat.csv" --hizli`
  (tırnak içine tam dosya yolunu yazın). Normal süre için `--hizli` seçeneğini
  kaldırın. `--yapay-test` yalnız işlev testi içindir. `--cikti` ile depo dışında
  yeni bir CSV seçilebilir. Canlı kaynak, dosya ve yapay test açıkça etiketlenir.
- Şablon: `python olcum/kontrol.py --takim team1010` (Windows'ta Git Bash
  `PATH` içinde olmalı). Birim testleri: `py -B -m unittest discover -s takimlar/team1010`.
  Temiz commit'ten paket kontrolü: `py -B takimlar/team1010/paket_kontrol.py`.
  Sonuncusu geçici bir ortam kurup yalnız depodaki jüri örneklerini kullanır.
  Python süreçlerinde ağ soketini engeller. Bu yerel kontrolden sonra O1'de
  resmî ağ yalıtımıyla ayrıca doğrulama gerekir.
- O1'de `sonuclar/` altındaki yeni tarihli dizinde `ozet.csv` durumunu,
  `team1010/durum.json`, `kurulum.log`, `calistirma.log`, `cikti/sonuc.json`
  ve `cikti/tahminler.csv` dosyalarını kontrol edin. `basarili` ve 480 örnek
  beklenir. Kart ölçümünü commit ve ortam bilgisiyle ayrıca kaydedin.

## Model

- **Mimari:** Her saniye için 96 küçük ağaçtan oluşan ayrı gradyan artırma
  modeli. Eğitimde mutlak hata kaybıyla `RH(t+h) − RH(t)` öğrenilir.
  Çıkışa son ölçüm eklenir. Her `h=1…30` aynı 60 × 2 girdiyi kullanır.
  20 özellik: seviye, fark, eğim ve yayılım. Model mutlak tarih, saat, bitki
  verisi veya başka sensör görmez. Eksik zamanlar doldurulmaz.
- **Model biçimi ve dosyası:** [nem.json](model/nem.json), 2.120.958 bayt.
  Ağaçlar, eğitim sınırları ve her ufkun deneysel aralık yarıçapı aynı dosyada.
  Demo ve jüri aynı `src.izleme.sabitle` işlevini çağırır. Tahmin ile
  etiket okuma ayrı süreçlerde gerçekleşir.
- **Görev türü:** Çok ufuklu regresyon. Ana ölçüt **+30 saniye MAE**,
  bağıl nem yüzde puanı. Düşük daha iyi. Ortalama mutlak sapma doğrudan
  sensör biriminde yorumlanır. P95 büyük hataları, 1–30 s ortalaması
  boşluğun tamamını gösterir.
- **Eğitim verisi:** [Pieters vd. (2020), Zenodo v1](https://doi.org/10.5281/zenodo.3897242),
  `processed-data.csv` (555.960.178 bayt, 1.185.366 satır). Sadece `temp`
  (°C), `rh` (%) ve sıralama için `time`. Hedef, aynı kaynağın gelecekteki
  gerçek okuması. Dosyadaki 1.185.365 aralığın tamamı 1 saniye; ters zaman,
  tekrar ve boşluk yok. Saatler satır sayacından türetilmiş, gerçek kayıt
  sürekliliği bu dosyadan bağımsız olarak sınanamaz.
- **Eğitim süreci:** Windows x64, Python 3.15.1, tek iş parçacığı ayarı,
  tohum 1010. İki tam eğitim ve doğrulama çalışması 44,74 ve 46,67 s.
  20–28 Aralık 2019 eğitim (142.764 pencere); 29 Aralık kalibrasyon (959);
  30–31 Aralık doğrulama (1.919). Bölümler arasında 90 s boşluk.
  [Protokol ve sürümler](training/README.md). Hazır model kullanılmadı.
- **Test verisi:** 1–2 Ocak 2020, 1.920 örtüşmeyen pencere. [Jüri alt kümesi](test-seti/README.md)
  her 360 saniyede bir, 480 örnek, 759.820 bayt CSV. `ornekler/` içinde
  girdi başına 60 satır `saniye,temp,rh`; ayrı `etiketler.csv` içinde
  `dosya_adi,deger`. Etiket son girdiden 30 s sonraki %RH.
- **Hızlandırıcıya derleme ve işlem dağılımı:** TIDL kullanılmadı. Özellikler,
  ağaçların tüm düğümleri, aralıklar ve karşılaştırma CPU üzerinde çalışır.
  Hızlandırıcıda çalışan katman yok. 1 Hz iş yükü için saf Python seçildi.
  Hedef kartta çevrimdışı çıkarım; masaüstü süreleri karta mal edilemez.

## Sonuçlar

**Masaüstü, yerel CPU.** `olcum/calistir.py` ile O1 sonucu, kart gecikmesi
ve FPS **DOĞRULANMADI**. Aşağıdaki tüm hata değerleri RH yüzde puanıdır.

- [İlk karar](docs/README.md): doğrulamada +30 MAE **0,2655**; en iyi basit
  doğrusal trend 0,5442; kazanç 0,2787 (%51,21). İki günde de daha düşük.
  Ridge 0,3571. 57.570 tahminde masaüstü ile hafif yol arasındaki azami
  fark 0. İkinci eğitim aynı model dosyasını üretti.
- `2e2527d` sürümünde dondurulan model ve seçimle tek **bağımsız test**:
  +30 MAE **0,2232**, P95 **0,7788**; trend 0,5041 / 1,6412. Kazanç
  0,2809 (%55,71). 1 Ocak ve 2 Ocak model MAE sırasıyla 0,2432 ve 0,2033.
  Yüksek değişimde 207 örnek, MAE 0,6733, P95 2,4182. En zayıf bölüm burası.
- `degerlendir.sh` ile yalnız **480 jüri örneği**: +30 MAE **0,2002**,
  P95 0,6564. Trend 0,4940. Bu alt kümede hata tam teste göre daha düşük.
- +10 / +20 / tüm 30 saniyenin MAE'si doğrulamada 0,0764 / 0,1628 / 0,1289;
  testte 0,0645 / 0,1365 / 0,1093. İki bölümde de en iyi basit ilk 4 s son
  ölçüm, 5–30 s trend. Model 30 ufkun her birinde ortalamada önde.
- Hedef %90 deneysel aralık: +30 s doğrulama kapsaması **%87,55**, test
  **%89,17**, ortalama genişlik 1,0805 puan. Tüm saniyeler tek tek sayıldığında
  %89,05 / %90,35 (genişlik 0,5515); eğrinin tamamı aynı anda aralıkta
  %66,81 / %69,69. Bir pencerenin tamamına %90 güvence verilemez.
- Geçersiz veya vazgeçilen pencere: doğrulama 0, test 0. Testte 79 eğitim
  sınırı, 31 aşırı değişim ve 417 HDC2010 tipik doğruluk bölgesi uyarısı;
  uyarılar örtüşebilir ve hepsi puana dahildir. Her saniyenin ayrıntıları:
  [doğrulama](docs/dogrulama.json) ve [bağımsız test](docs/test.json).

## Demo videosu

**Taslak.** Kayıt ve bağlantı yok. [Tek çekim anlatım planı](docs/teslim.md).
İlk teslimde uzak O1'in canlı çıktılarıyla kesintisiz ekran kaydı
[17 Aralık yanıtında](https://community.t3gemstone.org/t/1110/2) kabul edildi.
Bu bir kontrollü veri gizleme deneyidir. Final için takımın kendi düzeneği gerekir.
Gerçek YouTube bağlantısı önce bu bölüme eklenecek. Ardından fork'tan
`t3gemstone/challenge-01` ana deposuna PR açılacak
([organizatör açıklaması](https://community.t3gemstone.org/t/1101/2)).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Tek kişilik Team1010 problem tanımını,
sensör ve ufuk seçimini, basit kıyasları, kabul ölçütlerini ve kontrollü
deneyi belirledi. Uygulama, eğitim, ölçüm, dosya oynatma ve testler bu
çalışma için geliştirildi. Kart deneyi ve video bekliyor.

## Kullanılan yapay zekâ araçları

OpenCode içinde OpenAI GPT-6.3 Astra: resmî kaynakları ve kalibrasyon kodunu
inceleme, Python ve Bash kodu yazma, eğitim ve testleri çalıştırma, ölçümleri
yorumlama, Türkçe belgeler ve demo taslağı. Kartta yapay zekâ asistanı,
çevrimiçi hizmet veya dış işlem desteği kullanılmaz.

## Takım ve lisans

- **Takım:** Team1010. **Takım Kaptanı / Üyeler:** tek katılımcı;
  fork hesabı `burak-dev-sys`. **Danışman:** DOĞRULANMADI.
- Forum üyeliği, KYS proje başlığı ve varsa konu değişikliği onayı:
  **DOĞRULANMADI**. PR ve video taslak aşamasında.
- **Lisans:** Team1010 kodu ve çalışma dosyaları [MIT](LICENSE).
- **Üçüncü taraf veri:** Olivier Pieters, Tom De Swaef, Peter Lootens,
  Michiel Stock, Isabel Roldán-Ruiz ve Francis wyffels (2020),
  [Zenodo 3897242](https://zenodo.org/records/3897242),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Bu lisans
  [dönüştürülmüş jüri verisinde](test-seti/README.md) de korunur.
- **Kütüphaneler:** Python standart kütüphanesi (PSF); masaüstünde
  scikit-learn, SciPy, joblib ve threadpoolctl (BSD-3-Clause), narwhals (MIT),
  NumPy (BSD-3-Clause, dağıtımda ayrıca 0BSD, MIT, Zlib, CC0-1.0).
  [Sürümler](training/requirements.txt). Bu paketler model dosyasına gömülmez.
