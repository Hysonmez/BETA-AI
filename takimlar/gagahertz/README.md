# Gagahertz

T3 Gemstone O1 (TI AM67A) üzerinde, 5 saniyelik ses pencerelerinden **kuş türü tespiti**: Türkiye'de
yaygın 50 tür + "kuş yok" (`kus_yok`). Karta giden model küçük bir CNN'dir (öğrenci); 8-bit TIDL ile
C7x/MMA hızlandırıcısında çalışır. Google Perch v2 yalnız PC'de öğretmen olarak kullanılır.

## Problem ve kullanım senaryosu

Sahaya bırakılan bir cihazın mikrofondan gelen sesi buluta göndermeden işleyip hangi kuş türlerinin
öttüğünü raporlaması (biyoçeşitlilik izleme). Her 5 sn pencere için 51 sınıfın olasılıkları üretilir.
Jüri değerlendirmesi kayıtlı WAV test setiyle (`degerlendir.sh`), canlı çalışma mikrofonla
[src/canli.py](src/canli.py) üzerinden yapılır. Pil, muhafaza ve uzaktan iletişim bu teslimin kapsamı dışındadır.
Tür listesi GBIF Türkiye gözlem sayısına göre en yaygın türlerden seçildi ([ayrıntı](training/README.md#veri)).

**Neden uçta?** Hedef senaryo, internet ve şebeke elektriği olmayan bir sahada haftalarca dinlemedir. Ham sesi sürekli
buluta göndermek orada bant genişliği ve enerji açısından uygun değildir; kayda insan konuşması da girebileceği için
mahremiyet sorunu doğurur. Ses cihazda işlenirse dışarı çıkması gereken tek bilgi "zaman, tür, olasılık" satırıdır.
Küçük bir model ve 8-bit hızlandırıcı bu yüzden seçildi. Bu bir tasarım gerekçesidir: güç tüketimi ve uzun süreli
çalışma henüz ölçülmedi.

## Donanım düzeneği

T3 Gemstone O1 (AM67A: 4× Cortex-A53 1,4 GHz, 2× C7x/MMA, toplam 4 TOPS 8-bit, 4 GB RAM).
Log-mel CPU'da (numpy), CNN hızlandırıcıda (onnxruntime `TIDLExecutionProvider`). TIDL yoksa CPU'ya
düşülür ve bu yazılır. Kart üstü ölçüm 16 Aralık 2026'da yapıldı ([Sonuçlar](#sonuçlar)).

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.
Kartta ek Python paketi gerekmez (`requirements.txt` bilerek boş; numpy ve TIDL'li onnxruntime
referans imajda hazır). `kurulum.sh` `model/ogrenci-tidl.tar`'ı açar; `degerlendir.sh`
`src/degerlendir.py`'yi çalıştırır (internetsiz; 403 örnek kartta ~15 sn, yalnız CPU ile ~80 sn).

```bash
# Repo kök dizininden
python3 olcum/kontrol.py --takim gagahertz
sudo python3 olcum/calistir.py --takim gagahertz
```

### Eğitim (yalnız PC/GPU)

Bağımlılıklar [training/requirements.txt](training/requirements.txt) (jüri kurmaz). Veri indirme
[training/README.md](training/README.md#veri), TIDL derleme [training/tidl/README.md](training/tidl/README.md).

```bash
cd takimlar/gagahertz
uv venv --python 3.12 ~/.cache/gagahertz/venv-egitim
VIRTUAL_ENV=~/.cache/gagahertz/venv-egitim uv pip install -r training/requirements.txt
py=~/.cache/gagahertz/venv-egitim/bin/python
$py training/ogretmen/modeli_hazirla.py                 # Perch v2 (öğretmen)
$py training/ogrenci/pencere_cikar.py                   # pencereler + log-mel + öğretmen logitleri (~1,5 sa, CPU)
$py training/ogrenci/egit.py --kanallar 96,192,384,768 --tohum 2 \
    --cikti ~/.cache/gagahertz/veri/ogrenci/genis-t2     # ~14 dk, RTX 3070
$py training/ogrenci/disa_aktar.py ~/.cache/gagahertz/veri/ogrenci/genis-t2/en_iyi.pt   # model/ogrenci.onnx
$py training/ogretmen/degerlendir_perch.py --test-seti test-seti --cikti /tmp/perch  # öğretmen referansı
```

## Model

- **Öğrenci (karta giden):** 64 mel × 250 kare log-mel (32 kHz, 20 ms adım, 150 Hz–15 kHz; saf numpy,
  [src/onisleme.py](src/onisleme.py)) → küçük CNN: Conv+BN+ReLU gövde, derinlik bazlı ayrık
  evrişim blokları (artık bağlantılı), global ortalama havuzlama, Linear (51). 1,47 milyon parametre,
  459 M MAC/pencere, ONNX 5,87 MB ([model/](model/README.md)). Yalnız TIDL'in desteklediği katmanlar
  (Conv, Relu, Add, GlobalAveragePool, Flatten, Gemm); sabit giriş 1×1×64×250. Softmax CPU'da.
- **Öğretmen (yalnız PC):** Google Perch v2 CPU (EfficientNet-B3 tabanlı, 14 795 sınıf, Apache 2.0).
  [Model kartı](https://www.kaggle.com/models/google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1) · [Makale](https://arxiv.org/html/2508.04665)
- **Eğitim:** takım tarafından sıfırdan. 6.185 eğitim kaydından (Xeno-canto Türkiye + komşu ülkeler +
  Avrupa tamamlama, komşu ülke iNaturalist, kuş dışı sesler) 27.283 pencere; doğrulama 650 kayıt
  (3.282 pencere; kayıt bazında ayrık, aynı kaydeden eğitimde de olabilir). Kayıp = 0,5·CE(gerçek etiket) + 0,5·T²·KL(öğretmen ‖ öğrenci),
  T = 2; öğretmen hedefi softmax([Perch'ün 50 tür logiti, 0]/T). Artırım: mixup (güç alanında),
  zaman kaydırma, frekans eğimi (mikrofon farkı), SpecAugment. 40 dönem, AdamW, en iyi doğrulama
  AUC'si seçildi (test seti seçimde kullanılmadı). Ayrıntı: [training/README.md](training/README.md).
  Öğretmen hedefinde `kus_yok` logiti sabit 0'dır, çünkü Perch'te karşılığı yoktur ve sigmoid altında 0 = %50 olasılık
  demektir: hiçbir tür bu eşiği geçmiyorsa olasılık `kus_yok`'a kayar; T = 2 ise öğretmenin türler arası benzerlik
  bilgisini yumuşatarak öne çıkaran yaygın bir başlangıç değeridir. İkisi de ayrıca ayarlanmadı.
- **Başarım metriği:** makro ROC AUC (sınıf bazında bire-karşı-hepsi, ortalama; test setinde pozitifi
  olmayan sınıf atlanır). Eşikten bağımsızdır ve az örnekli sınıflara eşit ağırlık verir; izleme
  senaryosunda olasılık sıralaması önemlidir. Ek: top-1 doğruluk ve makro F1. Hepsi numpy
  ([src/metrikler.py](src/metrikler.py)).
- **Test verisi:** 403 adet 5 sn klip, 51 sınıf, iNaturalist Türkiye (330 kayıt, 141 gözlemci; hiçbiri
  eğitimde değil, gözlemcileri de eğitimden çıkarıldı). Biçim: `test-seti/girdi/*.wav` (32 kHz, mono,
  16-bit, 5 sn) + `etiketler.csv` (`dosya,sinif`) + `siniflar.txt`. Lisanslar ND hariç Creative Commons
  (çoğu CC-BY-NC). Ayrıntı ve seçim kuralları [test-seti/README.md](test-seti/README.md), atıflar
  [docs/veri-atiflari.csv](docs/veri-atiflari.csv).
- **Hızlandırıcı ve CPU:** log-mel + softmax CPU'da; CNN'in 49 düğümünün 49'u tek TIDL alt grafı olarak
  C7x/MMA'ya gider (8-bit, yalnız son katmanın çıkışı 16-bit; edgeai-tidl-tools 11_00_06_00, 102 kalibrasyon penceresi).
  Kartta pencere başına ortalama: log-mel 21,0 ms (CPU), CNN 4,3 ms (bunun 3,1 ms'si hızlandırıcı, 0,2 ms'si kopyalama). Hızlandırıcı/kopyalama süreleri `get_TI_benchmark_data()` ile `sonuc.json`'a yazılır
  (`hizlandirici_ort_ms`, `tidl_kopyalama_ort_ms`).

### Model kartı

Aşağıdaki test sayıları float ONNX modelinindir (PC, 403 klip; [docs/hata-analizi.md](docs/hata-analizi.md)).

- **Ne için:** Türkiye'de kaydedilmiş sesin 5 sn'lik penceresinde, listedeki 50 yaygın türden
  ([model/siniflar.txt](model/siniflar.txt)) baskın olanı ya da `kus_yok`'u bulmak.
- **Ne için değil:**
  - Gece kuşları: listedeki tek baykuş kukumavdır (*Athene noctua*); diğer baykuşlar ve çobanaldatanlar yoktur.
  - Nadir türler ve listede olmayan her tür: model bunları tanımaz, listedeki bir türe ya da `kus_yok`'a atar.
  - Aynı anda öten birden çok tür: olasılıklar 51 sınıfa paylaştırılır (softmax), pencere başına tek tür beklenir.
  - Uzman doğrulaması olmadan tür varlığı kanıtı ya da birey sayımı.
- **Bilinen zayıflıklar:**
  - *Az eğitim verili türler.* Eğitimde en az kaydı olan iki tür, *Spilopelia senegalensis* (15 kayıt) ve
    *Pycnonotus xanthopygos* (17), 10'ar test klibinin hiçbirinde ilk sırada bulunamadı.
  - *`kus_yok` güvenilir değil.* Test setinde duyarlılığı 0,40, kesinliği 0,31: 10 `kus_yok` klibinin 6'sına kuş dendi
    (yanlış alarm), 9 kuş klibine de `kus_yok` dendi. Bu sınıf çekirge, kurbağa, yarasa ve kara memelisi sesleriyle
    eğitildi; insan konuşması, rüzgâr ve trafik için ayrıca veri toplanmadı. Canlı demo denemesinde ise (PC; oda,
    rüzgâr ve trafik sesi) 0,5 eşiğiyle 532 kuşsuz pencerede yanlış tür tespiti 0'dır; gürültülü bir odada kartta yapılan
    uzun denemede ise pencerelerin %29'unda yanlış tür, neredeyse hep karatavuk, yazıldı ([Canlı demo](#canlı-demo)).
  - *Alan kayması.* Eğitim verisinin çoğu Xeno-canto, test ise çoğunlukla telefon kaydıdır: top-1 doğrulamada 0,814,
    testte 0,638.
  - *Düşük olasılıklı tahminler.* Olasılığı en az 0,5 olan 240 klipte (%60) top-1 0,838'dir; canlı demo bu yüzden
    0,5'in altına "belirsiz" der.
- **Kullanım koşulu:** Eğitim verisinin çoğu NC lisanslı olduğundan ağırlıklar yalnız ticari olmayan kullanım içindir.

## Sonuçlar

Aynı test setinde (403 klip, iNaturalist Türkiye). PC (Intel i7-11800H) 15 Aralık, kart 16 Aralık 2026.
**Değerlendirmede çalışan satır (c), kartın hızlandırıcısıdır.** Kart sayıları resmî `olcum/calistir.py` ile alındı;
(b)'nin kart gecikmesi `src/degerlendir.py --saglayici cpu` ile ölçüldü.

| Model | Çalıştığı yer | Makro ROC AUC | Top-1 | Makro F1 | Gecikme/pencere (PC) | Gecikme (kart) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| (a) Perch v2, TensorFlow (öğretmen) | PC CPU, 4 iş parçacığı | 0,985 | 0,759 | 0,755 | 423 ms | ölçülmedi |
| (b) Öğrenci, ONNX float | kart CPU'su ve PC CPU (skorlar aynı) | 0,968 | 0,638 | 0,636 | 15,6 ms (log-mel 10,7 + CNN 4,9) | 186,6 ms (log-mel 23,3 + CNN 163,0) |
| **(c) Öğrenci, TIDL 8-bit** | kart C7x/MMA ve PC'de TIDL emülasyonu (tahminler 403/403 aynı) | 0,968 | 0,613 | 0,610 | — (emülasyon hızı anlamsız) | **25,6 ms** (log-mel 21,0 + CNN 4,3) |

- Kartta hızlandırıcı CNN'i 163,0 ms'den 4,3 ms'ye indiriyor (~38 kat); toplam gecikme 186,6 ms'den 25,6 ms'ye (~7 kat,
  p95 27,2 ms, saniyede 39 pencere). Kalan sürenin çoğu CPU'daki log-mel'dir.
- 8-bit nicemleme AUC'yi değiştirmiyor (fark < 0,001); top-1 0,638'den 0,613'e iniyor (tahminlerin %95'i float ile
  aynı). QAT uygulanmadı.
- Öğretmenin skoru iyimser olabilir: Perch v2 iNaturalist verisiyle de eğitildi; 2024 ve öncesi
  test kayıtlarını görmüş olabilir. Öğrenci bu kayıtların hiçbirini görmedi.
- Öğrenci doğrulama bölmesinde (Xeno-canto, kayıt bazında ayrık) AUC 0,987, top-1 0,814;
  testte (telefon kayıtları, Türkiye) top-1 0,638: alan kayması belirgin. Doğrulama iyimserdir: kayıtların çoğunun
  kaydedeni eğitimde de var; farkın bir bölümü bundan gelebilir.
- Az klipli türlerde metrikler gürültülüdür (ör. *Motacilla alba* 1, *Anas platyrhynchos* 2 klip). *Spilopelia senegalensis*
  ve *Pycnonotus xanthopygos* 10'ar klibin hiçbirinde ilk sırada bulunamadı; eğitimde en az kaydı olan
  iki tür bunlardır (15 ve 17 kayıt). Tür bazında döküm: [docs/hata-analizi.md](docs/hata-analizi.md).
- Test seti 15 Aralık'ta temizlendi: iki algılayıcının konuşma bulduğu klipler ve aynı sesi farklı tür adıyla taşıyan
  kayıtlar çıkarıldı (427 → 403 klip). Kurallar model sonuçlarından bağımsızdır, ama skorları yükseltti: aynı
  8-bit model eski sette AUC 0,952, top-1 0,593 alıyordu.

### TIDL bulgusu

İlk derlemede (tüm ağ 8-bit) PC emülasyonu doğru (top-1 0,615), kart ise yanlış sonuç verdi: AUC 0,737, top-1 0,109
(16 Aralık 2026, `arm-tidl-j722s` 11.0.0-2). Nedeni adım adım ayrıştırıldı; korelasyonlar float CPU çıktısına göredir:

- **Ortam sağlam:** TI'ın RegNetX-200MF modeli aynı araçla derlenince kart ve emülasyon aynı sonucu verdi (ikisi de 0,987).
- **Bozulan yer son katman:** ara katmanlar çıkış yapılarak kartta ölçüldü; havuzlamaya kadar 0,98–0,997, son Linear'da
  (Gemm, 768→51) 0,13. Yerine eşdeğer 1×1 Conv konması düzeltmedi.
- **Çözüm:** yalnız bu katmanın çıkışı 16-bit (`derle.py --cikis16 logit`). Korelasyon 0,994; tüm ağ hızlandırıcıda kaldı,
  CNN süresi değişmedi (4,3 ms). Tüm ağı 16-bit yapmak da doğru (top-1 0,635), ama CNN 7,7 ms'ye çıkıyor.
- Son katmanın 8-bit'te kartta neden bozulduğu (TIDL yazılımının içi) bulunmadı. 11_00_07_00 ve 11_00_08_00 derlemeleri
  kartta yüklenmiyor. Derleme değişirse PC emülasyonu yetmez, kartta yeniden doğrulanmalıdır.

### Damıtmanın katkısı (alfa karşılaştırması)

Kayıp = alfa·CE(gerçek etiket) + (1−alfa)·T²·KL(öğretmen). Her ayar 3 tohumla (0, 1, 2) eğitildi, diğer ayarlar aynı;
değerler ortalama ± standart sapma, float model, PC. Ayar yalnız doğrulamaya göre seçildi; test yalnız raporlanır.

| Alfa | Doğrulama AUC | Doğrulama top-1 | Doğrulama F1 | Test AUC | Test top-1 | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,0 (yalnız gerçek etiket) | 0,978 ± 0,002 | 0,768 ± 0,008 | 0,744 ± 0,009 | 0,935 ± 0,003 | 0,542 ± 0,013 | 0,520 ± 0,005 |
| **0,5 (ikisi; seçilen)** | 0,984 ± 0,000 | 0,800 ± 0,006 | 0,782 ± 0,007 | 0,961 ± 0,001 | 0,636 ± 0,016 | 0,634 ± 0,014 |
| 0,0 (yalnız öğretmen) | 0,981 ± 0,001 | 0,699 ± 0,009 | 0,728 ± 0,011 | 0,965 ± 0,005 | 0,634 ± 0,004 | 0,642 ± 0,015 |

Öğretmen, yalnız etiketle eğitime göre test AUC'sini 0,935'ten 0,961'e çıkarıyor. Testte alfa 0,0 ile 0,5
arasındaki fark küçük (3 tohumun sapması düzeyinde); seçim doğrulamaya göre yapıldığından 0,5 korundu.
Tablo `training/ogrenci/karsilastir.py` ile üretilir.

### Model genişliği

Aynı ayarlarla (alfa 0,5, 3 tohum) kanal sayısı iki katına çıkarıldı. Doğrulamadaki üç ölçüde de daha iyi olduğu için
geniş model seçildi; karta giden, doğrulama AUC'si en yüksek tohumdur (2). Testteki fark küçüktür.

| Kanallar | Parametre | MAC | Doğrulama AUC | Doğrulama top-1 | Doğrulama F1 | Test AUC | Test top-1 | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48-96-192-384 | 387 bin | 118 M | 0,984 ± 0,000 | 0,800 ± 0,006 | 0,782 ± 0,007 | 0,961 ± 0,001 | 0,636 ± 0,016 | 0,634 ± 0,014 |
| **96-192-384-768 (seçilen)** | 1,47 M | 459 M | 0,986 ± 0,001 | 0,817 ± 0,005 | 0,800 ± 0,004 | 0,966 ± 0,002 | 0,639 ± 0,006 | 0,636 ± 0,001 |

Alfa karşılaştırması dar modelle (48-96-192-384) yapıldı.

## Canlı demo

```bash
arecord -l                                                  # mikrofonu bul
python3 src/canli.py --cihaz plughw:1,0 --tarayici 8000 \
    --gunluk tespitler.csv                                  # sayfa: http://localhost:8000
```

Son 5 sn her saniye yeniden sınıflanır. `--cihaz` için `arecord` (alsa-utils) gerekir; referans imajda yoktur.

**Kartta, karta takılı USB mikrofonla.** Referans imajda `arecord` yoktur ama GStreamer vardır; ses `--stdin` ile verilir.
Mikrofon (`/dev/snd`) ve TIDL root ister; kartta root kabuğunda (`sudo -s`, `source /opt/t3-edgeai-env`):

```bash
gst-launch-1.0 -q alsasrc device=plughw:1,0 ! audioconvert ! audioresample \
    ! audio/x-raw,format=S16LE,channels=1,rate=32000 ! fdsink fd=1 \
    | python3 src/canli.py --stdin --tarayici 8000 --gunluk /tmp/tespit.csv
```

`plughw:1,0`, `/proc/asound/cards`'taki kart numarasına göre değişir. Sayfayı PC'den görmek için kartın portu SSH ile
aktarılır (`ssh -L 8000:127.0.0.1:8000 gemstone@kart`, sonra PC'de http://localhost:8000); sayfa ağa açılmaz.

**Ses ağdan (`--stdin`).** Karta mikrofon takmadan, başka bir bilgisayarın mikrofonu kullanılabilir: ham akış (32 kHz,
mono, S16_LE) SSH ile karta gider, ön işleme ve çıkarım kartta yapılır, kartta `arecord` gerekmez. PC'de:

```bash
read -rs P      # karttaki sudo parolası (TIDL root ister); ekrana ve geçmişe yazılmaz
{ echo "$P"; arecord -q -t raw -f S16_LE -c 1 -r 32000; } | ssh gemstone@kart \
    "cd gagahertz/takimlar/gagahertz && sudo -S -p '' bash -c '. /opt/t3-edgeai-env; python3 src/canli.py --stdin'"
```

`gemstone@kart` yerine kartın kullanıcı adı ve adresi yazılır; `kurulum.sh` kartta bir kez çalıştırılmış olmalıdır. Sudo
parolasızsa `echo "$P"` çıkarılır. Root istenmezse `sudo` yerine `python3 src/canli.py --stdin --saglayici cpu` yeterlidir.

- **Yumuşatma** (`--yumusatma N`, varsayılan 1 = kapalı): karar, son N pencerenin olasılık ortalamasıyla verilir.
  Ortalama 0,5'in (`--esik`) altındaysa "belirsiz" yazılır. Sessiz pencere ortalamaya girmez ve geçmişi siler.
- **Günlük** (`--gunluk DOSYA`): eşiği geçen her pencere CSV'ye `zaman,sinif,olasilik` satırı olarak eklenir; sessiz,
  belirsiz ve `kus_yok` sonuçları yazılmaz.
- `canli.py` **ham sesi hiçbir yere yazmaz**; ses yalnız bellekte tutulur.

**Deneme (15 Aralık 2026, PC, CPU, dahili mikrofon):** hiçbir sette olmayan 3 kayıt hoparlörden 3'er kez çalındı.
Her çalış, yalnız bu karşılaştırma için mikrofondan dosyaya alındı ve aynı kayıt (16 pencere, 1 sn adım, eşik 0,5) iki
ayara da verildi. Olasılık 3 çalışın aralığı, pencere sayısı çalış başınadır:

| Tür | Yumuşatma | Bulunduğu çalış | En yüksek olasılık | Eşiği geçen pencere |
| --- | --- | ---: | ---: | ---: |
| Bülbül | 1 (kapalı) | 3/3 | %65–73 | 3, 4, 3 |
| Bülbül | 3 | 3/3 | %55–61 | 2, 3, 3 |
| Karatavuk | 1 (kapalı) | 3/3 | %92–96 | 6, 6, 6 |
| Karatavuk | 3 | 3/3 | %88–92 | 6, 6, 6 |
| Saksağan | 1 ve 3 | 0/3 ("belirsiz") | eşiğin altında | 0, 0, 0 |

Yanlış tür tespiti iki ayarda da olmadı; yumuşatma ilk tespiti 0–1 sn geciktirdi.

**Kuşsuz ses denemesi (aynı düzenek):** 3 dk oda sesi ile hoparlörden çalınan 3'er dk rüzgâr ve trafik (motor, tren) sesi
mikrofondan alındı ([ESC-50](https://github.com/karolpiczak/ESC-50) klipleri; CC BY-NC, repoda yok). Toplam 532 pencerede
eşiği geçen yanlış tür tespiti yumuşatma 1 ile de 3 ile de 0'dır. Yumuşatmanın ölçülebilir bir kazancı olmadığından
varsayılan 1'dir (kapalı). Deneme kısadır ve gerçek saha kaydı içermez; test setindeki böcek ve memeli seslerinde model
10 klibin 6'sında ilk sıraya bir kuş koyuyor ([Model kartı](#model-kartı)).

**Kartta deneme (16 Aralık 2026):** aynı 3 kayıt PC hoparlöründen birer kez çalındı; ses PC'nin mikrofonundan ağ üzerinden
karta geldi. Log-mel, TIDL'li CNN ve karar kartta çalıştı: pencere başına 25–30 ms (adım 1 sn, eşik 0,5, yumuşatma kapalı).

| Tür | Kartın kararı | İlk tespit | En yüksek olasılık | Eşiği geçen pencere |
| --- | --- | ---: | ---: | ---: |
| Karatavuk | Karatavuk | ~2 sn | %99 | 7 |
| Bülbül | Bülbül | ~5 sn | %73 | 3 |
| Saksağan | bulunamadı ("belirsiz") | — | eşiğin altında | 0 |

1 dk 15 sn boyunca yanlış tür tespiti olmadı. Tek tekrardır: hattın kartta çalıştığını gösterir, doğruluk ölçümü değildir.
Bu denemede ses karta geçici bir ara betikle verildi; `--stdin` sonradan eklendi ve kartta dosyadan akıtılan sesle denendi.

**Kartta deneme, karta takılı mikrofon (19 Aralık 2026):** karta USB ses kartı (C-Media) ve mikrofon takıldı; ses yukarıdaki
GStreamer komutuyla alındı. Log-mel, TIDL'li CNN ve karar kartta çalıştı, sonuç PC'den web sayfasında izlendi. Modelin
50 türünden 8'i, test setindeki duyarlılığa göre kolay ve zor türler karışık olacak şekilde önceden seçildi. Her türün
YouTube kaydı hoparlörden 20–45 sn çalındı, aralarda ~10–20 sn sessizlik bırakıldı. Ayarlar: adım 1 sn, eşik 0,5,
yumuşatma kapalı. Sayımlar kartın her pencere için verdiği sonuçtan yapıldı: web sayfasının `/durum` yanıtı saniyede iki
kez okundu, böylece "kuş yok" ve eşiğin altında kalan pencereler de sayıldı. Bir türün bölümü, ses seviyesinin sessizlik
sınırını (−60 dBFS) aştığı tüm pencerelerdir; sesin başladığı ve bittiği geçiş pencereleri de buna dahildir.

| Çalınan tür | Kaynak (YouTube) | Pencere | İlk sırada doğru tür | Doğru tür, eşik ≥ 0,5 | Yanlış tür, eşik ≥ 0,5 | En yüksek olasılık | Test seti duyarlılığı |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| İbibik | [Mehmet ÜNLÜ](https://www.youtube.com/watch?v=XY9ceVllE1M) | 45 | 40 | 38 | 0 | %99,7 | 0,60 |
| Saka | [Petrushevski YT](https://www.youtube.com/watch?v=HbrL3Sokv70) | 45 | 43 | 40 | 0 | %95,4 | 0,90 |
| Öter ardıç | [My Birding Year](https://www.youtube.com/watch?v=i4zZNlIQEb0) | 43 | 27 | 16 | 0 | %95,2 | 0,88 |
| Arıkuşu | [Animal Sounds](https://www.youtube.com/watch?v=0SSN_HZXzRg) | 39 | 37 | 36 | 0 | %99,8 | 0,70 |
| Çitkuşu | [My Birding Year](https://www.youtube.com/watch?v=3qpcZkjtFLs) | 24 | 13 | 6 | 0 | %85,9 | 0,80 |
| Alakarga | [Birdfun](https://www.youtube.com/watch?v=bOy5LJsW1qc) | 45 | 21 | 9 | 0 | %85,5 | 0,40 |
| Karabaş ötleğen | [Sounds Majestic](https://www.youtube.com/watch?v=GKPhFPTyxpI) | 33 | 29 | 22 | 0 | %95,4 | 0,25 |
| Mavi baştankara | [My Birding Year](https://www.youtube.com/watch?v=xst-N2ooKAw) | 28 | 24 | 20 | 0 | %99,2 | 0,50 |
| **Toplam** | | **302** | **234 (%77)** | **187 (%62)** | **0** | | |

- **Sonuç:** sekiz türün sekizi bulundu ve eşiği geçen hiçbir pencerede yanlış tür yazılmadı. Model emin olmadığında
  "belirsiz" ya da "kuş yok" dedi. Öter ardıç kaydının iki kısa bölümünde ilk sırada Büyük baştankara ya da Tarla kirazkuşu,
  Alakarga'da ise Kukumav ya da Kızılgerdan vardı, ama olasılıklar %50'nin altında kaldı. Çitkuşu kaydı kısıktı
  (−38…−59 dBFS) ve ötüşler arasında boşluklar vardı; bu pencerelerin çoğunda karar "kuş yok"tu.
- **Hız:** 302 pencerenin hepsinde TIDL kullanıldı. Pencere başına ortalama 28,7 ms, p95 41 ms (log-mel + CNN).
- **Sessizlik:** bölümler arasındaki 160 pencerenin hepsi −60 dBFS'in altında kaldı ve "sessiz" sayıldı; bu pencerelerde
  modelin kararı gösterilmez. Bu yüzden bu deneme, kuşsuz gürültüde yanlış tespit olup olmadığını ölçmez. Onun için aşağıdaki
  uzun kuşsuz oda denemesine bakın.
- **Test seti duyarlılığı ile fark:** sütundaki sayılar, o türün test setindeki kliplerinin yüzde kaçında modelin doğru türü
  ilk sıraya koyduğunu gösterir ([docs/hata-analizi.md](docs/hata-analizi.md)). Karabaş ötleğen ve Mavi baştankara bu
  denemede test setindekinden belirgin biçimde iyi çıktı. Olası açıklama, YouTube kayıtlarının test setindeki iNaturalist
  saha kayıtlarından daha temiz ve tek türlü olmasıdır.
- **Sınırlar:** tek tekrardır ve ses hoparlörden mikrofona verildi. Alakarga dışındaki YouTube kayıtlarının modelin
  eğitim setinde, hiçbirinin de öğretmen modelin (Perch 2.0) eğitim verisinde olup olmadığı doğrulanamadı; bu kanallardaki kayıtlar Xeno-canto'dan alınmış
  olabilir. Saka videosu büyük olasılıkla kafes kuşu eğitim kaydıdır. Videolar bölümlerin süresi boyunca çalındı, yalnız
  kuş sesi olan kısımlar seçilmedi. Bu yüzden deneme, hattın karta takılı mikrofonla gerçek zamanlı ve kararlı çalıştığını
  gösterir; saha doğruluğu ölçümü değildir.
- **Kayıt kaynağı denetimi:** Alakarga videosunun açıklaması kaynak olarak Xeno-canto XC281706 ve XC281707'yi (Peter Boesman)
  gösteriyor; ikisi de eğitim, doğrulama ve test listelerimizde yok. Diğer yedi videonun sayfasında kayıt numarası bulunamadı.
- **Aynı gün yapılan diğer denemeler:** kaynakları not edilmeden telefondan çalınan 5 türün (Kukumav, Kamışbülbülü, Büyük
  baştankara, Kızılgerdan, İspinoz) beşi de bulundu. Eşiği geçen 115 pencerenin 111'i doğru türdü; tek karışma, kukumav
  sırasında 4 pencerede verilen Kamışbülbülü kararıydı.

**Kartta uzun deneme, kuşsuz oda (16 Aralık 2026):** aynı düzenek (`--stdin`, web sayfası) ~20 dk açık kaldı. Oda öncekinden
gürültülüydü (pencere ortalaması −27 dBFS). Kuş sesi çalınmayan 1218 pencerenin 353'ünde (%29) eşik 0,5 aşıldı ve yanlış tür
yazıldı: 351 karatavuk, 2 angıt. Yukarıdaki kısa denemelerin sıfır yanlışı bu yüzden genellenemez. Arada çalınan karatavuk
kaydı %99 ile bulundu. Eşiğin etkisi, aynı günlükten:

| Eşik (`--esik`) | Yanlış tespit (1218 pencere) | Çalınan karatavuğu bulan pencere |
| ---: | ---: | ---: |
| 0,5 (varsayılan) | 353 (%29) | 8 |
| 0,7 | 82 (%7) | 7 |
| 0,8 | 20 (%2) | 4 |
| 0,9 | 5 (<%1) | 2 |

Gürültülü ortamda `--esik 0.8` önerilir; bedeli zayıf seslerin kaçmasıdır (yukarıdaki bülbül %73'te kalmıştı). Eşik tek bir
odanın sesinden seçildi, başka ortamda ayrıca denenmelidir. 0,7–0,9 satırları günlükteki tam sayıya yuvarlanmış
olasılıklardan sayıldı; ses kaydedilmediği için odanın içeriği sonradan denetlenemez. Test seti metrikleri eşik kullanmaz, etkilenmez.

## Demo videosu

Video, karta takılı USB ses kartı ve mikrofonla canlı çalışmayı gösterir: ses GStreamer ile alınıp `canli.py --stdin`'e
verilir, log-mel CPU'da, CNN TIDL ile hızlandırıcıda çalışır. Sonuç, PC tarayıcısında SSH tüneli üzerinden izlenir; video
tek çekimdir, kurgu yoktur.

**Video:** https://youtu.be/LtF4SC2uMnA

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

- Türkiye için açık lisanslı ses veri seti derlemesi (Xeno-canto + iNaturalist + GBIF; atıflı, test
  kaydedenleri eğitimden ayrık) ve iNaturalist Türkiye'den sızıntısız test seti.
- Perch v2'den küçük, TIDL uyumlu bir CNN'e bilgi damıtma; tamamen hızlandırıcıya inen 8-bit model ve kartta
  yanlış sonuç veren son katmanın bulunup düzeltilmesi ([TIDL bulgusu](#tidl-bulgusu)).
- Kartta ek paket gerektirmeyen saf numpy ön işleme ve metrikler; eğitimle birebir aynı kod.
- Canlı çalışma: mikrofondan 5 sn'lik kayan pencereyle tahmin, isteğe bağlı zamansal yumuşatma, terminal ve yerel web sayfası,
  ham ses yazmayan tespit günlüğü ([src/canli.py](src/canli.py)). PC'de ve
  kartta denendi; kartta hem PC mikrofonundan ağ üzerinden gelen sesle hem karta takılı USB mikrofonla.
- Hata analizi: tür bazında duyarlılık ve kesinlik, en sık karışan çiftler, olasılık eşiğinin etkisi
  ([docs/hata-analizi.md](docs/hata-analizi.md)).

**Hazır çözümlerden farkı.** BirdNET gibi genel modeller geniş bir tür listesiyle hazır gelir ve olduğu gibi kullanılır.
Buradaki öğrenci ise takımca eğitildi: Perch v2'nin bilgisi Türkiye'de yaygın 50 türe damıtıldı ve mimari,
tüm katmanları hızlandırıcıya inecek kadar küçük ve sade tutuldu. Karşılığında tür listesi dardır. BirdNET ile
karşılaştırma yapılmadı; daha doğru olduğu iddia edilmez. Veri seçiminden TIDL derlemesine kadar bütün hat repodadır ve
tür listesi değiştirilerek başka bir bölge için yeniden üretilebilir.

### Başka bölge için

Yeniden üretim tek komut değildir ve başka bir bölgeyle denenmedi. Betikler `training/veri/` altındaki listeleri,
`docs/veri-atiflari.csv`'yi, `test-seti/`'ni ve `model/`'i yeniden yazar; repo kopyasında çalışın. Önce elle değiştirilecekler:

- `training/veri/xc_indir.py`: `ULKELER` (Xeno-canto ülkeleri), `komut_sec` içindeki `ULKELER['TR']`,
  `tr_yayginlik` içindeki `"country": "TR"` (GBIF yaygınlık sırası) ve `avrupa_sorgusu` içindeki `area:europe` (tamamlama).
- `training/veri/inat_indir.py`: `KUMELER` (test ve kuş dışı için `TR`; eğitim için komşu ülkeler).
- Tür sayısı 50'den farklıysa 51 sınıf sabiti: `training/ogrenci/` altında `egit.py`, `disa_aktar.py`, `karsilastir.py`.
- `docs/tur-adlari.csv`: canlı demodaki Türkçe adlar (ad yoksa bilimsel ad gösterilir).

Tür listesi elle yazılmaz: `sec`, bölgedeki GBIF gözlem sayısına ve yeterli iNaturalist test kaydına göre seçer
(`--tur-sayisi`, `--yaygin-ilk`, `--en-az-test`). Seçilen her türün Perch v2'nin sınıf listesinde aynı bilimsel adla
bulunması gerekir. Eğitim ortamı, `ffmpeg` ve Docker gerekir.

```bash
cd takimlar/gagahertz
export XC_API_KEY=...                                        # xeno-canto.org/account; dosyaya yazmayın
export GAGAHERTZ_VERI=~/.cache/gagahertz/veri-yeni           # eski bölgenin önbelleği kullanılmasın
py=~/.cache/gagahertz/venv-egitim/bin/python

# 1. Veri: kayıt bilgileri, tür seçimi, indirme, bölme
$py training/veri/inat_indir.py meta                         # test kayıtları (önce bu)
$py training/veri/inat_indir.py --kume egitim meta
$py training/veri/inat_indir.py --kume kusdisi meta
$py training/veri/xc_indir.py meta
$py training/veri/xc_indir.py sec --tur-sayisi 50            # turler.csv, kayitlar.csv
$py training/veri/xc_indir.py indir                          # "sunucuda yok" derse sec ve indir yinelenir
$py training/veri/inat_indir.py indir
$py training/veri/inat_indir.py --kume egitim indir
$py training/veri/inat_indir.py --kume kusdisi indir
$py training/veri/bol.py                                     # bolme.csv

# 2. Öğretmen ve test seti (siniflar.txt burada yazılır)
$py training/ogretmen/modeli_hazirla.py
$py training/veri/test_seti_yap.py skorla
$py training/veri/test_seti_yap.py yaz                       # konuşma kontrolü: training/README.md

# 3. Öğrenci
$py training/ogrenci/pencere_cikar.py
$py training/ogrenci/egit.py --kanallar 96,192,384,768 --cikti $GAGAHERTZ_VERI/ogrenci/deney
$py training/ogrenci/disa_aktar.py $GAGAHERTZ_VERI/ogrenci/deney/en_iyi.pt

# 4. TIDL 8-bit derleme (x86, Docker)
docker build --build-arg REL=11_00_06_00 -t gagahertz-tidl:11_00_06_00 training/tidl
$py training/tidl/derle.py kalibrasyon --veri $GAGAHERTZ_VERI/ogrenci
docker run --rm -u $(id -u):$(id -g) -v $PWD:/is -v $GAGAHERTZ_VERI/ogrenci:/veri \
    gagahertz-tidl:11_00_06_00 python3 training/tidl/derle.py derle --kalibrasyon /veri/kalibrasyon.npy

# 5. Değerlendirme: (a) Perch, (b) öğrenci CPU, (c) TIDL emülasyonu
$py training/sonuclari_hesapla.py
```

## Kullanılan yapay zekâ araçları

OpenAI Codex ilk prototipin kaynak kodu, Dockerfile ve Türkçe kullanım belgelerinin hazırlanmasında ve denenmesinde kullanıldı. Claude Code (Anthropic) öğretmen–öğrenci yapısına geçişte kodun yeniden düzenlenmesi, betiklerin yazılması ve denenmesinde kullanıldı. Claude (claude.ai) proje planlamasında, veri kaynağı araştırmasında ve değerlendirme yönteminin tasarımında kullanıldı; çıktılar takımca gözden geçirildi.

## Takım ve lisans

- **Takım:** Gagahertz. Kaptan [`kumihoi`](https://github.com/kumihoi); üyeler [`cengizhankenan`](https://github.com/cengizhankenan), [`esat113`](https://github.com/esat113) ve [`hayrilatif`](https://github.com/hayrilatif).
- **Takım kodu:** [MIT](LICENSE).
- **Perch v2 ve TensorFlow (yalnız eğitimde, karta gitmez):** Apache 2.0. [Model lisansı](training/ogretmen/LICENSE-Perch) · [TensorFlow](https://github.com/tensorflow/tensorflow)
- **NumPy, SciPy ve SoundFile:** BSD 3-Clause. SoundFile'ın paketlediği libsndfile LGPL 2.1 veya sonraki sürümler. [NumPy](https://github.com/numpy/numpy) · [SciPy](https://github.com/scipy/scipy) · [SoundFile](https://github.com/bastibe/python-soundfile) · [libsndfile](https://github.com/libsndfile/libsndfile)
- **PyTorch (yalnız eğitim):** BSD 3-Clause. **ONNX, onnxruntime:** Apache 2.0 / MIT.
- **TI edgeai-tidl-tools (yalnız PC derleme, repoya girmez):** TI Text File License / BSD 3-Clause.
- **Ses verisi:** her kaydın kendi Creative Commons lisansı (CC0, CC-BY, CC-BY-SA, CC-BY-NC, CC-BY-NC-SA;
  ND yok). Eğitim verisinin çoğu NC olduğundan öğrenci ağırlıkları ticari olmayan kullanım içindir.
  [Atıflar](docs/veri-atiflari.csv) · [Test seti kaynakları](test-seti/kaynaklar.csv)
