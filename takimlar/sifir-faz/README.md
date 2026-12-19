# Sıfır Faz: Yapay Zekâ Destekli Akustik Tıklatma Testi

Bir vurucu kompozit panele hafifçe vurur. Panele temas eden bir piezo sensör titreşimi algılar ve sinyal USB ses kartıyla karta aktarılır. T3 Gemstone O1 üzerindeki küçük bir CNN
sesi **sağlam / delaminasyon / darbe hasarı** olarak sınıflandırır. Sonuçlar 6 × 6 canlı bir hasar haritasında birikir.
Çıkarımın tamamı kartta yapılır, internet gerekmez.

> ⚠️ **Teslimden önce:** `model/` ve `test-seti/` şu an **sentetik** verilerle doludur. Bu veriler yalnızca boru hattını ve
> 8 Aralık'taki TIDL derleme denemesini test etmek içindir (bkz. `model/SENTETIK.txt`, `test-seti/SENTETIK.txt`).
> Sentetik veride çıkan F1 = 1.0 hiçbir şey kanıtlamaz. Gerçek kayıtlarla eğitip test setini yeniden kurun;
> `SENTETIK.txt` dosyaları teslimde bulunmamalı. Bu dosya varken `sonuc.json` dosyasına bir `uyari` alanı eklenir.

## Problem ve kullanım senaryosu

Kompozit parçalardaki (ör. İHA gövdesi, kanat) delaminasyon ve darbe hasarı gözle görülmez. Bakımda parçaya hafifçe vurup
sesini dinlemek yaygın bir yöntemdir, ancak kişiye bağlıdır ve kayda geçmez. Bu proje yöntemi otomatikleştirir. Veri,
bir piezo sensörden gelen birkaç yüz milisaniyelik titreşimdir. Bunu bulutta işlemek gereksizdir ve sahada internet
olmayabilir. Çıkarım tamamen kartta yapıldığı için sistem çevrimdışı ve düşük gecikmeyle çalışır.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

```sh
# Kurulum
sudo apt install -y alsa-utils=1.2.6-1ubuntu1
pip install -r requirements.txt

# Değerlendirme (repo kök dizininden)
sudo python3 olcum/calistir.py --takim sifir-faz
# ya da bu klasörden
./degerlendir.sh          # test-seti/ -> sonuc.json
```

Uygulama kurulumdan sonra internet gerektirmez.

```sh
./degerlendir.sh          # test-seti/ -> sonuc.json
python3 calistir.py       # aynısı
```

`sonuc.json` şu alanları içerir: `metrik` ("makro F1"), `deger`, `hasar_recall`, sınıf F1'leri, karışıklık matrisi,
`gecikme_ms` (ön işleme + model), `fps`, `hucre_harita_dogrulugu` (3 vuruşun çoğunluk oyu) ve `hizlandirici` (TIDL/CPU).
Değerlendirme için numpy ve onnxruntime dışında paket gerekmez.

## Uçtan uca iş akışı

| # | Adım | Komut | Nerede |
|---|---|---|---|
| 0 | Kapı 1: sinyal kontrolü (sağlam ve hasarlı hücrede birkaç vuruş) | `python3 src/sinyal_kontrol.py --vurucu /dev/ttyACM0 --vurus 5` | Kart |
| 1 | Arka plan gürültüsü kaydı (veri artırma için) | `python3 src/kayit.py --gurultu 60` | Kart |
| 2 | Panel kaydı (36 hücre × 20 vuruş) | `python3 src/kayit.py --panel 3 --vurucu /dev/ttyACM0 --kosul gun2_gurultu_acik` | Kart |
| 3 | Hasar haritası CSV'si | `veri/hasar_haritalari/panel3.csv` dosyasını elle doldurun | — |
| 4 | Etiketleme, istatistik, test seti | `python egitim/etiketle.py --test-panel 6` | PC |
| 5 | CNN eğitimi | `python egitim/egit.py --dogrulama-panel 5 --test-panel 6` | PC / Colab |
| 6 | Karşılaştırma modeli (baseline) | `python egitim/baseline.py --dogrulama-panel 5 --test-panel 6` | PC |
| 7 | int8 TIDL derlemesi + katman raporu | `python egitim/tidl_derle.py` | x86 Linux + edgeai-tidl-tools 11.0 |
| 8 | `model/` klasörünü karta kopyalayın, değerlendirin | `./degerlendir.sh` | Kart |
| 9 | Canlı demo | `python3 src/canli.py --vurucu /dev/ttyACM0 --cihaz plughw:1,0 --satirlar 0-2` | Kart |

Sensör olmadan prova yapmak için: `python3 src/canli.py --klasor test-seti --gercek-harita test-seti/hasar_haritasi.csv`

### Veri düzeni

```
veri/                                   (git dışı; büyük)
├── hasar_haritalari/panel{N}.csv       6 satır × 6 sütun: S sağlam, D delaminasyon, B darbe, ? belirsiz
├── kayitlar/panel{N}/p{N}_{satır}{sütun}_{vuruş}.wav     16 kHz mono 16-bit, vuruş anından 2 ms önce başlar
├── gurultu/*.wav                       sınıf ortamı gürültüsü
├── kayit_gunlugu.csv                   her kaydın tarihi, koşulu, tepe seviyesi
├── etiketler.csv                       etiketle.py çıktısı
└── istatistik.md                       panel × sınıf dağılımı (aşağıya kopyalanır)
```

Hasar sınırına denk gelen `?` hücreler eğitimden otomatik çıkarılır. `kayit.py` kırpılmış (tepe > 0,99) ya da
vuruş algılanamayan kayıtları kaydetmez.

## Klasör düzeni

| Yol | İçerik |
|---|---|
| `degerlendir.py`, `degerlendir.sh`, `calistir.py` | `test-seti/` → `sonuc.json` |
| `src/onisleme.py` | Vuruş algılama (enerji eşiği, 4 ms çerçeve), tepe normalizasyonu, 64 × 32 log-mel; yalnızca NumPy |
| `src/cikarim.py` | `model/tidl/` ve TIDLExecutionProvider varsa hızlandırıcıda, yoksa CPU'da çalışır |
| `src/model.py` | TapCNN: 4 × (Conv3×3 → BN → ReLU → MaxPool), 16-32-64-64 kanal, GAP → FC(3); 60.771 parametre |
| `src/harita.py` | Hücre kararı (çoğunluk oyu; eşitlikte hasar lehine) ve harita doğruluğu |
| `src/canli.py` | OpenCV ile canlı hasar haritası, spektrogram, olasılıklar, gecikme; bitince gerçek haritayla yan yana |
| `src/kayit.py` | Veri toplama aracı |
| `src/ses.py` | Piezo → USB ses kartı akışı `arecord` ile (ses kütüphanesi gerekmez) + klasörden oynatma |
| `src/sinyal_kontrol.py` | Tepe, kırpılma, SNR, sönüm süresi, baskın frekans; dalga formu + spektrogram görseli |
| `src/vurucu.py`, `arduino/vurucu/vurucu.ino` | Seri porttan tetik; solenoid (MOSFET) veya servo |
| `src/veri.py`, `src/metrik.py` | WAV/CSV okuma-yazma, metrikler |
| `src/sentetik.py` | Sentetik panel üreteci (yalnızca test amaçlı) |
| `egitim/` | `etiketle.py`, `egit.py`, `baseline.py`, `tidl_derle.py`, `requirements.txt` |
| `model/` | `tapcnn.onnx`, `normalizasyon.json`, `kalibrasyon.npy`, `tidl/` (derleme çıktısı), raporlar |
| `test-seti/` | Test panelinin WAV kayıtları, `etiketler.csv`, `hasar_haritasi.csv` |
| `mekanik/` | Tıklatma kafasının OpenSCAD modeli, STL'ler, önizlemeler, kabul kontrolleri |

## Model

- **Girdi:** Vuruş anından itibaren 0,5 s ses → tepe değere göre normalizasyon → 64 mel × 32 çerçeve log-mel spektrogram
  (FFT 512, adım 250) → eğitim setinin ortalama/std'si ile standardizasyon.
- **Bölme panel bazındadır:** 4 panel eğitim, 1 panel doğrulama, 1 panel test. Böylece model paneli değil hasarı öğrenir.
- **Veri artırma:** ±%10 ses seviyesi, ±3 ms zaman kaydırma, `veri/gurultu/` kayıtlarından (yoksa beyaz gürültüden)
  10–35 dB SNR'de gürültü ekleme, spektrogramda frekans ve zaman maskeleme.
- **Eğitim:** Sınıf frekansına göre ağırlıklı çapraz entropi, AdamW, kosinüs öğrenme hızı. Doğrulama panelindeki
  makro F1 ile erken durdurma uygulanır (sabır 12 epoch). CPU'da birkaç dakika sürer.
- **Karta taşıma:** ONNX (opset 11) → ~200 sınıf dengeli kalibrasyon örneğiyle int8 TIDL derlemesi
  (`tensor_bits=8`, `accuracy_level=1`) → kartta onnxruntime + TIDLExecutionProvider. Float ve int8 test metrikleri
  `model/nicemleme_raporu.json` dosyasına yazılır.
- **Baseline:** Sönüm süresi, baskın frekans, spektral merkez/genişlik/rolloff, ilk 20 ms enerji oranı, sıfır geçiş
  oranı ve 8 bant enerjisi ile 300 ağaçlı Random Forest (`model/baseline_raporu.json`).

## Hızlandırıcı / CPU ayrımı

| Aşama | Nerede |
|---|---|
| Ses yakalama, vuruş algılama, log-mel, standardizasyon | CPU (ARM) |
| CNN'in tüm katmanları (Conv, BatchNorm*, ReLU, MaxPool, GlobalAvgPool, Flatten, Gemm) | Hızlandırıcı (TIDL) |
| Softmax, hücre kararı, harita, arayüz | CPU (ARM) |

\* BatchNorm, dışa aktarımda Conv katmanına katlanır. Katman katman doğrulama derleme sonrası `model/katman_raporu.md`
dosyasında yer alır. *(TIDL derlemesi çalıştırılınca bu tablo o rapora göre güncellenecek.)*

## Veri seti

*Gerçek kayıtlar tamamlanınca `veri/istatistik.md` buraya kopyalanacak.*

- **Kaynak:** Takımın ürettiği 6 adet 20 × 20 cm, 6–8 katlı cam elyaf/epoksi panel. Delaminasyon, laminasyon sırasında
  katmanlar arasına konan 1/2/3/5 cm teflon bantla; darbe hasarı ise kılavuz borudan bırakılan ağırlıkla oluşturuldu.
- **Etiketleme:** Hasarın yeri ve tipi üretim sırasında bilindiği için etiketler hasar haritası CSV'sinden otomatik
  eşleşir. Sınır hücreleri "belirsiz" sayılır ve eğitimden çıkarılır.
- **Kayıt koşulları:** Farklı günler, sınıf gürültüsü açık/kapalı, panel masada/askıda, piezo–vuruş noktası mesafesi ±0,5 cm
  (`veri/kayit_gunlugu.csv`).
- **Kişisel veri:** Yalnızca panel titreşimi kaydedildi. Piezo temas sensörü havadaki sesi (konuşma dahil) çok zayıf
  alır; ayrıca kayıt sırasında konuşulmadı.

## Metrik ve gerekçesi

**Ana metrik makro F1'dir; güvenlik metriği hasar recall'ıdır.** Sağlam bir bölgeye "hasarlı" demek yalnızca ek bir
kontrole mal olur. Hasarlı bir bölgeyi kaçırmak ise parçanın uçuşta kırılmasına yol açabilir. Panelin büyük kısmı
sağlam olduğu için doğruluk (accuracy) yanıltıcıdır: her şeye "sağlam" diyen bir model de yüksek doğruluk alır. Makro F1
her sınıfı eşit ağırlıkla ölçer, hasar recall'ı ise kaçan hasarı doğrudan gösterir. Haritada her hücrenin kararı
3 vuruşun çoğunluk oyuyla verilir; eşitlik durumunda hasar lehine karar verilir. Bütün metrikler eğitimde hiç
kullanılmamış test panelinde hesaplanır.

## Donanım düzeneği

Mekanik düzenek [`mekanik/`](mekanik/README.md) klasöründe: ≈ 11 g filamentle basılan tek parça bir tıklatma kafası.
Kafada bir SG90 vurucu ve piezo kartı var. Kafa panelin üstüne konur ve kurşun kalemle çizilmiş hücre çizgilerine hizalanır.
Panel 200 × 200 mm, 6 × 6 hücre, hücre aralığı 30 mm. Eski XY kızak tasarımı `mekanik_eski_xy/` klasöründe.

- **Vurucu servo (SG90):** Sinyal pin 9'a bağlanır, servo ayrı 5 V kaynaktan beslenir. `vurucu.ino` servo kipindedir
  (`SOLENOID 0`); açılar `ACI_HAZIR` / `ACI_VUR` (mekanik/README.md).
- **Solenoid (isteğe bağlı):** `SOLENOID 1` yapılırsa pin 7 → mantık seviyeli MOSFET (örn. IRLZ44N), solenoid ayrı 12 V
  kaynaktan, uçlarına ters diyot (1N4007).
- **Ortak toprak zorunludur.** Motorlar kartın ya da Arduino'nun pinlerinden beslenmez.
- **Arduino ↔ kart:** USB seri, 115200 baud. Kart `V` gönderir, Arduino vuruştan sonra `OK` döner.
- **Piezo sensör (DFR0052):** Kartı kafadaki cebe oturur, disk aşağı bakar. Diskin ortasına yapıştırılan temas başlığı
  kafanın üçüncü ayağıdır: kafanın ağırlığıyla (≈ 17 g, M8 somunlarla ayarlanır) panele basar ve vuruş noktasından
  20 mm uzakta durur.
- **Ön yükselteç (şart):** Piezo yüksek empedanslıdır. Doğrudan ses kartına bağlanırsa düşük frekanslar kaybolur.
  Piezo → op-amp tampon (MCP6002, 5 V tek besleme, birim kazanç) → 1 µF kondansatör → USB ses kartının hat/mikrofon
  girişi. Tampon girişi 1 MΩ dirençle Vcc/2 öngerilimine bağlanır (iki 100 kΩ bölücü + 10 µF); 1 MΩ ile piezo
  kapasitansı birlikte alt kesimi ~10 Hz'de tutar. Vuruşta piezo onlarca volt üretebileceği için tampon girişine 10 kΩ seri direnç ve iki ters
  paralel diyot (1N4148) konur. Kablo ekranlı olmalıdır.
- **USB ses kartı:** 16 kHz mono kayıt yapar. `arecord -l` ile cihaz adını bulup `--cihaz plughw:K,0` verin.
  Kayıt seviyesi `alsamixer` ile ayarlanır ve sabit tutulur; `sinyal_kontrol.py` tepe 0,2–0,9 arası çıkmalı.
- **Değişmemesi gerekenler:** Vurucu kol (yay kalınlığı), servo açıları, piezonun yeri, ağırlık somunu sayısı ve ses kartı kazancı veri toplandıktan sonra değişirse
  model yeniden eğitilmelidir.

## Sonuçlar

Sonuçlar `sonuc.json` dosyasına yazılır (`metrik`, `deger`, `hasar_recall`, `gecikme_ms`, `fps`, `hizlandirici`).
Repodaki `model/` ve `test-seti/` şu an sentetik veriyle doludur; bu nedenle buradaki değerler başarımı kanıtlamaz.
Gerçek kayıtlarla eğitim tamamlandığında değerler buraya yazılacaktır.

## Demo videosu

Demo videosu bağlantısı hazır olduğunda buraya eklenecektir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Geliştirmede Claude (Anthropic) kod yazımı, belge hazırlama ve mekanik tasarım betikleri için kullanıldı.

## Takım ve lisans

- **Takım:** Sıfır Faz
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf kütüphaneler ve lisansları:**


| Kütüphane | Lisans | Kullanım |
|---|---|---|
| NumPy | BSD-3-Clause | Kart + eğitim |
| ONNX Runtime | MIT | Kart |
| OpenCV | Apache-2.0 | Canlı arayüz |
| pyserial | BSD-3-Clause | Vurucu tetik |
| PyTorch | BSD-3-Clause | Yalnızca eğitim |
| ONNX | Apache-2.0 | Yalnızca eğitim |
| scikit-learn | BSD-3-Clause | Yalnızca baseline |
| TI edgeai-tidl-tools | TI lisansı (BSD-3 benzeri) | Yalnızca derleme |
| alsa-utils (arecord) | GPL-2.0 (ayrı program olarak çağrılır) | Piezo sinyalini yakalama |

## Teslim kontrol listesi

- [ ] Referans reponun `sablon/` klasöründeki kesin dosya düzeni ile bu klasör karşılaştırıldı
- [ ] `model/` gerçek veriyle yeniden eğitildi, `model/SENTETIK.txt` silindi
- [ ] `test-seti/` gerçek test paneliyle kuruldu (`etiketle.py --test-panel N`), sentetik kayıt kalmadı
- [ ] `tidl_derle.py` çalıştırıldı, `model/tidl/` karta kopyalandı, `sonuc.json` içinde `"hizlandirici": "TIDL"`
- [ ] Katman tablosu `model/katman_raporu.md` dosyasına göre güncellendi
- [ ] Veri seti bölümü `veri/istatistik.md` ile dolduruldu; baseline ve CNN sonuçları yan yana yazıldı
- [ ] `calistir.py` referans ortamda çalıştı; GitHub Actions'taki `kontrol.py` yeşil
- [ ] Klasör adlarında Türkçe karakter veya boşluk yok; repoda parola veya uzaktan erişim bilgisi yok
