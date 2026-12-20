# Kart üstü ölçüm kontrol listesi

Kartta (T3 Gemstone O1) sırayla izlenir. 16 Aralık 2026'da 1–4. adımlar yapıldı; TIDL
kartta PC emülasyonuyla aynı sonucu veriyor (README, "TIDL bulgusu"). 5. adım 16 Aralık'ta
ağdan gelen sesle, 19 Aralık'ta karta takılı USB mikrofonla denendi; 6–7. adımlar denenmedi; her
adım yapılınca sonucu README'ye işleyin, olmayanı "ölçülemedi" diye yazın. Komutlar aksi belirtilmedikçe kartta,
takım klasöründe (`takimlar/gagahertz`) çalışır.

## 1. TIDL sürümünü doğrula ve doğru arşivi seç

```bash
# kartta
dpkg -l arm-tidl-j722s          # sürümü not edin
```

Teslimdeki derleme `11_00_06_00`'dır (Processor SDK 11.00.00.08). Sürüm farklıysa **PC'de** (kartta değil;
yedekler PC'de `~/.cache/gagahertz/tidl/artifact/<sürüm>/` altındadır) doğru arşivi seçin:

```bash
# PC'de, takım klasöründen (yedek yoksa önce: training/tidl/yedek_derle.sh)
training/tidl/surum_sec.sh 11_00_08_00     # yedeği model/ogrenci-tidl.tar yapar ve kurulum.sh'ı çalıştırır
```

Ardından `model/ogrenci-tidl.tar` dosyasını karta taşıyın ve **kartta** `bash kurulum.sh` ile `model/ogrenci-tidl/`
olarak açın. Sürüm notları ([training/tidl/README.md](../training/tidl/README.md)):

- `11_00_07_00`, TI uyumluluk tablosunda AM67A için SDK 10.1'e karşılık gelir; SDK 11.0 için listelenmez.
- `11_00_08_00`, kartta C7x yazılım yaması ister.
- `11_01`, kartta güncelleme ister; kullanılmaz.

## 2. TIDLExecutionProvider var mı

```bash
python3 -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"
```

TIDL hızlandırıcısı root yetkisi ister (`olcum/calistir.py` uyarısı) ve `sudo komut` yüklenen ortam değişkenlerini
silebilir. Bu adımı ve 4–6. adımlardaki TIDL komutlarını ortamı yüklenmiş bir root kabuğunda çalıştırın:
`sudo -s`, ardından `source /opt/t3-edgeai-env`.

Listede `TIDLExecutionProvider` görünmeli. Yoksa bu ortam yüklenmemiştir
(3. adımdaki `olcum/calistir.py` onu kendisi yükler).

## 3. Resmî ölçüm betiği

```bash
# repo kökünden
sudo python3 olcum/calistir.py --takim gagahertz
```

Sonuç: `sonuclar/<tarih-saat>/gagahertz/cikti/sonuc.json` (`durum.json`, `kurulum.log`, `calistirma.log` ve `cikti/tahminler.csv` da orada).
Süre sınırı 1800 sn (`--zaman-asimi`); `durum.json`'daki süreler bunun ne kadar altında kaldığını gösterir.
`sonuc.json` alanları ve README Sonuçlar tablosundaki yeri (`src/degerlendir.py` alan adları):

| Alan | README'de nereye |
| --- | --- |
| `metrik_degeri` (makro ROC AUC) | (b) CPU / (c) TIDL satırı, "Makro ROC AUC" |
| `ek_metrikler.top1_dogruluk`, `ek_metrikler.makro_f1` | (b) CPU / (c) TIDL satırı, "Top-1", "Makro F1" |
| `gecikme_ort_ms` (log-mel + çıkarım + softmax), `gecikme_p95_ms` | (b) CPU / (c) TIDL satırı, "Gecikme (kart)" |
| `ek_metrikler.on_isleme_cpu_ort_ms`, `cikarim_ort_ms`, `cikarim_p95_ms` | gecikmenin log-mel / CNN dökümü |
| `ek_metrikler.hizlandirici_ort_ms`, `tidl_kopyalama_ort_ms`, `ort_oturum_ort_ms` | hızlandırıcı/CPU dökümü (yalnız TIDL ile bulunur) |
| `fps` | "pencere/sn" (test seti boyunca ortalama) |
| `ornek_sayisi` | 403 olmalı |

**TIDL'in gerçekten kullanıldığını gösteren alan:** `ek_metrikler.tidl_kullanildi` 1 olmalı (0 ise CPU'ya düşülmüştür;
`calistirma.log`'da "UYARI: ... hızlandırıcı YOK" yazar). `hizlandirici_ort_ms` alanının varlığı da TIDL işaretidir.

## 4. CPU ve TIDL karşılaştırması

```bash
mkdir -p /tmp/kart
python3 src/degerlendir.py --test-seti test-seti --cikti /tmp/kart/cpu  --saglayici cpu
python3 src/degerlendir.py --test-seti test-seti --cikti /tmp/kart/tidl --saglayici tidl
```

TIDL sağlayıcısı ya da artifact yoksa ikincisi hata verir (sessizce CPU'ya düşmez).
İki `sonuc.json`'ı yan yana koyun: (b) satırı = cpu, (c) satırı = tidl.

Beklenti (PC'de TIDL emülasyonu, README Sonuçlar): AUC 0,968 (float ile aynı), top-1 0,613, F1 0,610.
Kart sonucu buna yakın olmalı; belirgin sapma varsa derleme sürümünü (adım 1) ve
`tahminler.csv` farklarını inceleyin. Gecikme için PC değerleri (15,6 ms) kartı temsil etmez.

## 5. Mikrofon ve canlı demo

Referans imajda `arecord` yoktur; ses GStreamer ile alınıp `--stdin` ile verilir. Mikrofon (`/dev/snd`, yalnız `audio`
grubu) ve TIDL root ister: 2. adımdaki gibi root kabuğunda çalıştırın.

```bash
cat /proc/asound/cards                                              # USB ses kartının numarası (ör. 1)
gst-launch-1.0 -q alsasrc device=plughw:1,0 ! audioconvert ! audioresample \
    ! audio/x-raw,format=S16LE,channels=1,rate=32000 ! fdsink fd=1 \
    | python3 src/canli.py --stdin --tarayici 8000 --gunluk /tmp/tespit.csv
```

Sayfayı PC'den izlemek için PC'de `ssh -L 8000:127.0.0.1:8000 gemstone@kart` açın ve http://localhost:8000 adresine gidin.

Hoparlörden bilinen bir kayıt çalın; çıktıda tür ve olasılık, ayrıca `/tmp/tespit.csv` dosyasında satırlar görünmeli.
Yumuşatma varsayılan olarak kapalıdır; sahada tek pencerelik yanlış tespit görülürse `--yumusatma 3` deneyin. Not: sürekli çalışma sırasında işlemcinin 5 sn'lik pencereye yetişip yetişmediğine bakın
(adım 3'teki `gecikme_ort_ms`, adım aralığı olan 1 sn'den çok küçük olmalı).

## 6. Enerji ölçümü (harici güç ölçer gerekir)

Kartın güç girişine uygun bir güç ölçer (ör. USB-C güç ölçer) takın. Kartın kendi güç sensörü olup olmadığı
doğrulanmadı; **güç okunamıyorsa bu adım yapılamaz** ("ölçülemedi" yazın). Her koşulu en az 60 sn,
tercihen 120 sn çalıştırın; ilk 10 sn'yi atıp kalan sürenin ortalama gücünü (W) yazın. Koşullar arasında kart soğusun
(aynı ortam, aynı çıkış cihazları: ekran/ağ bağlı olsun ya da olmasın hepsinde aynı).

```bash
python3 src/yuk_testi.py --saglayici bos  --sure 120
python3 src/yuk_testi.py --saglayici cpu  --sure 120
python3 src/yuk_testi.py --saglayici cpu  --sure 120 --yalniz-model
python3 src/yuk_testi.py --saglayici tidl --sure 120
python3 src/yuk_testi.py --saglayici tidl --sure 120 --yalniz-model
```

Betik pencere/sn ve ms/pencere yazar. Enerji: **E(mJ) = (P_koşu − P_boşta)·1000 / (pencere/sn)** (P watt).

| Koşul | P (W) | pencere/sn | ms/pencere | E (mJ/pencere) |
| --- | ---: | ---: | ---: | ---: |
| boşta (`bos`) | | — | — | — |
| cpu (log-mel + CNN) | | | | |
| cpu, yalnız model | | | | |
| tidl (log-mel + CNN) | | | | |
| tidl, yalnız model | | | | |

## 7. Perch v2'nin kart CPU gecikmesi (isteğe bağlı)

Karta internet gerekir. Sistemi ve takım venv'ini bozmamak için **ayrı** bir venv kullanın.
Referans imajda `ensurepip` yoktur; venv bu yüzden `olcum/calistir.py`'deki gibi pip'siz açılır ve sistemin pip'i kullanılır
(paketler yalnız bu venv'e kurulur).
Betikler `numpy`, `scipy`, `soundfile` ve `tensorflow` ister ([training/requirements.txt](../training/requirements.txt)).
`libsndfile` yoksa `soundfile` çalışmaz; `apt` ile kurmak ayrı bir ortam değişikliğidir, gerekirse not edin.

```bash
python3 -m venv --system-site-packages --without-pip ~/venv-perch
~/venv-perch/bin/python -m pip install numpy scipy soundfile tensorflow       # aarch64 için TensorFlow tekerleği bulunamazsa/kurulamazsa: "ölçülemedi"
~/venv-perch/bin/python training/ogretmen/modeli_hazirla.py         # ~/.cache/gagahertz/perch-v2 (Kaggle'dan indirir)
```

Betikte klip sayısını sınırlayan seçenek **yoktur**; 403 klip uzun sürebilir. Az klipli alt küme için test dizini kurun
(ilk 40 klip; ölçümde `siniflar.txt` aynı kalır, ROC AUC bu küçük kümede anlamsızdır, yalnız gecikmeye bakın):

```bash
mkdir -p /tmp/test-alt/girdi
head -n 41 test-seti/etiketler.csv > /tmp/test-alt/etiketler.csv
cp test-seti/siniflar.txt /tmp/test-alt/
tail -n +2 /tmp/test-alt/etiketler.csv | cut -d, -f1 | while read d; do ln -s "$PWD/test-seti/girdi/$d" /tmp/test-alt/girdi/$d; done
~/venv-perch/bin/python training/ogretmen/degerlendir_perch.py --test-seti /tmp/test-alt --cikti /tmp/perch-kart
```

`gecikme_ort_ms` değeri README (a) satırındaki "Gecikme (kart)" hücresine gider; TensorFlow
kurulamazsa ya da 4 GB bellek yetmezse "ölçülemedi" ve nedenini yazın.

## Kontrol listesi

- [x] `dpkg -l arm-tidl-j722s` sürümü not edildi (11.0.0-2); gerekirse `surum_sec.sh` ile doğru arşiv karta taşındı
- [x] `TIDLExecutionProvider` listede
- [x] `sudo python3 olcum/calistir.py --takim gagahertz` başarılı; `tidl_kullanildi` = 1, AUC 0,968
- [x] README (b) ve (c) satırları kart sonuçlarıyla dolduruldu (AUC, top-1, F1, gecikme, hızlandırıcı dökümü)
- [x] CPU ve TIDL karşılaştırması yapıldı: CPU PC ile, TIDL PC emülasyonuyla aynı (403/403 tahmin)
- [x] `canli.py` karta takılı mikrofonla denendi (19 Aralık, GStreamer + `--stdin`, TIDL; kaynaklı 8 türün 8'i bulundu, eşiği geçen yanlış tür 0; README Canlı demo)
- [ ] Güç ölçer ile 5 koşul ölçüldü, tablo dolduruldu (ya da "ölçülemedi")
- [ ] Perch v2 kart CPU gecikmesi ölçüldü ya da "ölçülemedi" yazıldı
- [x] docs/README.md "Donanım" bölümündeki "doğrulanmadı" notu güncellendi
