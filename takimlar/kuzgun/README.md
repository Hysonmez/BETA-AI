# KUZGUN-SİSMO: Kart üstü ivmeölçerle uçta deprem P/S dalgası yakalama

T3 Gemstone O1'in kart üstü ICM-20948 ivmeölçerinden gelen titreşimde depremin P ve S dalgalarının varış
anını, C7x/MMA hızlandırıcısında çalışan ve sıfırdan eğittiğimiz SismoNet-Lite modeliyle gerçek zamanlı bulur.

> **Durum (20.12.2026):** model eğitildi; asıl test setiyle C7x'te `olcum/calistir.py` ile ölçüldü. Son deneme teslimden önce, şartnamedeki referans ortam adımlarıyla kurulan boş bir kartta (o1-10), yeni klonla yapıldı ve aynı sonucu verdi. [Demo videosu](https://youtu.be/o0obr9aBIzQ) 19.12.2026 akşamı o1-03'te çekildi; ölçüm o kartta da tekrarlandı ve aynı F1 değerlerini verdi.
> - P F1 0.838 (%95 güven aralığı 0.79-0.88); C7x ve CPU aynı sonucu veriyor. STA/LTA: 0.561.
> - Canlı akışta P alarmı, S dalgasından medyan 4.6 s önce. Orta (MMI V) ve daha güçlü sarsıntılarda depremlerin %98-100'ünde alarm.
> - Model gecikmesi C7x'te 2.36-2.38 ms (o1-10, iki ayrı gün) ve 2.40 ms (o1-03, videodaki kart); A53 CPU'da ~20 ms; 8.4 kat hızlı. Canlı demo A53'ün 4 çekirdeğinin %1.5-1.7'sini kullanıyor.
> - **Yanlış alarm, kör ölçüm:** kurallar dondurulduktan sonra, modelin hiç görmediği iki kartta kaydedilen üç oturumda (251.5 dk) 1 yanlış alarm. Adım ızgarasının başlangıcına göre ortalama saatte 0.36.
> - Son kör kayıt (E, üçüncü kart, 89.5 dk) zamanlama düzeltmesinden sonra alındı ve plan kayıttan önce yazıldı: 10 başlangıcın hepsinde 0 yanlış alarm.
> - Test oturumunun 63.5 dakikalık kaydında resmî tarama 0 yanlış alarm buluyor; ızgara başlangıcına göre ortalama saatte 0.47.
> - Canlı demo resmî taramayla aynı sabit 0.5 s zaman ızgarasında çalışır. Bu, 18.12.2026'da bulduğumuz bir zayıflığın düzeltmesi ([Adım zamanlamasına duyarlılık](#adım-zamanlamasına-duyarlılık)).
>
> Ayrıntı: [Sonuçlar](#sonuçlar).

**İddialar ve kanıt dosyaları** (hepsi repoda):

| İddia | Kanıt |
|---|---|
| P F1 0.838, C7x 2.36 ms, CPU'ya göre 8.4 kat | `docs/kart_olcumu_20261219/sonuc.json` ve `durum.json` (resmî araç, referans ortam, commit `e134d7f`, commit dışı değişiklik yok); son deneme (20.12.2026, o1-10, yeni klon, commit `17209db`, 2.38 ms): `docs/son_deneme_20261220/`; videodaki kartta tekrar (o1-03, 2.40 ms): `docs/cekim_20261219/`; önceki ölçüm `docs/kart_olcumu_20261218/` |
| Ağın tamamı C7x'te: 39 düğüm, 1 alt graf | `model/artifacts/derleme_raporu.json`, `docs/tidl_runtimes.svg`, `docs/kart_olcumu_20261219/calistirma.log` |
| C7x ile CPU aynı kararları veriyor | `sonuc.json` (`cpu_p_f1`, `cpu_s_f1`), `docs/kart_olcumu_20261219/tahminler.csv`, `training/README.md` "Nicemleme" |
| Canlı demoda A53 yükü %1.5 (4 çekirdek); çekimde %1.7 | `docs/kart_olcumu_20261219/canli_cpu_yuku.json` ve adım günlüğü `canli_cpu_yuku_adim.csv`; çekimdeki değer videonun kapanış ekranında, aynı kartın provasında da %1.7 (`docs/cekim_20261219/prova_ekran_2016.txt`) |
| Demo videosu: canlı IMU akışı C7x'te; kopyaya eklenen depremde P -0.22 s, S -0.07 s hatayla yakalandı; canlı şeritte olay yok | video ([Demo videosu](#demo-videosu)), çekim koşusunun adım günlüğü `docs/cekim_20261219/cekim2_adim_2027.csv` |
| Kör ölçüm, iki kart, üç oturum: 251.5 dakikada 1 yanlış alarm (CPU ve C7x aynı) | `docs/kor_olcum_20261218.json` (C, D), `docs/kor_sinama_E_20261218.json` (E), `docs/kor_tidl_20261219/` (C7x), `training/surekli_alarm.py`; ham kayıtlar ve SHA-256: `docs/kayitlar/` |
| Gerçek ivmeölçer kayıtlarında P F1 0.771 (STA/LTA 0.456) | `docs/hn_sinama_20261218.json`, `training/instance_hn.py` |
| Yanlış alarmın adım zamanlamasına bağlılığı, ızgara başlangıcına göre ortalama | `docs/zamanlama_duyarliligi_20261218.json`, `docs/canli_zamanlama_20261218.json` |
| Canlı uyarı süresi ve şiddete göre alarm oranı | `docs/akis_uyari_20261218.json`, `training/akis_uyari.py` |
| Test verisi eğitimde kullanılmadı | `test-seti/README.md` (olaylar `source_id`'ye göre ayrık, ayrı gürültü oturumu), `training/README.md` |
| Teslimdeki modelin eğitimi (30 dönem, en iyi dönem 24) | `docs/egitim_model2/` (günlük, özet, eşik taraması; ONNX SHA-256 eşleşmesi) |

**Jüri için: ölçümü tekrarlama ve C7x'i doğrulama**

```bash
# Kartta, repo kök dizininde (referans ortam: /opt/t3-edgeai-env ve t3-gem-o1-edgeai kurulu)
sudo python3 olcum/calistir.py --takim kuzgun
```

- **Süre:** yaklaşık 1.5 dakika (20.12.2026 son denemede `calistirma_sn` 92, komutun toplamı 94 s).
- **Son deneme, jürinin yolu** (20.12.2026, o1-10, boş kart; `docs/son_deneme_20261220/`):
  - Kurulum: `sudo apt update && sudo apt install t3-gem-o1-edgeai`, 9 dakika. git imajda zaten kuruluydu.
  - Yeni klasöre aşağıdaki `git clone` komutu (commit `17209db`), sonra yukarıdaki komut.
  - Sonuç `basarili`: P 0.838, S 0.915, `tidl_aktif` 1, 1 alt graf, C7x 2.38 ms, CPU 20.01 ms (8.4 kat), commit dışı değişiklik yok.
- **Referans ortamda denendi** (19.12.2026, o1-10, Minimal imaj):
  - Boş kartta `sudo apt install t3-gem-o1-edgeai` çalıştırıldı (T3 forumu, konu 1088: her oturumda kurulabilir).
  - Yeniden başlatma gerekmedi: Edge AI overlay'i etkindi, C7x'ler çalışıyordu.
  - Ardından yukarıdaki komut hem `sudo python3` hem `sudo su` biçimiyle aynı sonucu verdi.
  - Paket sürümleri, C7x yazılımı ve ortam: `docs/kart_olcumu_20261219/ortam.txt`.
- **Aynı akşam o1-03'te tekrarlandı** (demo videosunun kartı, commit `54c4e36`): sonuç aynı; P 0.838, C7x 2.40 ms, toplam 95 s (`docs/cekim_20261219/`).
  - O kartta paket listesi eskiydi; `sudo apt install` önce "Unable to locate package" yanıtını verdi. `sudo apt update` sonrası kurulum 10 dakikada bitti.
- **Beklenen sonuç** (`sonuc.json`, 19.12.2026, o1-10):
  - `metrik_degeri` 0.838, `gecikme_ort_ms` yaklaşık 2.4;
  - `ek_metrikler`: `tidl_aktif` 1, `c7x_altgraf_sayisi` 1, `cpu_p_f1` 0.838, `cpu_s_f1` 0.915, `hizlanma_kat` yaklaşık 8.4.
- **C7x'in kullanıldığını üç yoldan doğrulayabilirsiniz:**
  - `tidl_aktif` 1. Günlükte `sağlayıcı: tidl ... TIDL alt graf: 1` ve `C7x/MMA KULLANILDI: evet` satırları görünür.
  - `gecikme_ort_ms` (C7x, ~2.4 ms) ile `cpu_gecikme_ort_ms` (aynı model A53'te, ~20 ms) arasındaki fark.
  - `c7x_islem_ort_ms`: TI'ın kendi sayacıyla C7x'teki işlem süresi (~1.4 ms).
- **Gecikme ve FPS:** `gecikme_ort_ms` yalnız model çıkarımıdır. `fps` ise ön işleme ve karar dahil uçtan uca süreden hesaplanır (`ek_metrikler.uctan_uca_gecikme_ort_ms`).
- **`tidl_aktif` 0 çıkarsa:** model CPU'da çalışmıştır.
  - Konsolda, ölçüm aracının yazdığı metrik adının sonunda `[CPU: TIDL/C7x kullanilamadi, README 'Juri icin']` görünür.
  - Günlüğün başında ve sonunda "!!" ile başlayan bir uyarı nedeni yazar.
  - En olası neden: kartta `t3-gem-o1-edgeai` ya da `/opt/t3-edgeai-env` yok. Uzaktan erişim kartlarının temiz imajında böyle.
  - Çözüm: `sudo apt update && sudo apt install t3-gem-o1-edgeai git` (~10-12 dk; şartname v1.3, Referans Ortam Kurulumu, adım 2), ardından aynı komut.
  - Paket kurulamıyorsa, sisteme bir şey kurmadan aynı ölçüm şöyle alınır (ayrıntı: [Ölçüm ortamı](#sonuçlar)):

    ```bash
    bash takimlar/kuzgun/src/araclar/edgeai_kullanici_alani.sh      # ~/kuzgun/eai altına açar, root gerekmez
    sudo env LD_LIBRARY_PATH=$HOME/kuzgun/eai/usr/lib PYTHONPATH=$HOME/kuzgun/eai/py \
        python3 olcum/calistir.py --takim kuzgun
    ```
- **Canlı demo:** `bash takimlar/kuzgun/src/araclar/demo.sh`. Önce IMU ile C7x'i sınar ve `IMU :`, `C7x :` ve `SONUÇ: hazır` satırlarını yazar; ardından Enter bekler.

## Problem ve kullanım senaryosu

Deprem erken uyarısı, yıkıcı S dalgası gelmeden önce daha hızlı ama zayıf olan P dalgasını yakalamaya
dayanır. P ile S arasındaki fark yakın depremlerde birkaç saniyedir; bu saniyeler asansörü durdurmak,
gaz vanasını kapatmak ya da insanları uyarmak için kullanılır.

Bu iş için çıkarımın uçta yapılması gerekir:

- **Gecikme:** buluta gidip gelme süresi uyarı süresinden yenir. Kartta karar milisaniyeler içinde verilir.
- **Dayanıklılık:** büyük bir depremde ilk çöken şeylerden biri internettir. Kart bağlantısız çalışır.
- **Ölçek:** her binaya konacak ucuz bir sensör düğümü, sürekli ham veri göndermeden yalnızca olay bildirir.

Zorluk, binadaki gündelik titreşimleri (yürüme, kapı çarpması, klima) depremden ayırmaktır. Klasik
STA/LTA tetikleyicisi bunları sık sık deprem sanır. Model, kartın kendi gürültü kayıtlarıyla eğitilerek
bu yanlış alarmları azaltır. Sonuçlar STA/LTA ile aynı test setinde karşılaştırılır.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A: 4× Cortex-A53, 2× C7x DSP + MMA, 4 TOPS).
- **Sensör:** kart üstü TDK InvenSense ICM-20948 ivmeölçer.
  - Bağlantı: SPI, `/dev/spidev0.3`, mode 3.
  - Ayarlar: ±2 g, 23.9 Hz alçak geçiren süzgeç, 102.27 Hz örnekleme.
  - Örnekler sensörün FIFO'sundan okunur. Ek sensör ya da kablo yoktur.
- **Erişim:** geliştirme ve demo T3 Vakfı'nın uzaktan erişim kartlarında yapıldı. Kartın imajı, overlay'i ve
  sistem paketleri değiştirilmedi.
- **IMU sürücüsü:** saf Python'dur ve ek paket gerektirmez: `src/kuzgun_sismo/imu/`. Linux spidev'e
  doğrudan ioctl ile erişir.

Uzaktan erişim kartında düzenek fotoğrafı çekilemedi. TIDL alt graf şeması `docs/tidl_runtimes.svg` dosyasında.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek Python ya da sistem paketi gerekmez (requirements.txt ve apt.txt boş; numpy ve onnxruntime
# referans ortamda hazır). Derlenmiş TIDL dosyaları repoda: model/artifacts/
# Referans ortam (şartname v1.3, Referans Ortam Kurulumu, adım 2): sudo apt update && sudo apt install t3-gem-o1-edgeai git
git clone -b kuzgun-sismo https://github.com/0smanturgut/challenge-01.git && cd challenge-01
pip install -r takimlar/kuzgun/requirements.txt

# Hızlandırıcı için root kabuğu. Parola sorulabileceği için bu satırı tek başına çalıştırın:
sudo su
```

Root kabuğunda, aynı klasörde devam edin:

```bash
# Edge AI ortamı
source /opt/t3-edgeai-env
cd takimlar/kuzgun

# IMU ve hızlandırıcı denemesi
python3 src/araclar/imu_dene.py
python3 src/araclar/tidl_dene.py

# Uygulamayı çalıştırma (canlı demo: canlı IMU şeridi + yapay deprem eklenmiş kopya şeridi, 95 s)
PYTHONPATH=src python3 -m kuzgun_sismo.canli --enjeksiyon 40,75 --pga 60,150

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
cd ../.. && sudo python3 olcum/calistir.py --takim kuzgun
```

- **`/dev/spidev0.3` yoksa** (IMU'ya erişilemeyen bir kart): canlı demo, test oturumunun kaydını dosyadan oynatarak
  da çalışır. Bu bir prova yoludur, canlı ölçümün yerine geçmez:
  `PYTHONPATH=src python3 -m kuzgun_sismo.canli --kaynak test-seti/surekli/imu_b_kesintisiz.npz --enjeksiyon 40,75 --pga 60,150`
- Denemeler takım klasöründe dosya bırakmaz: `imu_dene.py` raporu ve canlı demonun adım günlüğü `/tmp` altına yazılır
  (ölçüm aracı takım klasöründeki izlenmeyen dosyaları "commit dışı değişiklik" sayar).

Demo videosundaki akış tek komuttur. Normal kullanıcıyla, repo kök dizininden çalıştırılır; `sudo`'yu betik kendisi çağırır:

```bash
bash takimlar/kuzgun/src/araclar/demo.sh
```

Betiğin adımları:
- IMU ve C7x'i sınar; bu adım kayda girmez.
- Enter'ı bekler.
- Giriş bilgisini gösterir, ardından 56 saniyelik canlı çalışmayı yapar.
- Son resmî ölçümün özetini yazar.

## Model

- **Mimari:** SismoNet-Lite. Tam evrişimli, 1B evrişimleri 1×K 2B evrişim olarak yazılmış bir ağ.
  - Giriş [1, 3, 1, 3000]: 30 saniyelik 3 eksenli ivme, 100 Hz.
  - Çıkış [1, 3, 1, 375]: her 80 ms'lik kare için gürültü, P ve S logit değerleri.
  - Yapı: 3 kez 2× alt örnekleme ve 6 artık blok. Son 2 blokta genişleme 2 kullanılır.
  - Boyut: yaklaşık 198 bin parametre (197 899), 89.6 M MAC.
  - Tanım: `training/model_tanimi.py`.
- **Model biçimi:** ONNX (opset 11) ve TIDL 11.00 derlenmiş dosyaları (`model/artifacts/`).
- **Model dosyaları:** `model/sismonet.onnx` (0.8 MB) ve `model/artifacts/` (1.9 MB), ikisi de repoda.
- **Görev türü:** zaman serisinde faz seçimi (dizi etiketleme): her pencerede P ve S varış zamanı.
- **Başarım metriği ve gerekçesi:** P dalgası F1 (±0.5 s).
  - Erken uyarının değeri P dalgasının hem kaçırılmamasına (duyarlılık) hem de gündelik titreşimde alarm
    verilmemesine (kesinlik) bağlıdır; F1 ikisini birlikte ölçer.
  - ±0.5 s toleransı, faz seçimi literatüründeki yaygın değerle uyumludur ve uyarı süresinin küçük bir kesridir.
  - Ek metrikler:
    - S dalgası F1 ve ortalama varış zamanı hatası,
    - saatlik yanlış alarm sayısı,
    - PGA aralığına göre duyarlılık,
    - aynı veride STA/LTA F1'i,
    - hızlandırıcı ve CPU gecikmesi.
- **Eğitim verisi:**
  - Deprem dalgaları: STEAD (Mousavi vd. 2019, CC BY 4.0), SeisBench biçimi.
    - Yerel deprem kayıtlarının hız verisi türevle ivmeye çevrilir.
    - Kayıtlar 1-20 Hz bandına süzülür, log-düzgün dağılımla 2-400 mg tepe ivmeye ölçeklenir ve rastgele 3B dönüşle kartın eksenlerine yansıtılır.
  - Gürültü: kartın kendi ICM-20948 kaydı (oturum A, 45 dk), kişisel veri içermez.
    - Eğitim A'nın ilk %80'ini, geliştirme (model ve eşik seçimi) eğitimde hiç görülmeyen son %20'sini kullanır.
    - Gürültünün %80'ine faz karıştırma uygulanır: spektrum aynı kalır, dalga biçimi her seferinde yenidir.
      İlk eğitimde bu yoktu ve model 20 dakikalık kaydı ezberledi (ayrıntı: `training/README.md`).
  - Etiket: P ve S varışlarında σ = 0.2 s Gauss eğrileri.
  - Ayrım: olaylar `source_id`'ye göre ayrılır; aynı deprem eğitim ve testte bulunmaz.
- **Test verisi:** 368 pencere + 66.7 dakikalık sürekli kayıt, hepsi kartın oturum B kaydından (`test-seti/README.md`):
  - 240 deprem penceresi: eğitimde kullanılmayan STEAD test olayları, oturum B gürültüsüne eklenmiş. Hedef tepe ivme 5-400 mg; gürültü eklendikten sonra ölçülen değerler 4.0-438 mg;
  - 96 yalnız gerçek gürültü penceresi;
  - 32 yanıltıcı darbe penceresi: B gürültüsüne yazılımla eklenmiş sentetik darbeler (kapı çarpması benzeri);
  - `surekli/`: B'nin ham kaydı. Canlı demonun karar mantığıyla saatlik yanlış alarm ölçülür.
- **Eğitim süreci:** RunPod (x86_64, NVIDIA GPU), PyTorch. Ayrıntılar ve betikler `training/README.md`'de.
- **Hızlandırıcıya derleme:**
  - Araç: TI edgeai-tidl-tools `11_00_06_00` (kartın C7x yazılımıyla uyumlu etiket), ONNX Runtime
    TIDLCompilationProvider, **16 bit** nicemleme.
  - Kalibrasyon: STEAD eğitim bölümünden kurulan 600 pencerelik havuzun en yüksek genlikli 50 penceresi.
  - Gerekçe: bu seçimle C7x çıktısı CPU ile örtüşüyor. 8 bit S F1'den 0.9 puan kaybettirip bir gürültü penceresinde alarm verdiği için 16 bit seçildi (aşağıda, "Nicemleme etkisi").
  - Betik: `training/tidl_derle.py`.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - C7x/MMA: ağın tamamı (Conv, Relu, Add).
  - CPU: ön işleme (yeniden örnekleme, yüksek geçiren süzgeç, asinh ölçekleme), softmax ve varış zamanı seçimi.
- **Hazır model kullanıldıysa:** kullanılmadı; model sıfırdan eğitildi.

## Sonuçlar

Asıl test seti, eğitilmiş model (`model/sismonet.onnx` + 16 bit `model/artifacts/`), eşik 0.5 (geliştirme kümesinde seçildi).
Ölçüm kartta (uzaktan erişim kartı o1-10, 19.12.2026 10:19) resmî `olcum/calistir.py` ile yapıldı:
- **Ortam:** referans ortam, yani resmî `t3-gem-o1-edgeai` paketi kurulu, `/opt/t3-edgeai-env` aracın kendisi tarafından yüklendi.
- **Commit:** `e134d7f`, commit dışı değişiklik yok. Araç `degerlendir.sh`'ı ağ bağlantısı kapalıyken çalıştırdı.
- **Çıktılar:** `docs/kart_olcumu_20261219/` altında: `sonuc.json`, `durum.json`, `calistirma.log`, `tahminler.csv`, `ozet.csv`, `ozet.json`. Kart üzerindeki ev klasörü yolu `~` ile değiştirildi.
- **Son deneme:** 20.12.2026'da o1-10'da, şartnamedeki adımlarla kurulan boş kartta yeni klonla, commit `17209db`: aynı doğruluk; C7x 2.38 ms, CPU 20.01 ms (`docs/son_deneme_20261220/`).
- **Önceki ölçüm:** 18.12.2026'da o1-03'te, kullanıcı alanı kopyasıyla, commit `b7c0177` (`docs/kart_olcumu_20261218/`). Doğruluk aynı; gecikme 2.37 ms, 8.5 kat.

| | KUZGUN-SİSMO, C7x | aynı model, A53 CPU | STA/LTA (aynı test seti) |
|---|---|---|---|
| **P dalgası F1 (±0.5 s)** | **0.838** | 0.838 | 0.561 |
| P F1 %95 güven aralığı (bootstrap) | 0.794-0.880 | aynı | fark: model, STA/LTA'dan 0.22-0.33 yüksek |
| P kesinlik / duyarlılık | 0.912 / 0.775 | 0.912 / 0.775 | 0.552 / 0.571 |
| P varış zamanı ortalama hatası | 0.070 s | 0.070 s | — |
| S dalgası F1 / ortalama hata | 0.915 / 0.090 s | 0.915 / 0.090 s | yöntem S seçmez |
| S F1 %95 güven aralığı | 0.880-0.946 | aynı | — |
| P duyarlılığı: 5-20 / 20-100 / 100+ mg | 0.57 / 0.88 / 0.91 | 0.57 / 0.88 / 0.91 | — |
| Yanlış alarm, 128 gürültü ve darbe penceresi | 1 pencere (saatte 0.94) | 1 pencere | — |
| Yanlış alarm, oturum B'nin sürekli kaydı (taranan 63.5 dk), sabit 0.5 s adım | 0 | 0 | — |
| Aynı kayıt, adım ızgarasının 10 farklı başlangıcının ortalaması ([ayrıntı](#adım-zamanlamasına-duyarlılık)) | — | saatte 0.47 | — |

| Hız (kartta) | C7x/MMA | A53 CPU |
|---|---|---|
| **Model gecikmesi ortalama / p95** | **2.36 / 2.45 ms** | 19.89 / 20.66 ms |
| TI'ın ölçtüğü C7x işlem süresi | 1.40 ms | — |
| Uçtan uca (ön işleme + model + karar) ortalama / p95 | 7.29 / 7.53 ms | — |
| FPS (uçtan uca, pencere/s) | 137.2 | — |
| Hız kazancı (model) | **8.4×** | 1× |
| Canlı demoda A53 yükü (95 s, iki şerit, 0.5 s adım) | 4 çekirdeğin %1.5'i (tek çekirdeğin %6.1'i); adım p95 40.9 ms | — |

**Erken uyarı açısından (test setinin 240 depremi):**

- **Pencere düzeyinde:** P doğru seçilen 186 depremde, seçilen P anından gerçek S'ye medyan 6.0 s kalıyor. %10'luk dilimde bu süre 2.0 s, %90'lık dilimde 12.0 s.
- **Canlı akışta** (`training/akis_uyari.py`):
  - Kurulum: her deprem, test oturumu B'nin sürekli kaydından rastgele bir kesite, demodaki kodla (`canli.Enjeksiyon`, `canli.Serit`, 0.5 s adım) eklendi. Tepe ivmeler test setindekilerle aynı. Model ve eşikler değişmedi.
  - P alarmı P'den medyan 1.5 s sonra veriliyor; %90'ı 2.0 s içinde.
  - P alarmından gerçek S'ye medyan **4.6 s** kalıyor. Alarm verilen depremlerin %89'unda alarm S'den önce geliyor.
  - S-P süresi 3 s'den kısa olan çok yakın depremlerde uyarı süresi yok denecek kadar az (medyan 0.2 s).
  - Alarm verilen depremlerin %86'sında P anı ±0.5 s içinde.
  - Ham sonuç: `docs/akis_uyari_20261218.json`.
- **Şiddet bandına göre** (MMI; tepe ivme sınırları ShakeMap'in Wald vd. 1999 tablosundan):

  | Şiddet (MMI) | Tepe ivme | Deprem | Pencerede P duyarlılığı | Canlı akışta P alarmı | Canlı uyarı medyanı |
  |---|---|---|---|---|---|
  | II-III, zayıf (çoğu kişi hissetmez) | 14 mg altı | 64 | 0.52 | %73 | 4.0 s |
  | IV, hafif | 14-39 mg | 60 | 0.80 | %92 | 4.4 s |
  | V, orta (çok hafif hasar) | 39-92 mg | 45 | 0.89 | %98 | 4.2 s |
  | VI, güçlü (hafif hasar) | 92-180 mg | 37 | 0.97 | %100 | 6.6 s |
  | VII ve üstü (orta ve ağır hasar) | 180 mg ve üstü | 34 | 0.85 | %100 | 4.0 s |

  - **Kaynak:** sınırlar CISN ShakeMap'in arka plan sayfasındaki tablodan (https://www.cisn.org/shakemap/nc_new/scientific.html), 1 %g = 10 mg.
  - **Yaklaşıklık:** ShakeMap yatay bileşenin tepesini kullanır; test setindeki tepe ivme üç eksenin en büyüğü.
  - **Pencere ile canlı akışın farkı:** pencere düzeyinde P'nin ±0.5 s içinde bulunması gerekir. Canlı akışta ise model P'yi birden çok adımda görür.
  - **Düşük duyarlılık:** en düşük duyarlılık, insanların çoğunun hissetmediği zayıf sarsıntıda.
- **Deprem öncesi alarm:** 2 kesitte alarm, deprem eklenmeden önce geldi. İkisi de B kaydının 51.7. dakikasındaki aynı gürültü bölgesinde. Nedeni aşağıda: [Adım zamanlamasına duyarlılık](#adım-zamanlamasına-duyarlılık).

**Kör ölçüm: ikinci kart, kurallar dondurulduktan sonra (test setinin dışında):**
- **Veri:** uzaktan erişim kartı o1-03'te iki kesintisiz oturum kaydedildi, ikisinde de taşma ve boşluk yok:
  - oturum C: 75 dakika, 466.105 örnek;
  - oturum D: 88 dakika, 546.761 örnek.
- **Neden kör:**
  - Model, eşikler ve alarm kuralı commit `3ed12fc`'de donduruldu: commit 18.12.2026 01:36, GitHub'a gönderim 08:05:53. C kaydı 08:54'te başladı, D 10:17'de.
  - Sonradan eklenen tek karar değişikliği canlı akıştaki S tahmini düzeltmesi. Bu düzeltme alarm sayısını etkilemez. C ve D `3ed12fc` koduyla tarandığında da sonuç aynı.
  - C'nin ilk 10 dakikası demo provalarında arka plan gürültüsü olarak kullanıldı. C ayrıca repoya alınmayan model 3'ün eğitiminde kullanıldı (`training/README.md`); repodaki model bundan etkilenmedi.
  - D hiçbir işte kullanılmadan önce tarandı.
- **Neden önemli:**
  - Model bu kartın hiçbir verisini görmedi.
  - Kart, test setinin kaydedildiği o1-01'den farklı açıyla duruyor: x ekseninde -77 mg, o1-01'de -17 mg.
  - Test oturumundaki 0 yanlış alarm, o kayıt görüldükten sonra eklenen bir kuralla elde edildi (aşağıda). Bu ölçümde böyle bir etki yok.
- **Sonuç:** kayıtlar canlı demonun karar mantığıyla, önce resmî taramadaki gibi sabit 0.5 s adımla tarandı (`training/surekli_alarm.py`).
  - C: 74.5 dakikada 0 yanlış alarm.
  - D: 87.5 dakikada 1 yanlış alarm. Alarm sıradan gürültüde çıktı (çevresindeki 40 saniyede tepe ivme 5 mg altında); P olasılığı eşiği ancak aştı (0.51, eşik 0.5).
  - Toplam: 162 dakikada 1 yanlış alarm, saatte 0.37.
  - **Izgara başlangıcına göre ortalama** (10 başlangıç): C'de 0, D'de saatte 1.0; toplam saatte 0.56. Bu değer, canlı demonun beklenen oranıdır (aşağıda); C7x'teki tekrar taramada da aynı çıktı.
- **Üçüncü kart, oturum E (18.12.2026 akşamı, o1-05):** plan ve tarama komutu kayıttan önce yazıldı; dosyanın SHA-256'sı analizden önce repoya girdi (aşağıda, "Kör sınama planı").
  - 89.5 dakikada 0 yanlış alarm; ızgaranın 10 başlangıcının hepsinde de 0. P olasılığının %99'luk değeri 0.22-0.24.
  - Üç kör kayıt birlikte (C+D+E, 251.5 dk): tek başlangıçta saatte 0.24, 10 başlangıcın ortalaması saatte 0.36.
  - Eşik ve karar kuralı bu kayıtlardan sonra değiştirilmedi. Taramalar CPU'da yapıldı.
  - **C7x'te tekrar** (19.12.2026, o1-10, referans ortam, `--saglayici tidl`): C 0, D 1 (aynı an, 65.68. dakika), E 0; toplam 251.5 dakikada 1, saatte 0.24. Sonuç CPU ile aynı; P olasılığının %99'luk değeri en çok 0.001 farklı.
    - Izgaranın 10 başlangıcında da C7x ile CPU birebir aynı: 30 koşunun her birinde olay sayısı ve olay anları aynı; toplam 2515 dakikada 15 olay, saatte 0.36 (`docs/kor_tidl_20261219/`).
    - Bu yüzden canlı demonun beklenen oranı (saatte 0.36) C7x için de geçerli.
- **Sınır:** pencere düzeyinde fark var. Yapay darbe ve büyütülmüş gürültü içeren geliştirme pencerelerinde P F1 bu kartın gürültüsüyle 0.778, ilk kartın (eğitimde kısmen görülen) gürültüsüyle 0.824. Bu kartın gürültüsüyle yeniden eğitme denemesi `training/README.md`'de.

**Gerçek ivmeölçer kayıtlarıyla ek sınama (test setinin dışında; plan sonuçlardan önce yazıldı):**
- **Neden:** test setindeki depremler hız ölçer kayıtlarının türeviyle ivmeye çevriliyor. Kartın sensörü ise ivmeölçer. Bu sınama, modelin gerçek ivmeölçer dalgasında da çalışıp çalışmadığını gösteriyor.
- **Veri:**
  - STEAD'deki HN (ivmeölçer) kayıtlarının hepsi gürültü kaydı; deprem içeren HN kaydı yok.
  - Bu yüzden plandaki ikinci seçenek kullanıldı: İtalya'nın INSTANCE veri setinden (Michelini vd. 2021, doi:10.13127/INSTANCE, CC BY 4.0) 240 farklı depremin HN kaydı.
  - Model INSTANCE'ı hiç görmedi. Havuzdaki depremlerin büyüklüğü 0.5-5.9, uzaklığı 2-117 km.
- **Kurulum:**
  - Teslimdeki test setinin tarifi kullanıldı: oturum B gürültüsü, hedef tepe ivme 5-400 mg, 240 deprem + 96 gürültü + 32 darbe. Tek fark, kayıt zaten ivme olduğu için türev alınmaması.
  - Model ve eşikler değişmedi; ölçüm CPU'da yapıldı.
  - STA/LTA parametreleri, teslimdeki test setinde taranan değerlerle aynı; bu set için yeniden taranmadı.

  | | Teslimdeki test seti | Gerçek ivmeölçer (INSTANCE HN) |
  |---|---|---|
  | P F1 (%95 güven aralığı) | 0.838 (0.794-0.880) | 0.771 (0.719-0.824) |
  | STA/LTA P F1 | 0.561 | 0.456 |
  | S F1 | 0.915 | 0.834 |
  | P varış zamanı ortalama hatası | 0.070 s | 0.102 s |
  | P duyarlılığı: 5-20 / 20-100 / 100+ mg | 0.57 / 0.88 / 0.91 | 0.51 / 0.84 / 0.89 |
  | P duyarlılığı, MMI II-III / IV / V / VI / VII+ | 0.52 / 0.80 / 0.89 / 0.97 / 0.85 | 0.40 / 0.72 / 0.90 / 0.89 / 0.90 |
  | Deprem sayısı, MMI II-III / IV / V / VI / VII+ | 64 / 60 / 45 / 37 / 34 | 58 / 64 / 52 / 27 / 39 |
  | Yanlış alarm, 128 gürültü ve darbe penceresi | 1 | 0 |

- **Sonuç:**
  - Model gerçek ivmeölçer dalgasında da çalışıyor ve STA/LTA'yı açık farkla geçiyor: fark 0.25-0.38 (%95 güven aralığı).
  - Buna karşın P F1 6.7 puan, S F1 8.1 puan düşük.
  - Fark yalnız sensör türünden gelmeyebilir: INSTANCE İtalya kayıtları, STEAD ise dünyanın birçok bölgesinden. Bölge ve istasyon farkı da etkiler.
- **Final için:** eğitim verisine gerçek ivmeölçer kayıtları eklemek ilk iş.
- **Yeniden üretmek:** komutlar ve ham sonuç `docs/hn_sinama_20261218.json` içinde. Araç: `training/instance_hn.py`. Seçilen kayıtlar SeisBench'in INSTANCE kopyasından HTTP aralık okumasıyla alınır; 167 GB'lık dosyanın tamamı indirilmez.

**Ön kayıt zaman çizelgesi** (GitHub push saatleri, TSİ, 18.12.2026; kaynak `docs/on_kayit_push_saatleri.json`):

| Push | Commit | İçerik | Veriyle ilişkisi |
|---|---|---|---|
| 08:05:53 | `3ed12fc` | model, eşikler ve alarm kuralı donduruldu | C kaydı 08:54'te, D 10:17'de başladı |
| 14:46:40 | `1e3de0f` | oturum E kör sınama planı | E kaydından önce |
| 15:40:27 | `135f007`, `cc600c4` | kaydırmaya dayanıklı model: kabul ölçütleri | adaylar eğitilmeden önce |
| 18:27:25 | `d3acd69` | E süre kuralı | E kaydı 19:01'de başladı |
| 19:24:53 | `c35f636` | gerçek ivmeölçer (HN) sınamasının planı | veriye bakmadan önce |
| 20:02:55 | `977a298` | HN veri kararı | dalga verisine bakmadan önce |
| 20:22:16 | `219d8bb` | HN sonucu | — |
| 20:35:01 | `912f591` | E kaydı ve SHA-256'sı | analizden önce |
| 20:37:57 | `b6b2103` | E sonucu | — |
| 21:58:33 | `829d458` | kaydırma deneyi sonucu: adaylar reddedildi | — |

- Metindeki bazı saatler önceden elle yazılmıştı ve push saatinden birkaç dakika sonrasını gösteriyordu. 19.12.2026'da push saatleriyle değiştirildi.
- Commit saati yerel saattir ve değiştirilebilir; push saati GitHub'ın kaydıdır.

- **STA/LTA:** temel yöntemdir. Parametreleri (STA, LTA, eşik) **test setinin kendisinde** en iyi F1'e göre tarandı; yani ona iyimser davranıldı.
- **Oturum B'nin sürekli kaydı:**
  - Canlı demoyla aynı karar mantığı 0.5 s adımla çalıştırıldı.
  - Kayıt 66.7 dakika ama kayıt aracının eski sürümü yüzünden 5 kısa boşluk içeriyor (toplam 11.7 s). İlk 30 saniye ve boşluğa denk gelen pencereler atlandığı için 63.5 dakika taranıyor.
  - Bu ölçümdeki 0 yanlış alarm, yalnız-S alarm kuralı (`S_YALNIZ_ESIK`) eklendikten sonra elde edildi. Bu kural, oturum B'nin demo oynatmasında fark edilen bir sorun üzerine eklendi; kuraldan önce aynı kayıtta 1 yanlış alarm vardı.
  - Bu 0, adım ızgarasının başlangıcına da bağlı. 10 farklı başlangıcın ortalaması saatte 0.47 (aşağıda).
- **İlk model:** ezberleyen ilk model aynı test setinde P F1 0.708 ve kesintisiz kayıtta saatte 73 yanlış alarm verdi (`docs/model1_test_sonuc.json`).
- **Canlı akışta S tahmini:**
  - Model, P'nin kodasındaki güçlü bir ikincil fazı da yaklaşık 0.6 olasılıkla S sayabiliyor; gerçek S'ye 0.9 civarı veriyor.
  - Pencere bazlı ölçüm en yüksek olasılıklı S'yi seçtiği için bundan etkilenmez. Canlı akış ise eşiği ilk aşan S'ye kilitleniyordu.
  - Bunu demo olaylarının oynatmasında gördük ve düzelttik: P hâlâ penceredeyken belirgin biçimde daha güçlü bir S fazı görülürse S tahmini güncellenir.
  - Sonuç: 3 demo olayı, 3 gürültü kaydı, 2 genlik ve 3 ekleme anında son S hatası en fazla 0.15 s. Kesintisiz kayıttaki yanlış alarm sayısı değişmedi. Bu oynatmaların günlüğü repoya alınmadı.
- **Bilinen sınır (canlı demo):** S'si gelmeyen bir P olayı açık kalıyor; sonraki ilk S ona bağlanıyor.
  - B oynatmasında 50.1. dakikadaki P, 9 dakika sonraki S'ye bağlandı ve günlükte "P alarmı S'den 542.1 s önce" yazdı.
  - Alarm sayısını değiştirmez; demo kesitinde S, P'den birkaç saniye sonra geldiği için görünmez. Final için olay, P'den 30 s sonra kapanacak.
- **Uçtan uca süre:** ön işlemenin (yeniden örnekleme, süzgeç, asinh) A53'teki payı ~4.9 ms. Canlı demo 0.5 s'de bir pencere işlediği için bütçenin %2'sinden azı kullanılıyor.

**Hızlandırıcı:**

- **Derleme:** TIDL derlemesinde ağın 39 düğümünün tamamı tek alt grafa, yani C7x/MMA'ya düştü (`model/artifacts/derleme_raporu.json`, `docs/tidl_runtimes.svg`).
- **Nicemleme etkisi:** aynı 600 geliştirme penceresinde, kartın gerçek C7x'inde ölçüldü (`training/tidl_dogruluk.py`). x86 öykünmesi aynı derlemede birebir aynı sonucu veriyor.

  | | P F1 | S F1 | olasılık farkı %99 | Gürültü penceresinde alarm |
  |---|---|---|---|---|
  | CPU, float | 0.824 | 0.901 | — | 0 / 230 |
  | **C7x, 16 bit (repoda)** | **0.824** | **0.901** | **0.034** | 0 / 230 |
  | C7x, 8 bit | 0.818 | 0.892 | 0.17 | 1 / 230 |
  | C7x, 16 bit, önceki kalibrasyon | 0.818 | 0.865 | 0.77 | 0 / 230 |

  - **Önceki kalibrasyonun test sonucu:** ilk 16 bit derlemeyle kartta ölçülen C7x test sonucu P F1 0.836 / S F1 0.897 idi (`f24d4cb`).
  - Kalibrasyon değişikliği yukarıdaki geliştirme kümesine göre seçildi. Onu tetikleyen gözlemlerden biri test setindeydi: C7x'in S kararı farklı çıkan 12 büyük genlikli pencere (`training/README.md`, "Nicemleme").
  - ONNX modeli ve eşikler değişmedi; yalnız kalibrasyon kareleri değişti.

  - **Önceki kalibrasyondaki sorun:** büyük genlikli (> 150 mg) pencerelerde C7x CPU'dan ayrışıyordu.
  - **Neden:** kalibrasyon kareleri tüm genlik aralığına yayıldığında, büyük girdiler için aktivasyon aralığı dar kalıyordu.
  - **Düzeltme:** en yüksek genlikli 50 eğitim penceresiyle kalibre edilince C7x çıktısı CPU ile örtüştü.
  - **Elenen açıklama:** derleyicinin "sınırlı doğrulama" uyarısı verdiği adım 2×2 evrişimler de sınandı; neden onlar değilmiş.
  - Ayrıntı: `training/README.md`, "Nicemleme".
- **Ölçüm ortamı:**
  - **Kartlardaki durum:** Denediğimiz iki uzaktan erişim kartında (o1-01, o1-03) `t3-gem-o1-edgeai` ve bağımlılıkları kurulu değildi; `/opt/t3-edgeai-env` dosyası da yoktu. C7x'ler ise Edge AI yazılımıyla (`vision_apps_eaik`) çalışıyordu.
  - **T3'ün açıklaması:** forumdaki resmî yanıta göre uzaktan erişim kartları genel amaçlı erişime açık olduğu için temiz imajda Edge AI paketi bulunmuyor; takımlar paketleri randevu sırasında kendileri kurabiliyor (community.t3gemstone.org, konu 1076). Biz o sırada sistem paketlerine dokunmamak için aşağıdaki kullanıcı alanı yöntemini seçtik.
  - **Sonra (19.12.2026):** T3, Edge AI paketinin kurulmasının kural ihlali sayılmadığını yazdı (konu 984; konu 1088: "Her oturumda 'sudo apt install t3-gem-o1-edgeai' komutuyla Edge AI paketini kurmanızda bir sakınca yoktur").
    - Son ölçüm bu yüzden paket kurulu referans ortamda yapıldı (o1-10, `docs/kart_olcumu_20261219/ortam.txt`).
    - Kurulum C7x yazılımını değiştirmedi: paketin kurduğu `vx_app_rtos_linux_c7x_1.out` imajdakiyle aynı (SHA-256 `2472e5a3…`, sürüm dizgisi `11_00_00_06`).
    - Derleme hedefi C7x yazılımı 11_00_00_00 (derleme günlüğünün sürüm özeti); T3'ün önerisiyle aynı (konu 984).
  - **Yöntem:** Sisteme paket kurmadan, T3'ün apt deposundaki resmî paketleri `apt-get download` ile indirdik ve home klasörüne açtık: `arm-tidl-j722s`, `libti-vision-apps-j722s`, `t3-onnxruntime`, `ti-rpmsg-char` ve `t3-gem-o1-edgeai` içindeki `onnxruntime_tidl` tekerleği. Root gerekmez. Paket listesi de ayrı bir klasöre indirilir; sistemin apt durumu, imaj ve overlay değişmez. Betik 18.12.2026'da o1-03'te boş bir klasöre baştan kuruldu ve C7x'te doğrulandı.
  - **Çalıştırma:** Ölçüm `LD_LIBRARY_PATH` ve `PYTHONPATH` ile bu kopyaya yönlendirildi; adımlar `src/araclar/edgeai_kullanici_alani.sh` içinde. Referans ortamda aynı kitaplıklar sistem yollarındadır.
  - **Kartlar arası fark:** o1-01'de aynı yöntemle TIDL oturumu açılırken süreç çöktü (çıkış kodu -11, nedeni belirlenemedi); o1-03'te çalıştı.
  - **Jüri kartında:** `olcum/calistir.py` `/opt/t3-edgeai-env` ortamını yükler; kitaplıklar sistem yollarından gelir ve bu kopya gerekmez. `degerlendir.sh` iki durumda da aynıdır.
  - **CPU'ya düşüş:** TIDL oturumu açılamazsa `degerlendir.sh` modeli CPU'da çalıştırır ve sonuçta `tidl_aktif: 0` yazar. TIDL önce ayrı bir alt süreçte denenir: oturum açılırken C7x tarafında bir çökme olursa ölçüm CPU ile sürer. Ana ölçüm sürecinin kendisi çökerse bu koruma işe yaramaz.

`degerlendir.sh` aynı test setini hızlandırıcıda ve yalnız CPU'da çalıştırır. Sonuçta hız kazancı
(`hizlanma_kat`), iki çıktı arasındaki en büyük olasılık farkı ve CPU ile elde edilen F1 raporlanır.

### Adım zamanlamasına duyarlılık

Bu zayıflığı ve düzeltmesini 18.12.2026'da kendimiz bulduk. Eşik, karar kuralı ve model değişmedi.

- **Gözlem:** sürekli kayıt taraması sabit 0.5 s adımla yapılıyor. İlk adım 0.01 s kaydırılınca sonuç değişiyor (`docs/zamanlama_duyarliligi_20261218.json`, 10 kaydırma):
  - B: 0.00, 0.02, 0.04... s kaydırmada 0 alarm; 0.01, 0.03... s kaydırmada 51.7. dakikada 1 alarm.
  - D: aynı desen, 1 ya da 2 alarm. C: 10 kaydırmada da 0.
- **Neden:** modelde üç tane 2 adımlı (stride 2) evrişim var; toplam adım 8 örnek.
  - Girdi tek sayıda örnek kayınca ilk katman farklı örnekleri görür ve çıktı biraz değişir.
  - Eşiğe yakın gürültü bölgelerinde (P olasılığı 0.48-0.55) bu fark alarmı belirler.
  - Sabit 0.5 s adım (50 örnek, çift sayı) bütün tarama boyunca aynı hizalama grubunda kalır.
- **Canlı demodaki sorun:** her adım, önceki adımdan 0.5 s sonra gelen ilk IMU bloğuyla atılıyordu (okuma aralığı 50 ms). Pencere son örneğe hizalanıyordu. Böylece hizalama adımdan adıma kayıyor, eşiğe yakın bir bölge birçok farklı hizalamayla deneniyordu.
  - `training/surekli_alarm.py --canli-tohum` bu eski zamanlamayı 5 rastgele tohumla taklit eder (`docs/canli_zamanlama_20261218.json`).
  - Sonuç: B'de saatte 2.8, kör C+D'de saatte 1.1 yanlış alarm. Gerçek `canli.py` dosyadan oynatılınca aynı anlarda alarm çıktı.
- **Düzeltme:** canlı demo artık resmî taramayla aynı sabit ızgarada çalışıyor (`canli.py`).
  - Adımlar akış başından itibaren tam 0.5 s aralıklı anlarda atılır. Pencere o ana kadarki örneklerle kurulur.
  - Doğrulama: üç kayıt düzeltilmiş `canli.py` ile oynatıldı. Canlı şeridin kararları resmî taramayla aynı: C'de 0, D'de 65.7. dakikada 1. B'de yalnız kayıt boşluğuna denk gelen bir alarm var; oynatma boşlukları atlamıyor, tarama atlıyor.
  - Yapay deprem eklenen kopya şeritte P ve S yine yakalanıyor.
- **Beklenen oran:** canlı akışta ızgaranın başlangıcı rastgeledir. Bu yüzden beklenen değer, 10 başlangıcın ortalamasıdır:

  | Kayıt | Resmî tarama (tek başlangıç) | 10 başlangıcın ortalaması (düzeltilmiş demo) | Eski demo zamanlaması |
  |---|---|---|---|
  | B, test (63.5 dk) | 0 | saatte 0.47 | saatte 2.8 |
  | C, kör (74.5 dk) | 0 | 0 | saatte 0.8 |
  | D, kör (87.5 dk) | 1 | saatte 1.0 | saatte 1.4 |
  | **C+D, kör (162 dk)** | saatte 0.37 | **saatte 0.56** | saatte 1.1 |
  | E, kör, üçüncü kart (89.5 dk) | 0 | 0 | — |
  | **C+D+E, kör (251.5 dk)** | saatte 0.24 | **saatte 0.36** | — |

- **Sınır:** düzeltme B, C ve D görüldükten sonra yapıldı; bu kayıtlar düzeltme için kör sayılmaz.
  - **Kör sınama planı** (kayıt alınmadan önce yazıldı):
    - Oturum E, 18.12.2026 akşamı uzaktan erişim kartı o1-05'te, yaklaşık 90 dakika kaydedilecek. Model bu kartın da hiçbir verisini görmedi.
    - Süre değişikliği (kayıttan önce; GitHub'a gönderim 18.12.2026 18:27:25, `d3acd69`): kartlar o akşam 19:00'a kadar bakımdaydı. Kayıt bağlanılabilen ilk anda başlar ve 20:38'de biter (en çok 90 dakika); randevunun son dakikaları dosyayı kopyalamak için ayrıldı. Süre verilere bakılmadan, yalnız saate göre belirlendi.
    - Kayıt bitince dosyanın SHA-256 özeti, hiçbir analizden önce repoya yazılacak.
    - Tarama: `training/surekli_alarm.py --kaydirma 0 0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09`, model, eşik ve kural `bef7ea0`'daki gibi.
    - Raporlanacak: tek başlangıçlı tarama ve 10 başlangıcın ortalaması (saatlik yanlış alarm), sonuç ne olursa olsun.
    - Kayıt alındı (analizden önce yazıldı): o1-05, 19:01-20:31, 90.0 dakika, 558.807 örnek, FIFO taşması 0. SHA-256 `0bff4291750dcb507ce62b2010bb47232c4a7fdde61fbfcecbbce333c1e1a56a`; dosya `docs/kayitlar/` altında.
    - **Sonuç (GitHub'a gönderim 18.12.2026 20:37:57, `b6b2103`):** tek başlangıçlı taramada 89.5 dakikada 0 yanlış alarm; 10 başlangıcın hepsinde 0 (toplam 895 dk). Ham sonuç: `docs/kor_sinama_E_20261218.json`. E, demo zamanlaması düzeltmesi için de kördür.
  - Kalıcı çözüm kaydırmaya dayanıklı bir model olur: örtüşmeyi (aliasing) önleyen alt örnekleme ve eğitimde rastgele örnek kaydırma. Bu, yalnız geliştirme verisiyle ayarlanıp yeni bir kör kayıtla sınanmalı.
  - **Deneme (18.12.2026 akşamı, kabul ölçütleri önceden yazıldı):** iki aday denendi (blur-pool ve tutarlılık kaybı); ikisi de ölçütleri geçemedi, repoda model 2 kaldı.
    - Kaydırma farkının medyanı %25 ve %47 azaldı; gereken en az %50.
    - İki aday da geliştirme kümesinin gürültü pencerelerinde 4/230 alarm verdi (model 2: 0).
    - Blur-pool süzgeci TIDL'da desteklenmediği için ağ 4 alt grafa bölündü.
    - Ayrıntı: `training/README.md`; kanıt: `docs/kaydirma_deneyi_20261218/`.

## Demo videosu

**Video:** https://youtu.be/o0obr9aBIzQ (YouTube, liste dışı; 19.12.2026 20:27, o1-03).

Video, uzaktan erişim kartının terminalinde tek komutun kesintisiz ekran kaydıdır (71.8 s); kurgu ve kesme yok. Komut repo kök dizininden çalıştırılır:

```bash
bash takimlar/kuzgun/src/araclar/demo.sh
```

Ekranda sırasıyla görünenler:

1. **Giriş:** kart modeli (`/proc/device-tree/model`), saat, sensör ve modelin C7x'te çalıştığı.
   - **Veri ayrımı:** eğitim, test seti ve demo verisinin kaynakları. Şartnamenin istediği gibi, test verisinin eğitimde avantaj sağlamadığını gösterir:
     - eğitim: STEAD eğitim bölümü ve oturum A;
     - test seti: STEAD test olayları ve oturum B;
     - demo: kartın canlı akışı ve test setinde de olmayan bir STEAD test olayı.
2. **Pencere doluyor (30 s):** kart üstü ICM-20948'den gelen canlı ivme değerleri.
3. **Model çalışıyor:** her 0.5 s'de iki şerit C7x'teki modelden geçer.
   - **[1] Canlı akışın kendisi:** hiç değiştirilmez; modelin gerçek ortamda "sessiz" kararı.
   - **[2] Aynı akışın kopyası:** 40. saniyede üzerine kayıtlı bir STEAD test depremi (#939210, 60 mg) eklenir. Ekranda "YAPAY VERİ" diye etiketlidir.
   - Model kopyada P'yi ve S'yi yakalar; olay günlüğü gecikmeyi ve gerçek varış anına göre hatayı yazar.
   - Başlıkta her adımın C7x çıkarım süresi görünür.
4. **Kapanış:** `olcum/calistir.py` ile alınan son resmî ölçümün özeti.

Videodaki koşu (19.12.2026 20:27, o1-03, Edge AI paketi kurulu, commit `54c4e36`; adım günlüğü `docs/cekim_20261219/cekim2_adim_2027.csv`):
- [2] kopyada P 40.5 s'de yakalandı: olasılık 0.64, gecikme 0.7 s, gerçek P'ye göre -0.22 s hata.
- S 50.0 s'de yakalandı (0.89, gerçek S'ye göre -0.07 s). P alarmı S'den 8.9 s önce verildi.
- [1] canlı şeritte olay yok. P olasılığı en çok 0.17, S en çok 0.16 (eşik 0.5); ikisi de 45. saniyede yükseldi.
- Model C7x'te p50 2.38 ms, p95 2.49 ms; A53 yükü 4 çekirdeğin %1.7'si.
- Kapanış özeti aynı kartta çekimden 14 dakika önce yapılan resmî ölçümü gösterir (20:13): P 0.838, S 0.915, C7x 2.40 ms, CPU 20.19 ms, 8.4 kat. F1 değerleri o1-10 ölçümüyle aynı; gecikmeler biraz farklı (o1-10: 2.36 ve 19.89 ms).

Aynı akşamın öteki koşuları (`docs/cekim_20261219/`); hepsinde [1] canlı şeritte olay yok:
- 20:16 provası: P -0.23 s, S -0.09 s; Enter'dan "Demo bitti" yazısına 67.5 s.
- 20:23 1. çekim: P -0.24 s (eşiği geçtiği adımda olasılık 0.51), S -0.08 s. Yazı küçük kaldığı için yeniden çekildi.

Önceki provalar:
- 19.12.2026, o1-10, referans ortam: P -0.23 s. S önce 46.5 s'de zayıf bir fazda (0.52) seçildi; 50.0 s'de düzeltildi (0.90, -0.09 s). Toplam 67 s.
- 18.12.2026, o1-03: P +0.03 s, S -0.09 s.

Yöntem, forumda sorulan bir soruya T3'ün verdiği yanıtla uyumludur: [Uzaktan O1 demosunda canlı IMU verisi ve kopyaya eklenen çift darbe](https://community.t3gemstone.org/t/uzaktan-o1-demosunda-canli-imu-verisi-ve-kopyaya-eklenen-cift-darbe/1090). Yanıtın özeti:

- Fiziksel kart ve kartın fiziksel görüntüsü zorunlu değil; uzak kartla gösterim yapılabilir.
- Kesintisiz terminal kaydı kullanılabilir.
- Canlı, değiştirilmemiş IMU verisi ile yapay olay eklenmiş kopya, kayıtta ve proje açıklamasında açıkça ayrılmalı.
- Geri bulma sonuçlarının yapay veriye ait olduğu belirtilmeli.

Kartın kimliği kayıtta görünür: `/proc/device-tree/model`, `/dev/spidev0.3` üzerinden okunan WHO_AM_I (0xEA, ICM-20948) ve TIDL'ın "Offloaded Nodes" satırı.

## Bu yarışmadaki katkı

Proje bu yarışma için sıfırdan geliştirildi. Hazır bir deprem modeli ya da hazır bir uygulama kullanılmadı.

Yarışmada yaptıklarımız:

- **Model:** SismoNet-Lite, TIDL'ın desteklediği katmanlarla (yalnız Conv, Relu ve Add) tasarlandı ve sıfırdan eğitildi. Ağın tamamı tek alt graf olarak C7x'te çalışır.
- **Sensör sürücüsü:** ICM-20948 için kullanıcı alanında çalışan SPI sürücüsü (`src/kuzgun_sismo/imu/`). İmaja ve overlay'e dokunmaz.
- **Kart gürültüsü:** kartın kendi sensörüyle beş oturum kaydedildi, toplam 365 dakika:
  - A, 45 dk: eğitim;
  - B, 67 dk: test;
  - C, 75 dk ve D, 88 dk: ikinci kartta kör ölçüm;
  - E, 90 dk: üçüncü kartta, önceden yazılmış planla kör sınama.
- **Test seti:** STEAD test depremleri, eğitimde hiç kullanılmamış B oturumunun gürültüsüne eklendi. Olaylar kaynağa göre eğitimden ayrık.
- **Nicemleme bulgusu:** kalibrasyon en yüksek genlikli pencerelerle yapılınca C7x çıktısı CPU ile örtüştü; P F1 farkı 0.
- **Kurulum betiği:** Edge AI paketleri eksik olan uzaktan erişim kartlarında, sisteme paket kurmadan C7x'i çalıştırır (`src/araclar/edgeai_kullanici_alani.sh`).
- **Değerlendirme:** sürekli kayıtta yanlış alarm, ikinci kartta kör ölçüm, canlı akışta uyarı süresi, şiddet bandına göre duyarlılık, güven aralıkları ve adım zamanlamasına duyarlılık.
- **Canlı demo:** kartın canlı sensör akışı ile aynı akışın yapay deprem eklenmiş kopyası yan yana, ikisi de C7x'te.

Başkalarından kullandıklarımız:

- **STEAD veri seti** (Mousavi vd. 2019, CC BY 4.0): eğitim ve test depremleri.
- **INSTANCE veri seti** (Michelini vd. 2021, CC BY 4.0): yalnız gerçek ivmeölçer sınaması.
- **Yazılım:** TI'ın TIDL araçları ve ONNX Runtime ile derleme ve çalıştırma; eğitim için PyTorch.
- **STA/LTA:** karşılaştırma için sismolojinin klasik tetikleyicisi, kendi uygulamamız (`src/kuzgun_sismo/sta_lta.py`).
- **Şiddet tablosu:** ShakeMap'in tepe ivme-şiddet tablosu (Wald vd. 1999).

## Kullanılan yapay zekâ araçları

Claude (Anthropic) şu işlerde kullanıldı:

- araştırma ve planlama,
- kod taslakları: IMU sürücüsü, değerlendirme hattı, TIDL derleme betikleri,
- doküman taslakları.

Takım kodu kartta ve RunPod'da çalıştırıp doğruladı.

## Takım ve lisans

- **Takım:** Kuzgun
- **Takım Kaptanı:** 0smanturgut
- **Üyeler:** 0smanturgut, thelifgenc
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - STEAD veri seti: Mousavi vd. 2019, CC BY 4.0, https://github.com/smousavi05/STEAD.
  - STEAD dosyaları SeisBench'in yayımladığı kopyadan indirildi (`training/stead_indir.sh`). SeisBench paketi kullanılmaz; HDF5 dosyası eğitimde h5py (BSD-3-Clause) ile okunur. Kartta ikisi de kullanılmaz.
  - INSTANCE veri seti: Michelini vd. 2021, doi:10.13127/INSTANCE, CC BY 4.0. Yalnız gerçek ivmeölçer sınamasında kullanıldı. SeisBench kopyasından h5py ve fsspec (BSD-3-Clause) ile HTTP aralık okumasıyla alındı. Repoda verinin kendisi yok; yalnız sonuç var.
  - Kartın kendi gürültü kayıtları (`docs/kayitlar/`, `test-seti/`): bu takımın kaydı; depo lisansı (MIT) kapsamında.
  - TI edgeai-tidl-tools: Texas Instruments Text File License, derleme aracı; repoda kopyası yok.
  - ONNX Runtime: MIT. numpy: BSD-3-Clause. PyTorch: BSD-3-Clause, yalnız eğitimde.
  - ICM-20948 yapılandırma sırası T3'ün resmî örneğinden uyarlandı: t3gemstone/examples, Apache-2.0.
