# Tiny-Aero Edge AI

T3 Gemstone O1'in kart üstü IMU'sundan gelen titreşimi tamamen kart üzerinde inceleyip mekanik arıza belirtisini
internetsiz bildiren bir sistem sağlığı izleme uygulaması.

**Demo videosu (gerçek O1, 75 s):** <https://youtu.be/hIH9HSZU5as> · **Teknik rapor:** [docs/TEKNIK_RAPOR.pdf](docs/TEKNIK_RAPOR.pdf)

## Jüri için tek ekran

**Ne yapıyor?** Kartın kendi ICM-20948 IMU'sundan 375 Hz'de gelen 6 eksenli titreşimi her 85 ms'de bir, sıfırdan
eğittiğimiz küçük bir CNN ile C7x hızlandırıcıda **normal / anormal titreşim / darbe** ve **hasar şiddeti** olarak
sınıflar. Kural tabanlı katmanlar sensör arızasını ayırır, cihazın kendi normalini etiketsiz öğrenip sapmayı
işaretler ve internetsiz, açıklamalı uyarı üretir; sistem pasiftir, kontrol komutu vermez.

```text
ICM-20948 (SPI, 375 Hz) → doğrulayıcı + sensör sağlığı [A53] → TinyMotionNet-W INT8, 14/14 düğüm [C7x]
  → durum makinesi + öğren-izle + şiddet + açıklama [A53] → alarm / olay günlüğü · MAVLink · çevrimdışı pano
```

**Kanıtlanan beş şey** (her biri commit'li bir dosyadan; ayrıntı aşağıdaki kanıt kutusunda):

1. Organizatörün resmî değerlendirme betiği (`olcum/calistir.py`) gerçek O1'de 5 günde 6 arşivli koşuda `basarili` verdi: macro F1 **0,949904**, her koşuda 480 tahminin 480'i **aynı** ([12-18 karşılaştırma](benchmarks/o1_2026-12-18/resmi_calistir/karsilastirma.txt)).
2. Sıfırdan eğitilmiş 24.254 parametrelik CNN, INT8 TIDL; modelin **14/14 düğümü** C7x hızlandırıcıda ([`calistirma.log`](benchmarks/o1_2026-12-17/resmi_calistir/0rce/calistirma.log)).
3. Kartın dört çekirdeğinden üçü yapay yükle meşgulken bile canlı hat hiçbir pencereyi geç işlemedi: **son tarih kaçırma 0** (sensör donanım FIFO'suyla okunarak; önceden yazdığımız yük testi geçti, [ADR-0031](docs/adr/0031-realtime-under-load.md), [`rt_yuk/OZET.md`](benchmarks/o1_2026-12-17/rt_yuk/OZET.md)).
4. Hareketsiz kartta 45,9 dakikada (31.640 pencere) anomali alarmı **0** ([O1 2026-12-17](benchmarks/o1_2026-12-17/OZET.md)); sensörün donanım FIFO'suyla okunduğu 30 dakikalık koşuda (21.093 pencere) geçersiz pencere de anomali alarmı da **0** ([O1 2026-12-18](benchmarks/o1_2026-12-18/OZET.md)).
5. Canlı demo gerçek O1'de (2026-12-18): 75 s tek çekim; önce kartı ve modeli doğrulayan kanıt paneli (`denetim: TAMAM`), sonra canlı izleme: 562 pencerede geçersiz 0, simüle sensör öz-testi açıldıktan 0,28 s sonra cihaz anomalisi ([video](https://youtu.be/hIH9HSZU5as), [çekim özeti](benchmarks/o1_2026-12-18/OZET.md)).

**Hızlandırıcı, kısaca:** modelin 14/14 düğümü C7x'te. Model çok küçük olduğu için tek çağrıda C7x CPU'dan hızlı
değil (boşta p50 1,201 ↔ 0,887 ms). Üç çekirdek meşgulken ise C7x'te p99 1,564 ms ↔ CPU 6,242 ms, çağrı başına CPU
zamanı 0,728 ↔ 1,111 ms ([tidl_perf.json](benchmarks/o1_2026-12-14/tidl_perf/tidl_perf.json)); eğitilmemiş ×8
ölçekleme sondasında C7x ~1 ms'de kalıyor, CPU 15,17 ms'ye çıkıyor ([ölçekleme](benchmarks/o1_2026-12-15/tidl_olcekleme/OZET.md)).
Canlı hatta ise kazanç görülmedi: yük altında çıkarım p99 TIDL 3,61 ↔ CPU 2,44 ms, toplam süreç CPU payı %29,5 ↔ %29,6
([rt_yuk/OZET.md](benchmarks/o1_2026-12-17/rt_yuk/OZET.md)).
Tüm ölçüler: [Hızlandırıcı neden önemli?](#hızlandırıcı-neden-önemli)

**Üç dürüst sınır** (hepsi: [docs/LIMITATIONS.md](docs/LIMITATIONS.md)):

1. Doğruluk başlığı iyimser: gerçek veri F1 0,925 tek motora ait; modelin hiç görmediği motorlarda (test verisine dokunmadan, her seferinde bir motor dışarıda bırakılarak) resmî tanımla 0,58.
2. Kart fiziksel titreşim görmedi: demodaki uyarım sensör öz-testidir (simüle); hareketsiz kart en kolay durumdur.
3. Sensör okuma zayıf halkadır. Yazılımla yoklama kipinde uzun koşularda pencerelerin %2,4 ve %4,0'ı geçersiz sayıldı (2026-12-17 koşusunun kipi kayıtta yok; dönemin varsayılanı yoklamaydı); donanım FIFO'su kayıtlı koşularda bunu 0'a indirdi ama isteğe bağlı kaldı.
   Kendi koyduğumuz iki ek ön kayıtlı kart testi geçme koşulunu sağlamadı (kaldı): yoklama kipinde dinlenmede yanlış sensör uyarısı ve FIFO'yu varsayılan yapma testinde dinlenmede 1 tampon sıfırlaması (geçersiz pencere 0). Sonuç dürüstçe raporlandı; varsayılan kip yoklama olarak kaldı ([ADR-0029](docs/adr/0029-live-sensor-fault-injection.md), [ADR-0034](docs/adr/0034-fifo-default-read-mode.md), [kanıt kutusu](#kanıt-kutusu)).

### Kanıt kutusu

Her satırın kanıtı repoda commit'li bir dosyadır; sayılar o dosyalardaki değerlerdir.

| Ne | Doğrulanan | Kanıt |
|---|---|---|
| Resmî jüri betiği, gerçek O1 | `olcum/calistir.py` → `basarili`, macro F1 **0,949904**, TIDL etkin (`tidl_aktif=1`), 480 örnek, `commit_disi_degisiklik: false` | [2026-12-18 `ozet.json`](benchmarks/o1_2026-12-18/resmi_calistir/ozet.json), [2026-12-17 `ozet.json`](benchmarks/o1_2026-12-17/resmi_calistir/ozet.json), [2026-12-16 `ozet.json`](benchmarks/o1_2026-12-16/resmi_calistir/ozet.json) |
| Aynı sonuç, tekrar tekrar | 5 ayrı günde 6 arşivli resmî O1 koşusu (2026-12-11 ×2, 12-14, 12-16, 12-17, 12-18): diğer beşi 2026-12-14 referansıyla **AYNI**, 480/480 aynı tahmin, güven farkı 0 (`scripts/sonuc_karsilastir.py`; 2026-12-18'de ikinci bir koşu da AYNI bildirildi, ham çıktısı arşivde yok). 2026-12-11 koşularında commit dışı değişiklik vardı (yalnız uyarı, tahminler aynı) | [12-18](benchmarks/o1_2026-12-18/resmi_calistir/karsilastirma.txt), [12-17](benchmarks/o1_2026-12-17/resmi_calistir/karsilastirma.txt), [12-16](benchmarks/o1_2026-12-16/resmi_calistir/karsilastirma.txt), [12-11](benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/o1_1211_vs_o1_1214.txt), [12-11 r2](benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/o1_1211r2_vs_o1_1214.txt) |
| Model | Sıfırdan bizim eğittiğimiz küçük CNN (TinyMotionNet-W), 24.254 parametre, 98 KB ONNX; hazır model yok | [Model kartı](docs/MODEL_CARD.md), [`training/`](training/) |
| Hızlandırıcı | INT8 TIDL, 1 alt-graf, **14/14 düğüm** C7x/MMA'da ("Offloaded Nodes - 14, Total Nodes - 14") | [`calistirma.log`](benchmarks/o1_2026-12-16/resmi_calistir/0rce/calistirma.log), [`allowedNode.txt`](model/tidl/allowedNode.txt) |
| Sensör | Kartın kendi ICM-20948 IMU'su (SPI), kartta 375,0 Hz ölçüldü; ek donanım yok | [`imu_ilk_okuma.txt`](benchmarks/o1_2026-12-11/imu_ilk_okuma.txt) |
| Demo videosu | Gerçek O1'de tek çekim, 75 s (2026-12-18): <https://youtu.be/hIH9HSZU5as>. Önce kanıt paneli (kart modeli, model ve TIDL SHA'ları, 14/14 düğüm, bu kartta resmî koşu `basarili`, test uçuşlarının eğitim/doğrulamadan ayrık olduğu; `denetim: TAMAM`), sonra FIFO kipinde canlı izleme (562 pencerede geçersiz 0). Uzaktan erişim oturumunun ekran kaydı; kart görüntüde görünmez; uyarım IMU öz-testidir, ekranda ve anlatımda "simüle" diye belirtilir; cihaz anomalisi uyarım açılınca 0,28 s sonra. Anlatım ve altyazı sonradan eklendi, yalnızca sondaki sessiz kısım kırpıldı. Önceki video (2026-12-14, 64 s) yalnızca tarihçe | [Çekim özeti](benchmarks/o1_2026-12-18/OZET.md) |
| Yük altında gerçek zamanlılık (ADR-0031) | 2026-12-17 yeniden koşusu **GEÇTİ** (FIFO kipi): 8/8 hücre geçerli, TIDL ve CPU'da R1–R4 geçti; örnek kaybı, geçersiz pencere, son tarih kaçırma 0; yükte pencere p99 TIDL 16,78 → **11,66 ms**, CPU 14,64 → 11,14 ms (varsayılan → sabitleme + RT; sınır 42,67 ms). 2026-12-16 koşusu **EKSİK**'ti (bir CPU hücresi geçersiz); o karar değişmez | [12-17 `rt_yuk/OZET.md`](benchmarks/o1_2026-12-17/rt_yuk/OZET.md), [12-16 `rt_yuk/OZET.md`](benchmarks/o1_2026-12-16/rt_yuk/OZET.md) |
| Kart oturumu 2026-12-17 (diğer adımlar) | Öğren-izle 45,9 dk: anomali olayı **0**, ama 318 `SENSOR_INVALID` olayı / %4,0 geçersiz pencere (örnek kaybı / zaman boşluğu; bu koşunun okuma kipi kanıt dosyalarında kayıtlı değil). Sensör arızası kapısı (ADR-0029, varsayılan `poll` kipi) **KALDI**: dört simüle arızanın dördü yakalandı, dinlenmede yanlış sensör alarmı koşulu (K3, `timestamp_gap`) kaldı. Dinlenme tutarlılığı (ADR-0030; ön kayıtlı sonuç olumsuz, kart dışı; bu kart koşusu yalnız bilgi) 480 s'de 0 bayrak | [O1 2026-12-17 özeti](benchmarks/o1_2026-12-17/OZET.md) |
| FIFO varsayılanı kabul protokolü (ADR-0034, 2026-12-18) | **KALDI**: A (ADR-0029 kapısı FIFO ile) yalnızca K3 "sonra" fazındaki **1 tampon sıfırlaması** yüzünden kaldı (geçersiz pencere 0, `SENSOR_INVALID` 0; K1, K2, K4 ve K3 "önce" geçti); B (30 dk dinlenme öğren-izle, FIFO) **GEÇTİ**: 0 / 21.093 geçersiz pencere, 0 anomali, 0 cihaz olayı, 375,60 Hz, 4 FIFO sıfırlaması. Ön kayıt gereği varsayılan `poll`'a geri alındı; FIFO isteğe bağlı. Kayıtlı kanıtla `poll` aynı protokolü daha geniş farkla geçemez (2026-12-17: K3 141 / 27 geçersiz pencere, dinlenmede %4,0) | [O1 2026-12-18 özeti](benchmarks/o1_2026-12-18/OZET.md), [ADR-0034](docs/adr/0034-fifo-default-read-mode.md) |
| Test ve ön kayıt | 998 otomatik test geçiyor; 35 ADR (kararlar ve sonuç görülmeden yazılmış deney kuralları; olumsuz sonuçlar da yazılı) | [TESTING.md](docs/TESTING.md), [docs/adr/](docs/adr/README.md) |

**Kartta koşulan commit.** Gerçek O1'deki son resmî `calistir.py` koşuları `7898ee5` (arşivde:
[benchmarks/o1_2026-12-18/resmi_calistir/](benchmarks/o1_2026-12-18/resmi_calistir/ozet.json)) ve `acb8039`
(videodaki kanıt panelinde gösterildi; ham çıktısı arşivde yok) commit'lerindedir. Sonraki commit'ler belge, kanıt,
test, betik (`scripts/`) ve eğitim/analiz (`training/`) dosyalarına ek olarak `src/` içinde yalnızca `src/tiny_aero/cli.py`, `service.py` ve
`sensors/icm20948_spi.py`'yi değiştirdi (canlı izlemenin varsayılan okuma kipi `poll`'a geri alındı, açıklama
metinleri); `model/`, `test-seti/` ve `degerlendir.sh` değişmedi. Jüri yolu (`olcum/calistir.py` → `degerlendir.sh`
→ `tiny_aero evaluate`) bu değişen kodu çalıştırmaz: `service.py` ve sensör sürücüsü içe aktarılmaz, `cli.py`'de
yalnızca `evaluate` alt komutu kullanılır. 2026-12-18'de dev ucu (c671d9b) temiz bir ARM64 klonunda (kart değil, CPU)
resmî betikle `basarili` verdi: macro F1 0,949951, CPU yedeğinde beklenen 8 sınır dosyası sapması (ham çıktısı
arşivde yok).

Ön kayıtlı ek çalışmaların (ADR-0023 – ADR-0031) uzun özeti ve README'nin önceki "Bir bakışta" tablosu:
[docs/EK_CALISMALAR_OZET.md](docs/EK_CALISMALAR_OZET.md).

## Problem ve kullanım senaryosu

**Neden önemli?** İnsansız hava araçlarında (İHA), robotlarda ve döner makinelerde kırık pervane, dengesiz rotor
ya da darbe, arıza büyümeden önce titreşim örüntüsünde görünür. Bunu erken fark etmek kazayı ve pahalı onarımı
önleyebilir; ama sahadaki araçta internet yoktur, ham veri büyüktür ve karar milisaniyeler içinde gerekir.

**Ne yapıyor?** Tiny-Aero, kart üstü ICM-20948 sensörünün 6 eksenli ivme ve açısal hız verisini 375 Hz'de okur.
Sıfırdan eğitilmiş küçük bir sinir ağı her 0,34 saniyelik pencereyi **normal / anormal titreşim / darbe** olarak
sınıflar ve aynı çıkarımda **hasar şiddetini** (yok / hafif / ağır) tahmin eder. Üstünde sağlık skoru, açıklanabilir
alarm, sensör sağlığı ve makinenin kendi normalini etiketsiz öğrenen **öğren-izle** katmanı çalışır. Sistem pasiftir:
kontrol komutu üretmez, yalnızca olay kaydı ve uyarı verir.

**Neden uçta?** 375 Hz akışta her 85 ms'de bir karar gerekir; buluta gidiş-dönüş bunu garanti edemez ve bağlantı
yoksa hiç çalışmaz. Ham veri dışarı gönderilmez, yalnızca olaylar kaydedilir. Model 98 KB'lık bir ONNX dosyasıdır ve
kurulumdan sonra her şey çevrimdışı çalışır.

## Jüri komutları ve güvenilirlik

### Jüri için 4 komut

```bash
python3 olcum/kontrol.py --takim 0rce                  # 1) klasör yapısı ve README denetimi (repo kökünden)
sudo python3 olcum/calistir.py --takim 0rce            # 2) test-seti/ ile resmî değerlendirme (degerlendir.sh)
cat "$(ls -td sonuclar/*/ | head -1)0rce/cikti/sonuc.json"   # 3) son koşunun sonucu (ozet.json aynı klasörde)
python3 takimlar/0rce/scripts/sonuc_karsilastir.py     # 4) son koşuyu O1 referansıyla dosya dosya karşılaştırır
```

4\. komut yalnız standart kütüphaneyle çalışır, salt okunurdur ve test setini açmaz: son koşunun `tahminler.csv`'sini
commit'li O1 TIDL çıktısıyla 480 dosyanın her birinde, model dosyalarının SHA256 özetlerini de sabit değerlerle
karşılaştırır. Çıkış kodu 0 **AYNI**, 1 **BEKLENEN SAPMA** (CPU yedeği, yalnız bilinen 8 sınır dosyası ya da
yalnız güvende fark), 2 **FARKLI** (neden ve dosyalar listelenir), 3 **EKSİK**
([ADR-0032](docs/adr/0032-sonuc-karsilastirici.md)).

### Güvenilirlik

Gerçek veri macro F1 0,925, test setindeki tek görülmemiş motora (M4) aittir. Test verisine dokunmadan her
seferinde bir motoru dışarıda bırakan çapraz doğrulama (LOMO) aynı ölçü için tohum 1'de ortanca 0,74 (2 sınıf
görünümü) ve 0,56 (resmî tanım) verdi; tohum 2 ve 3 sonradan koşuldu ve üç tohumun ortalamalarının ortancası 0,7327
(2 sınıf) / 0,5765 (resmî tanım) çıktı; 0,925 hiçbir tohumda ve katta aşılmadı. Yani 0,925 iyimser bir başlıktır
([ADR-0020](docs/adr/0020-in-domain-statistical-rigour.md), [ADR-0022](docs/adr/0022-lomo-classical-baseline.md) (B)).
3 sınıflı F1'deki darbe sınıfı F1'i 1,000'dır ama darbeler gerçek pencerelere eklenmiş sentetik şoklardır; bu bir
**üst sınırdır**, gerçek darbe tespitinin kanıtı değildir. Hareketsiz kartta NORMAL kararı modelden değil, kural
tabanlı boşta kapısından gelir; model masada duran kartı tek başına titreşim sanar. Başka bir drone'a (DronePropA)
eğitimsiz aktarımda sınıflandırıcı şans düzeyindedir (AUROC 0,475 / 0,481; sensör zinciri eşlenince de ≤ 0,60;
[ADR-0018](docs/adr/0018-external-validation-dronepropa.md), [ADR-0019](docs/adr/0019-external-validation-matched-chain.md)).
Aynı LOMO düzeninde klasik RandomForest (elle tasarlanmış öznitelikler) CNN'den geri kalmadı: 2 sınıf ortanca
RF 0,773 ↔ CNN 0,740; fark önceden yazılan eşiğin (0,05) altında olduğu için "fark yok" sayıldı, ama ikincil
göstergelerin hepsi RF yönünde. Yani CNN'in tek doğrulama bölmesindeki üstünlüğü (0,919 ↔ 0,847) motorlar arası
genellemeye taşınmıyor ([ADR-0022](docs/adr/0022-lomo-classical-baseline.md)). CNN'in seçilme gerekçesi bu
yüzden doğruluk üstünlüğü değil; TIDL hızlandırıcıda uçtan uca çalışabilmesi ve aynı çıkarımda şiddet başlığı
ile gömme özniteliği vermesidir. Genellemeyi artırmak için önceden kayıtlı üç yöntem denendi, hiçbiri kuralı geçemedi; jüri modeli değişmedi
([ADR-0021](docs/adr/0021-generalisation-lomo.md)). Modelin görmediği motorlarda alarm kuralı da çok yanlış alarm
verir: üç tohumlu katlar dışı akışta varsayılan kural 10,31 dakikada 75 bölüm verdi, en iyi EWMA kuralı 18; 58 adaydan
hiçbiri bütçeye (1 bölüm) uymadı ([ADR-0024](docs/adr/0024-evidence-accumulating-alarm.md)). Ayrıntılı sayılar: [docs/SONUCLAR_AYRINTI.md](docs/SONUCLAR_AYRINTI.md),
[teknik rapor (PDF)](docs/TEKNIK_RAPOR.pdf), [sınırlamalar](docs/LIMITATIONS.md).

## Değerlendirme ölçütlerine göre kanıt

Organizatörün [değerlendirme sayfası](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/evaluation)
(2026-12-15'te okundu; arşiv kopyası [docs/kaynaklar/](docs/kaynaklar/degerlendirme_sayfasi_2026-12-15.md)) puanlı ya
da ağırlıklı bir ölçüt listesi vermiyor; ilk sütun o sayfadaki hükümlerin aynen alıntısıdır. Son üç satırın hükümleri
sayfada "Demo videosu" başlığı altındadır ve videonun göstermesi gerekenleri sayar. Sayılar kaynak dosyadaki yazımıyla
(çoğunda nokta ondalık) verilmiştir. Her satırdaki her sayının aynı satırın "Kaynak" sütununda bağlanan dosyada birebir
geçtiğini, alıntıların arşiv kopyasında geçtiğini `python3 scripts/check_evidence_map.py --official
docs/kaynaklar/degerlendirme_sayfasi_2026-12-15.md` denetler; sayı dışındaki nitel ifadeler elle doğrulanır. Son sütun,
sınırı anlatan [docs/LIMITATIONS.md](docs/LIMITATIONS.md) maddesini gösterir.

| Resmî ölçüt (aynen) | En güçlü kanıt | Sayı | Kaynak | Sınır |
|---|---|---|---|---|
| "tekrar çalıştırılabilir ve aynı sonuçları verebilir" | Resmî `calistir.py` gerçek O1'de, TIDL ile, `main`'in temiz klonundan: ilk koşuyla aynı skor, commit dışı değişiklik yok | `basarili`; macro F1 `0.949904` (iki koşuda da); `480` örnek; dosya dosya `480`/`480` aynı tahmin, güven farkı `0` (beş O1 koşusu, `scripts/sonuc_karsilastir.py`) | [temiz klon, 2026-12-14](benchmarks/o1_2026-12-14/resmi_calistir_temiz/ozet.json), [ilk koşu, 2026-12-11](benchmarks/o1_2026-12-11/resmi_calistir/ozet.json), [dosya dosya karşılaştırma](benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/o1_1211_vs_o1_1214.json), [r2](benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/o1_1211r2_vs_o1_1214.json), [2026-12-16 karşılaştırması](benchmarks/o1_2026-12-16/resmi_calistir/karsilastirma.txt), [2026-12-17 karşılaştırması](benchmarks/o1_2026-12-17/resmi_calistir/karsilastirma.txt) | Beş koşu da organizatörün uzaktan erişim kartında; Edge AI paketi oturumda kuruldu ([md. 1](docs/LIMITATIONS.md)) |
| "test verisi, reponun içinde ilgili dizine takım tarafından yüklenmiş olmalıdır" | `test-seti/`: yalnızca test uçuşlarından pencereler, dosya başına SHA256; eğitimden önce seçildi, model donduruldu | `480` örnek, sınıf başına `160` | [test-seti/README.md](test-seti/README.md) | Darbe sınıfı yarı sentetik; `160` darbe örneğinin `66`'sının taban penceresi sette gerçek örnek olarak da var ([md. 2](docs/LIMITATIONS.md)) |
| "hangi metrikle ölçtüğünü ve bu metriğin neden uygun olduğunu bildirir" | Macro F1, sonuçlardan önce seçildi (gerekçe "Model" başlığında); gerçek veri macro F1 hep yanında; test verisine dokunmayan LOMO çapraz doğrulaması (üç tohum) daha temkinli beklentiyi verir | O1 gerçek veri macro F1 `0.924856`; LOMO tohum ortalamalarının ortancası, 2 sınıf `0.7327`, resmî tanım `0.5765` | [O1 özeti](benchmarks/o1_2026-12-14/resmi_calistir_temiz/ozet.json), [lomo_cnn_tohum_1_3.json](benchmarks/dogrulama_2026-12-14/lomo_cnn_tohum_1_3.json) | Test başlığı tek görülmemiş motora (M4) dayanıyor ve iyimser ([md. 27](docs/LIMITATIONS.md)) |
| "hız gibi yan metrikler, Jüri Heyeti'nin değerlendirmesinde ikincil referans olarak alınır" | Resmî koşuda TIDL INT8 çıkarımı. Ayrı `tidl_perf.py` ölçümünde (2026-12-14; yük altı üstünlük 2026-12-15 ölçekleme oturumunun jüri modeli satırında tekrarlandı) boşta TIDL CPU'dan hızlı değil; yalnızca çekirdekler meşgulken p99 ve çağrı başına süreç CPU'su TIDL'de düşük. Bu, canlı hatta CPU kazancı demek değil | FPS `533.798`, ort. / p95 `1.4827` / `1.5694` ms; boşta p50 TIDL `1.201` ↔ CPU `0.887` ms; meşgulken p99 `1.564` ↔ `6.242` ms, süreç CPU / çağrı `0.728` ↔ `1.111` ms | [O1 özeti](benchmarks/o1_2026-12-14/resmi_calistir_temiz/ozet.json), [OZET.md](benchmarks/o1_2026-12-14/OZET.md) | Yalıtılmış ölçüm (iki oturum); genel hız ya da CPU kazancı iddia edilmez: canlı izlemede süreç CPU'su TIDL ile düşmedi ([md. 29](docs/LIMITATIONS.md)); kartta ölçülen eğitilmemiş ölçekleme sondalarına göre jüri modeli, TIDL'in batch 1'de CPU'yu geçtiği model büyüklüğünün altında ([ADR-0025](docs/adr/0025-tidl-scaling.md)) |
| "Açık kaynaklı GitHub reposu" | Kaynak kod, model (ONNX + TIDL artefaktları `model/` içinde, dış indirme yok), kurulum ve çalıştırma adımları bu README'de; fork herkese açık, "Takım klasörü kontrolü" `main` ve `tiny-aero/dev` üzerinde yeşil | TIDL alt-graf `1`, düğüm `14` / `14` hızlandırıcıda | [calistirma.log](benchmarks/o1_2026-12-14/resmi_calistir_temiz/0rce/calistirma.log), [uyumluluk No 12, 23](docs/COMPETITION_COMPLIANCE.md) | Jüri kartında Edge AI paketi hazır olmalı; bizim oturumda kurulması gerekti ([md. 1](docs/LIMITATIONS.md)) |
| "Demo videosu" … "Kart, düzenek ve canlı çalışma anlaşılır bir biçimde gösterilmelidir" … "en az 30, en çok 90 saniye" | Gerçek O1'de tek çekim (2026-12-18); önce kartın kimliğini ve modeli gösteren kanıt paneli, sonra TIDL, canlı ICM-20948, FIFO kipi; uyarım ekranda ve anlatımda "simüle"; [YouTube](https://youtu.be/hIH9HSZU5as) | `75 s` (`74.6 s`); geçersiz pencere `0` / `562`; cihaz anomalisi 8 Hz öz-testte `0.28 s` sonra | [OZET.md](benchmarks/o1_2026-12-18/OZET.md), [kanit_171331.txt](benchmarks/o1_2026-12-18/demo_cekim/kanit_171331.txt) | Uzaktan erişim oturumunun ekran kaydı, kart görüntüde görünmez; uyarım mekanik değil, sensör öz-testi ([md. 24](docs/LIMITATIONS.md)) |
| "Demo videosu" … "Yapay zekâ modelinin gerçek zamanlı olarak gerçek bir ortamda test edilişini gösterir" | Videoda: gerçek O1'de kartın canlı ICM-20948 akışıyla TIDL çıkarımı, FIFO kipi, tek çekim (`take_171352`). Videonun dışında destekleyici kanıt (videoda yok): FIFO kipli dayanıklılık testi, 15 dakikalık `poll` testi, servis + MAVLink çıkışı | Video: geçersiz pencere `0` / `562`, ortalama çıkarım `1.75` ms. Videonun dışında: FIFO `2812` pencere, geçersiz `0`; `poll`: yanlış alarm `0`, tepe bellek `59.8` MB; MAVLink: `1195` çerçeve, gönderim hatası `0` | [OZET.md (2026-12-18)](benchmarks/o1_2026-12-18/OZET.md), [take_171352.jsonl.gz](benchmarks/o1_2026-12-18/demo_cekim/take_171352.jsonl.gz), [OZET.md (2026-12-14)](benchmarks/o1_2026-12-14/OZET.md), [O1 README §7, §9](benchmarks/o1_2026-12-11/README.md) | Kart masada hareketsiz, fiziksel titreşim yok; `poll` kipinde pencerelerin %2,4'ü geçersiz ([md. 1](docs/LIMITATIONS.md), [md. 28](docs/LIMITATIONS.md)); canlı süzgeç zinciri eğitimdekinden farklı, eğitim süzgecini kopyalayan zincir öykünmede tutarlı, ama kart denetimini geçmedi (FIFO sıfırlamaları, CPU payı) ([md. 8](docs/LIMITATIONS.md), [ADR-0023](docs/adr/0023-ardupilot-sensor-chain.md)) |
| "Demo videosu" … "test verisi olarak sunulan içeriğin modelin başarımında bir avantaj yaratmadığını" | Bölme uçuş bazlı ve eğitimden önce sabit. Videonun başındaki kanıt paneli bunu kartta gösterir: test uçuşları (FAULT_M4_10, FAULT_M4_5, NO_FAULT5, NO_FAULT6) ile eğitim ve doğrulama uçuşlarının kesişimi boş ("AYRIK"), model seçimi doğrulama verisiyle. Videodaki canlı akış kartın kendi sensöründen, `test-seti/`'nden değil: çekim günlüğündeki her pencere kaydında kaynak `icm20948-spi+selftest` | Test seti `480` / `480` SHA256 eşleşti; `11` eğitim + `3` doğrulama uçuşu; çekimde `562` pencere kaydı | [kanit_171331.txt](benchmarks/o1_2026-12-18/demo_cekim/kanit_171331.txt), [take_171352.jsonl.gz](benchmarks/o1_2026-12-18/demo_cekim/take_171352.jsonl.gz), [OZET.md](benchmarks/o1_2026-12-18/OZET.md), [veri kartı](docs/DATASET_CARD.md) | Öz-test sinyali eğitim alanının dışında; o sırada sınıflandırıcı etiketi teşhis değildir ([md. 3](docs/LIMITATIONS.md), [md. 24](docs/LIMITATIONS.md)) |

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S), harici çevre birimi yok. Kart düz durur; düzlem içi açı serbest, ters olabilir (ADR-0007).
- **Sensör:** kart üstü **InvenSense ICM-20948** IMU (ivmeölçer + jiroskop), SPI üzerinden `/dev/spidev0.3`.
  Ayar: ±8 g, ±2000 °/s, **375 Hz**; kartta 375,0 Hz örnekleme ölçüldü.
- **Okuma kipi:** varsayılan zamanlayıcıyla yoklama (`poll`); **donanım FIFO'su** isteğe bağlıdır
  (`--imu-read-mode fifo` ya da `TINY_AERO_IMU_READ_MODE=fifo`; demo çekimi FIFO'yu böyle açıkça seçer). FIFO
  2026-12-18'de bir gün varsayılandı; ön kayıtlı kabul protokolü aynı gün **KALDI** (ADR-0029 kapısının dinlenme
  fazında 1 FIFO tampon sıfırlaması, geçersiz pencere 0) ve varsayılan ön kayıt gereği `poll`'a geri alındı
  ([ADR-0034](docs/adr/0034-fifo-default-read-mode.md)). O1'de FIFO koşularında geçersiz pencere 0 (2026-12-14…18;
  en güçlüsü 2026-12-18'deki 30 dk dinlenme: 0 / 21.093, 0 alarm; demo çekimlerinde 2026-12-14'te 609, 2026-12-18'de 562 pencerede 0), yoklama kipinde
  uzun koşularda %2,4 ve %4,0 (2026-12-11, 2026-12-17); yani geri alınan kip kayıtlı kanıtla daha zayıftır
  ([docs/SENSOR_INTEGRATION.md](docs/SENSOR_INTEGRATION.md) §3b).
- **Sensör zinciri:** varsayılan `dlpf` (yonga DLPF'si 23,9 / 51,2 Hz). İsteğe bağlı `--sensor-chain ardupilot-1125`
  eğitim verisinin ArduPilot süzgecini (20 / 46 Hz) yazılımda kopyalar; öykünmede 0,79 → 0,90, ama 2026-12-15 kart
  denetimini geçmedi (FIFO sıfırlamaları ve okuma hatası; süreç CPU'su `dlpf`'den 36,6 puan fazla), bu yüzden
  isteğe bağlı kalır ([ADR-0023](docs/adr/0023-ardupilot-sensor-chain.md), [§5b](docs/SENSOR_INTEGRATION.md)).
  Daha ucuz G/Ç'li v2 uygulaması (`TINY_AERO_CHAIN_IMPL=v2`) simülatörde v1 ile bit düzeyinde aynı, ama 2026-12-16
  kart denetimini de geçmedi (6 FIFO sıfırlaması; süreç CPU'su `dlpf`'den 15,82 puan fazla)
  ([ADR-0027](docs/adr/0027-sensor-chain-v2.md), [O1 2026-12-16](benchmarks/o1_2026-12-16/OZET.md)).
- **Kart denetimleri:** bekleyen ön kayıtlı kart adımları 2026-12-16 ve 2026-12-17 oturumlarında koşuldu
  (`scripts/board_pending.sh`): ADR-0027 geçmedi (2026-12-16; tek deneme kuralı gereği yeniden koşulmaz), ADR-0031
  2026-12-16'da EKSİK, 2026-12-17 yeniden koşusunda GEÇTİ, ADR-0029 2026-12-17'de KALDI, ADR-0030 (bilgi) 0 bayrak
  ([O1 2026-12-17](benchmarks/o1_2026-12-17/OZET.md)); ADR-0034 kabul protokolü 2026-12-18'de KALDI (A KALDI, B
  GEÇTİ; [O1 2026-12-18](benchmarks/o1_2026-12-18/OZET.md)). Komutlar ve randevu planı:
  [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) §0.7.
- **Demo düzeneği:** takımın kendi kartı yok; organizatörün uzaktan erişim kartı kullanılır. Karta dokunulamadığı
  için uyarım sensörün kendi öz-testiyle verilir ([ADR-0013](docs/adr/0013-remote-board-demo.md)).

![Düzenek](docs/duzenek.svg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Repo kökünden. requirements.txt ve apt.txt bilerek boş: çalışma zamanı Python 3.10, numpy ve referans ortamdaki TI
# onnxruntime'ı (TIDLExecutionProvider) kullanır (docs/adr/0001). kurulum.sh bunları denetler; numpy yoksa yalnızca takımın
# sanal ortamına 'numpy==1.21.5', o bulunamazsa 'numpy>=1.21,<2' kurar; onnxruntime'ı pip ile kurmaz.
python3 olcum/kontrol.py --takim 0rce
sudo python3 olcum/calistir.py --takim 0rce
```

```bash
# Uygulamayı çalıştırma (kart üstü IMU ile canlı izleme; hızlandırıcı root ister: önce sudo -i)
source /opt/t3-edgeai-env && cd <repo-kökü>/takimlar/0rce   # challenge-01 reposunun klonlandığı yer
PYTHONPATH=src python3 -m tiny_aero info                                  # TIDLExecutionProvider listede mi?
PYTHONPATH=src python3 -m tiny_aero live --backend tidl --log /tmp/canli.jsonl
PYTHONPATH=src python3 -m tiny_aero learn --seconds 60 --backend tidl     # öğren-izle tabanı
PYTHONPATH=src python3 -m tiny_aero live --backend tidl --baseline device_baseline.json --log /tmp/canli.jsonl
```

`degerlendir.sh` önce TIDL'yi dener; olmazsa CPU'ya geçer ve bunu `sonuc.json`'da `tidl_aktif=0` diye açıkça yazar (ADR-0005).
Kart dışı değerlendirme, pano ve diğer komutlar: [docs/SONUCLAR_AYRINTI.md §4](docs/SONUCLAR_AYRINTI.md), [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md).

## Model

- **Mimari:** TinyMotionNet-W, sıfırdan eğitilmiş zamansal CNN (3× Conv + ReLU, GlobalAveragePool, sınıflandırma ve
  hasar şiddeti başlıkları). Giriş `[1, 6, 1, 128]` (6 eksen × 128 örnek, 0,341 s); ONNX'te 24.254 parametre, 0,94 M MAC.
- **Model biçimi:** ONNX (opset 11, statik şekil, batch 1) + TIDL INT8 artefaktları.
- **Model dosyaları:** [`model/tinymotionnet.onnx`](model/tinymotionnet.onnx) (98 KB), [`model/tidl/`](model/tidl/),
  [`model/manifest.json`](model/manifest.json) (normalizasyon, sınıflar, eşikler, SHA256 bağları). Repo dışında dosya yoktur.
- **Görev türü:** çok değişkenli zaman serisi sınıflandırma: `normal`, `abnormal_vibration`, `impact_or_shock`.
  Sensör arızaları (donma, doyma, zaman boşluğu) modelden ayrı, kural tabanlı bir doğrulayıcıyla yakalanır.
  Bu hattı sınamak için gerçek akışa etiketli, simüle arıza ekleyen bir araç (`live --stimulus inject-freeze`,
  `inject-dropout`, `inject-saturate`, `inject-gyro-drift`; ADR-0029, kartta 2026-12-17'de koşuldu: KALDI; 2026-12-18'de FIFO ile yeni koşu: KALDI) ve dinlenmede ivme ↔ jiroskop
  tutarlılığına bakan isteğe bağlı bir izleyici (`TINY_AERO_CONSISTENCY=1`, varsayılan kapalı; ADR-0030) vardır;
  ikisi de jüri yolunu ve varsayılanları değiştirmez.
- **Başarım metriği ve gerekçesi:** **macro F1**, sonuçlar görülmeden önce seçildi. Her sınıfın F1'i eşit ağırlıkla
  ortalanır; azınlıktaki anomali sınıfları normal sınıf kadar sayılır, hem kaçırılan anomali hem yanlış alarm
  cezalandırılır. Doğruluk (accuracy) büyük sınıfı ödüllendirip azınlık hatasını gizlerdi. Darbe sınıfı yarı sentetik
  olduğu için **gerçek veri macro F1** (`ek_metrikler.gercek_veri_macro_f1`) her zaman yanında verilir;
  `anomaly_recall` ve `false_positive_rate` de raporlanır.
- **Eğitim verisi:** UAV-FD (Baldini vd., ICUAS 2023; Zenodo, CC BY 4.0): gerçek altı rotorlu İHA, 18 uçuş (6 hatasız,
  12'si bir motorda %5/%10 kırık pervaneyle). 375 Hz'e yeniden örneklendi, 128 örneklik pencerelere bölündü.
  **Bölme uçuş bazlıdır:** eğitim = 3 hatasız uçuş + M1, M2, M5, M6; doğrulama = 1 hatasız + M3; test = 2 hatasız + M4.
  Ayrıntı: [docs/DATASET_CARD.md](docs/DATASET_CARD.md).
- **Test verisi:** [`test-seti/`](test-seti/README.md): yalnızca test uçuşlarından 480 pencere (sınıf başına 160).
  Her örnek 128 satırlık bir CSV'dir (`t,ax,ay,az,gx,gy,gz`, SI birimleri); `siniflar.txt` sınıf adlarını,
  `etiketler.csv` sınıfı, kaynak uçuşu, kaynak türünü (`uavfd-gercek` / `uavfd-gercek+sentetik-darbe`) ve SHA256'yı
  verir. Biçim, resmî sınıflandırma ve regresyon biçimlerinin birleşimidir (ADR-0002); örnekler eğitimden önce seçildi.
- **Eğitim süreci:** PyTorch 2.5 (yalnızca eğitimde), CPU; AdamW + OneCycle, her yapılandırma 3 tohum. Model seçimi
  yalnızca doğrulama verisiyle, önceden yazılmış kurala göre (ADR-0006/0007). Betikler [`training/`](training/),
  yeniden üretim [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00, `TIDLCompilationProvider`, INT8, eğitim kümesinden
  64 kalibrasyon penceresi ([training/tidl/](training/tidl/README.md)). Artefaktlar ONNX'in SHA256'sına bağlıdır.
- **Hızlandırıcıda / CPU'da çalışan kısım:** derleyici raporu, O1'de TIDL günlüğüyle doğrulandı ("Offloaded Nodes - 14, Total Nodes - 14").

  | Nerede | Ne |
  |---|---|
  | C7x/MMA (TIDL, 1 alt-graf) | ONNX grafiğinin **14/14 düğümü**: 3× Conv(+ReLU füzyonu), 2× MaxPool, GlobalAveragePool, Flatten, sınıflandırma Gemm(96→3), şiddet başlığı Gemm(96→32)–ReLU–Gemm(32→3); `embedding` çıkışı da aynı alt-graftan |
  | ARM Cortex-A53 CPU | SPI sensör okuma (ayrı iş parçacığı), pencereleme, kural tabanlı doğrulayıcı, ivme DC çıkarımı + normalizasyon, softmax, UNKNOWN eşiği ve boşta kapısı, olay durum makinesi, şiddet yumuşatma, sağlık / bilinmeyen örüntü / öğren-izle katmanları, spektrum, JSONL kayıt |

- **Hazır model kullanıldıysa:** Kullanılmadı; model sıfırdan eğitildi.

## Sonuçlar

Resmî betikle (`olcum/calistir.py`) `test-seti/` üzerinde, dondurulmuş v2 modeliyle. Test seti hiçbir seçim ya da
eşik kararında kullanılmadı; her erişim [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) kaydındadır.

| | **T3 Gemstone O1**, TIDL INT8, `tidl_aktif=1` (2026-12-14, `main`'in temiz klonu) | ARM64 sunucu, CPU FP32 (kart dışı) |
|---|---|---|
| Macro F1 (3 sınıf, resmî `metrik_degeri`) | **0,9499** (`basarili`) | 0,9500 |
| Gerçek veri macro F1 | 0,9249 | 0,9249 |
| Hasar şiddeti macro F1 (320 gerçek örnek) | 0,789 | 0,802 |
| FPS (yalnızca model çıkarımı) | 534 | 7600 |
| Gecikme ortalama / p95 (ms) | 1,48 / 1,57 | 0,103 / 0,124 |
| Tepe bellek (RSS) | 60,9 MB | 47,4 MB |

Kaynak: [O1](benchmarks/o1_2026-12-14/resmi_calistir_temiz/ozet.json) (`commit_disi_degisiklik: false`; 2026-12-11
koşusu [aynı F1'i](benchmarks/o1_2026-12-11/resmi_calistir/ozet.json) verdi: FPS 539, 1,47 / 1,54 ms, 60,6 MB),
[ARM64](benchmarks/final_test_2026-12-10_v2/).
ARM64 sunucu çekirdeği Cortex-A53'ten güçlüdür; o sütun kart sonucu değildir.

**Hızlandırıcı ↔ CPU:** INT8 kuantalama doğruluğu korudu (FP32 ↔ INT8 macro F1 farkı ≈0,00005; aynı O1'de karar
uyumu 0,983). Hız kazancı yok: model tek başına TIDL 1,37 ms ↔ CPU 1,06 ms, canlı izlemede süreç CPU kullanımı %44,1 ↔ %40,9 (model yükleme dahil). C7x'in
nerede yardımcı olduğu ve olmadığı, kartta ölçülmüş sayılarla: aşağıdaki "Hızlandırıcı neden önemli?" tablosu.
Ölçekleme sondalarının (ADR-0025) ve geniş model denemelerinin (ADR-0026, ADR-0028) uzun anlatımı:
[docs/EK_CALISMALAR_OZET.md](docs/EK_CALISMALAR_OZET.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md),
[benchmarks/o1_2026-12-15/tidl_olcekleme/](benchmarks/o1_2026-12-15/tidl_olcekleme/OZET.md).

**O1'de 15 dakikalık dayanıklılık testi** (TIDL, kart hareketsiz): yanlış anomali alarmı 0, bellek sabit, ama
yoklamalı okumada pencerelerin %2,4'ü zaman boşluğu yüzünden geçersiz sayıldı. 2026-12-14'te isteğe bağlı FIFO
okuma kipiyle 240 s'lik testte geçersiz pencere 0, etkin örnekleme 376,6 Hz
([FIFO özeti](benchmarks/o1_2026-12-14/OZET.md)). Ayrıntılar (belirsizlik aralıkları,
sınıf bazında sonuçlar, bilimsel bulgular, sağlık katmanları, genelleme, teşhis/uyarlama, ürün modu):
[docs/SONUCLAR_AYRINTI.md](docs/SONUCLAR_AYRINTI.md).

## Hızlandırıcı neden önemli?

Dürüst cevap: **bu kadar küçük modelde (24.254 parametre, 0,94 M MAC) C7x tek çağrıda Cortex-A53 CPU'dan hızlı
değildir;** veri aktarma ve çağrı maliyeti hesabın kendisinden büyüktür. C7x'in yararı başka yerlerde görülür ve
aşağıda yalnızca kartta ölçülmüş, commit'li sayılarla gösterilir. Sınıflandırma TIDL'de yarışmanın hızlandırıcı
koşulu için çalışır; genel hız ya da CPU kazancı iddia edilmez.

| Ölçü (gerçek O1, batch 1) | TIDL (C7x) | CPU (A53) | Ne gösteriyor | Kanıt |
|---|---|---|---|---|
| Tek çağrı gecikmesi, boşta, p50 | 1,201 ms | **0,887 ms** | CPU daha hızlı | [tidl_perf.json](benchmarks/o1_2026-12-14/tidl_perf/tidl_perf.json) |
| Tek çağrı gecikmesi, boşta, ortalama (2000 tekrar) | 1,37 ms | **1,06 ms** | aynı sonuç, başka gün | [O1 README](benchmarks/o1_2026-12-11/README.md) §2 |
| Süreç CPU zamanı / çağrı, 3 çekirdek meşgul | **0,728 ms** | 1,111 ms | hesap C7x'te: çağrı başına daha az A53 zamanı | [tidl_perf.json](benchmarks/o1_2026-12-14/tidl_perf/tidl_perf.json) |
| Tek çağrı p99, 3 çekirdek meşgul | **1,564 ms** | 6,242 ms | C7x yükten az etkilenir (boşta p99 tersine: 3,23 ↔ 1,15 ms) | [tidl_perf.json](benchmarks/o1_2026-12-14/tidl_perf/tidl_perf.json) |
| Aynı iki ölçü, ertesi gün (jüri modeli satırı) | **0,7402 / 1,5430 ms** | 1,0317 / 5,5973 ms | yalıtılmış ölçümde yük altındaki üstünlük tekrarlandı | [ölçekleme OZET.md](benchmarks/o1_2026-12-15/tidl_olcekleme/OZET.md) |
| Canlı hatta çıkarım p99, yük altında, varsayılan (2026-12-17) | 3,61 ms | **2,44 ms** | yalıtılmış p99 üstünlüğü canlı hatta görülmedi | [rt_yuk/OZET.md](benchmarks/o1_2026-12-17/rt_yuk/OZET.md) |
| Canlı hat pencere işleme p99 / max, yük altında: varsayılan → sabitleme + RT | 16,78 → 11,66 / 40,72 → 14,59 ms | 14,64 → 11,14 / 37,05 → 12,14 ms | ikisi de sınırın (42,67 ms) altında; kuyruğu RT kısalttı, arka uç değil | [rt_yuk/OZET.md](benchmarks/o1_2026-12-17/rt_yuk/OZET.md) |
| Canlı hat toplam süreç CPU payı, yük altında, varsayılan | %29,5 | %29,6 | canlı hatta toplam süreç CPU payı arka uca göre değişmedi | [rt_yuk/OZET.md](benchmarks/o1_2026-12-17/rt_yuk/OZET.md) |
| Aynısı, 30 s canlı izleme, yük yok, model yükleme ve başlangıç dahil (2026-12-11) | %44,1 | %40,9 | TIDL'de düşmedi (TIDL başlatması daha ağır, bu sayıya dahil) | [cpu_kullanimi.json](benchmarks/o1_2026-12-11/cpu_kullanimi.json) |
| Eğitilmemiş ölçekleme sondaları, boşta p50 / pencere: ×2 genişlik (1,61 M MAC) · ×8 genişlik | **0,9415 · 0,9833 ms** | 1,3156 · 15,1673 ms | C7x model büyüdükçe ~1 ms'de kalır, CPU MAC ile büyür; jüri modeli kesişimin altında | [ölçekleme OZET.md](benchmarks/o1_2026-12-15/tidl_olcekleme/OZET.md), [ADR-0025](docs/adr/0025-tidl-scaling.md) |

Özetle: C7x bugün (i) çağrı başına A53 zamanını azaltır ve yük altında tek çağrının gecikme kuyruğunu (p99)
kısaltır (yalıtılmış ölçüm, iki oturum: 2026-12-14 ve 2026-12-15), (ii) daha büyük bir model için neredeyse sabit
maliyetli yer açar. Canlı hatta ise toplam CPU payı ve pencere gecikmesi arka uca göre belirgin değişmedi. Yük altında
varsayılan çalıştırma da gerçek zamanlı kaldı (R1–R3, kaçırma 0); çekirdek sabitleme + RT pencere gecikmesinin
kuyruğunu kısalttı (p99 16,78 → 11,66 / 14,64 → 11,14 ms, max 40,72 → 14,59 / 37,05 → 12,14 ms); arka uç belirleyici
değil. Eğitilmiş ×2 / ×4 genişlikli adaylar INT8 uyum kuralını geçmediği için daha büyük model eklenmedi
([ADR-0026](docs/adr/0026-wide-model-accelerator.md), [ADR-0028](docs/adr/0028-int8-calibration-grid.md)).

## Demo videosu

**Teslim videosu (v2): <https://youtu.be/hIH9HSZU5as> (YouTube, liste dışı).** 2026-12-18'de organizatörün
uzaktan erişim O1 kartında çekildi; 75 s (74,6 s), 2880×1620, tek kesintisiz çekim. Yalnızca anlatım bittikten sonraki
sessiz kuyruk sondan kırpıldı; aradaki görüntü kurgulanmadı. Türkçe anlatım sesi ve açılıp kapatılabilen altyazı
sonradan eklendi. Video uzaktan erişim oturumunun ekran kaydıdır: kart fiziksel olarak uzaktadır ve görüntüde
görünmez; kartın kimliği ekrandaki kanıt panelinde gösterilir. Karta dokunulamadığı için uyarım sensörün öz-testiyle
verildi ve hem ekranda hem anlatımda "simüle" diye belirtilir. Dayanak, organizatörün katılımcı WhatsApp
grubundaki duyurusudur (2026-12-14), aynen: "Karta uzaktan erişim sağladığınız için sensör veya kamera verilerinin
temin edilmesi fiziksel müdahale gerektiriyorsa, ilgili verileri simülasyon yoluyla oluşturabilirsiniz. Bu durumda
kullanılan verilerin simülasyon verisi olduğunu belirtmeniz yeterlidir." Duyurunun tarihli ekran görüntüsü henüz
repoda yok ([BLOCKERS B9](docs/BLOCKERS.md)). Uzaktan erişimle çekim için ayrıca organizatör ekibinin forum cevabı
([/t/1049](https://community.t3gemstone.org/t/1049), 2026-12-10), aynen: "Uzaktan erişimle demo videosu çekmeye
ilişkin herhangi bir kısıt bulunmamaktadır."

Videodaki sıra (kart kayıtları: [`benchmarks/o1_2026-12-18/demo_cekim/`](benchmarks/o1_2026-12-18/demo_cekim/),
[çekim özeti](benchmarks/o1_2026-12-18/OZET.md)):

1. **Kanıt paneli** (`kanit_171331.txt`): kart modeli device-tree'den "T3 Gemstone O1", Edge AI 11.0, model SHA'sı
   manifestle eşleşiyor, TIDL dosyaları 4/4 eşleşiyor, "Offloaded Nodes - 14, Total Nodes - 14", resmî `calistir.py`
   bu kartta 2026-12-18'de `basarili` (macro F1 0,9499, n=480, `tidl_aktif=1`), test uçuşları eğitim ve doğrulama
   uçuşlarından ayrık, uyarımın "SİMÜLE" olduğu beyanı, `denetim: TAMAM`.
2. **Canlı izleme**: kartın kendi ICM-20948'i, donanım FIFO okuma kipi açıkça seçilerek
   (`TINY_AERO_IMU_READ_MODE=fifo`; varsayılan kip `poll`, ADR-0034), TIDL çıkarımı ekranda çoğunlukla 1,7–1,8 ms;
   dinlenmede geçersiz pencere yok.
3. **ICM-20948 öz-test uyarımı** (simüle, 8 Hz, 12 s): öğren-izle katmanı uyarım açıldıktan 0,28 s sonra CİHAZ
   ANOMALİSİ alarmı verdi.
4. **Uyarım kapandı**, cihaz normale döndü.

Çekim günlüğüne göre (`take_171352.*`) 562 pencerenin hiçbiri "sensör geçersiz" değildir; ortalama çıkarım 1,75 ms.
Video mekanik arıza teşhisi değil, gerçek ICM-20948 verisinin O1'de TIDL ile gerçek zamanlı işlendiğini ve öğren-izle
katmanının sapmayı yakaladığını gösterir. Ana sinyal öğren-izle katmanının cihaz anomalisidir. Öz-test sırasında İHA
sınıflandırıcısının satırı "darbe" gösterir: masadaki kartın öz-test sinyali sınıflandırıcının eğitim alanının
dışındadır, bu yüzden oradaki sınıf etiketi anlamlı değildir ve gerçek darbe tespiti değildir.
Test verisinin avantaj sağlamadığı: bölme uçuş bazlıdır (kanıt paneli kartta test ∩ eğitim = ∅, test ∩ doğrulama = ∅
gösterir) ve videodaki canlı akış modelin hiç görmediği, kartın kendi sensöründen gelen veridir.

Önceki video (2026-12-14, 64 s, yayından kaldırıldı) yalnızca tarihçe olarak kalır: kanıt paneli yoktu;
FIFO kipinde 609 pencerede geçersiz 0, cihaz anomalisi 8 Hz'de 0,29 s, 3 Hz'de 0,28 s sonra
([2026-12-14 çekim özeti](benchmarks/o1_2026-12-14/OZET.md), `take_193452.*`).
Ayrıntı: [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md), [docs/SONUCLAR_AYRINTI.md §12](docs/SONUCLAR_AYRINTI.md).

![Gerçek O1 üzerinde canlı pano: CİHAZ ANOMALİSİ](docs/img/o1_canli_pano_cihaz_anomalisi.jpg)

*Gerçek T3 Gemstone O1 (organizatörün uzaktan erişim kartı), 2026-12-14 ilk kesintisiz demo çekiminden (`poll` kipi) bir kare. Kart
hareket etmiyor; titreşim yerine sensörün 8 Hz öz-test uyarımı açık (benzetim, ekranda mavi şeritle yazılı) ve
öğren-izle katmanı bunu CİHAZ ANOMALİSİ olarak işaretliyor. Sağdaki CNN paneli masadaki kart için teşhis değildir.
Durum makinesindeki SENSÖR GEÇERSİZ, yoklamalı okumadaki zaman boşluğundan (validator: timestamp_gap) gelir; yayımlanan
video önce aynı günün FIFO kipindeki son çekimiydi (önceki video); teslim videosu 2026-12-18 çekimidir, ikisinde de geçersiz pencere yoktur. Makine
kimliği karede gizlendi. Kanıt: [take_183342.txt](benchmarks/o1_2026-12-14/demo_cekim/take_183342.txt) (18:34:00,
skor 156.9/10.1).*

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Geliştiricinin aynı adı taşıyan önceki kişisel "Tiny-Aero" çalışması yalnızca
kavramsal referans olarak kullanıldı; kod, model ya da veri alınmadı. Başlıca katkılar: tamamı TIDL'ye derlenen küçük
bir CNN ve aynı çıkarımda hasar şiddeti başlığı (ADR-0008); uçuş bazlı bölmenin pencere bazlı bölmeye göre başarımı ne
kadar şişirdiğinin ölçülmesi; etiketsiz öğren-izle katmanı (ADR-0009); sensör öz-testiyle dürüst uzaktan demo
(ADR-0013); olumsuz sonuçların da raporlanması. Tam liste: [docs/SONUCLAR_AYRINTI.md §13](docs/SONUCLAR_AYRINTI.md).

**IMU kullanan diğer yaklaşımlardan farkı.** IMU titreşiminden arıza sınıflamak tek başına yeni değil; bu çalışmayı
ayıran şunlardır: ek sensör ya da donanım olmadan kartın kendi IMU'su kullanılır; model sıfırdan eğitilir ve
grafiğin tamamı (14/14 düğüm) hızlandırıcıda koşar; bölme pencere değil uçuş bazlıdır ve iyimser test başlığının
yanında görülmemiş motordaki (LOMO) daha düşük değer de verilir; etiketsiz öğren-izle katmanı cihazın kendi
normalinden sapmayı işaretler (kartta öz-test uyarımıyla gösterildi; başka platformda zayıf kaldı,
[LIMITATIONS md. 26](docs/LIMITATIONS.md); görülmemiş motorda sınıflandırıcıyı geçmedi, ön kayıtlı sonuç olumsuz,
[md. 34](docs/LIMITATIONS.md), [ADR-0035](docs/adr/0035-learn-monitor-unseen-motor.md)); jüri koşusu commit'li O1 referansıyla dosya dosya karşılaştırılabilir (ADR-0032); deney
kuralları sonuçtan önce yazılır ve olumsuz sonuçlar da yayımlanır.

## Kullanılan yapay zekâ araçları

Geliştirmede **Claude (Anthropic), Claude Code** kodlama ve araştırma asistanı olarak kullanıldı: kod yazımı,
deneylerin düzenlenmesi ve koşturulması, kod incelemesi ve dokümantasyon. Raporlanan tüm sayılar gerçekten
çalıştırılmış betiklerin çıktılarından gelir ve [`benchmarks/`](benchmarks/README.md) altında kayıtlıdır.

## Takım ve lisans

- **Takım:** 0rce
- **Takım Kaptanı:** sametyilmaztemel
- **Üyeler:** sametyilmaztemel
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  UAV-FD veri seti (A. Baldini, L. D'Alleva, R. Felicetti, F. Ferracuti, A. Freddi, A. Monteriù, ICUAS 2023;
  doi:10.5281/zenodo.7648996, **CC BY 4.0**; `test-seti/` bu veriden türetilmiştir ve CC BY 4.0'a tabidir) ·
  ONNX Runtime (MIT) · NumPy (BSD-3) · PyTorch (BSD-3, yalnızca eğitim) · scikit-learn ve SciPy (BSD-3,
  yalnızca eğitim/baseline) · ONNX (Apache-2.0, yalnızca dışa aktarma/derleme) · TI edgeai-tidl-tools (TI Text File
  License; yalnızca TI cihazlarında kullanım) ve tidl_tools ikilileri (TI lisansı); ikisi de yalnızca derlemede ·
  t3gemstone/examples `imu` (Apache-2.0, yalnızca register dizisi referansı; kod kopyalanmadı) ·
  DronePropA veri seti (Ismail, Elshaar, Abdallah, Quan; Data in Brief 60 (2025) 111589;
  doi:10.17632/ftdyxrr3c5.1, **CC BY 4.0**; yalnızca sıfır atış dış doğrulama için, repoda kopyası yok).
  Ayrıntı: [docs/THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).

## Terimler

- **TIDL:** TI'nin derin öğrenme hızlandırıcı yazılımı; modeli O1'deki C7x/MMA birimine derleyip orada çalıştırır.
- **INT8:** ağırlık ve ara değerlerin 8 bitlik tam sayıyla temsil edilmesi (kuantalama); hızlandırıcı bu biçimi kullanır.
- **Macro F1:** her sınıfın F1 skorunun (kesinlik ile duyarlılığın uyumlu ortalaması) eşit ağırlıkla ortalaması.
- **LOMO:** "bir motoru dışarıda bırak" çapraz doğrulaması; model bir motoru hiç görmeden eğitilip o motorda ölçülür.
- **OOF:** katlar dışı tahmin; her pencere onu eğitimde görmemiş modelle değerlendirilir.
- **AUROC:** bir skorun arızalı ile sağlamı ne kadar iyi ayırdığı; 0,5 şans düzeyi, 1,0 kusursuz.
- **ADR:** mimari karar kaydı; her önemli kararın ve deney protokolünün sonuçtan önce yazıldığı belge ([docs/adr/](docs/adr/README.md)).
- **EWMA / CUSUM:** kanıtı pencereler boyunca biriktiren alarm istatistikleri (üstel ağırlıklı ortalama / birikimli toplam); burada isteğe bağlı kip (ADR-0024).
- **Öğren-izle:** cihazın kendi normal titreşimini etiketsiz öğrenip ondan sapmayı uyarı olarak bildiren katman (ADR-0009).

**Belgeler:** [Ayrıntılı sonuçlar](docs/SONUCLAR_AYRINTI.md) · [**Teknik rapor (PDF)**](docs/TEKNIK_RAPOR.pdf) ·
[Sınırlamalar](docs/LIMITATIONS.md) · [Mimari](docs/ARCHITECTURE.md) · [Uyumluluk](docs/COMPETITION_COMPLIANCE.md) ·
[Model kartı](docs/MODEL_CARD.md) · [Deneyler](docs/EXPERIMENTS.md) · [Ek çalışmalar özeti](docs/EK_CALISMALAR_OZET.md) · [Engeller](docs/BLOCKERS.md) · [ADR](docs/adr/README.md).
