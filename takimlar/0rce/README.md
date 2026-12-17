# Tiny-Aero Edge AI

T3 Gemstone O1'in kart üstü IMU'sundan gelen titreşimi tamamen kart üzerinde inceleyip mekanik arıza belirtisini
internetsiz bildiren bir sistem sağlığı izleme uygulaması.

### Kanıt kutusu

Her satırın kanıtı repoda commit'li bir dosyadır; sayılar o dosyalardaki değerlerdir.

| Ne | Doğrulanan | Kanıt |
|---|---|---|
| Resmî jüri betiği, gerçek O1 | `olcum/calistir.py` → `basarili`, macro F1 **0,949904**, TIDL etkin (`tidl_aktif=1`), 480 örnek, `commit_disi_degisiklik: false` | [2026-12-16 `ozet.json`](benchmarks/o1_2026-12-16/resmi_calistir/ozet.json) |
| Aynı sonuç, tekrar tekrar | 3 ayrı günde 4 resmî O1 koşusu (2026-12-11 ×2, 12-14, 12-16) aynı tahminleri verdi: diğer üçü 2026-12-14 referansıyla **AYNI**, 480/480 aynı tahmin, güven farkı 0 (`scripts/sonuc_karsilastir.py`). Temiz commit koşuları 12-14 ve 12-16'dır; 2026-12-11 koşularında commit dışı değişiklik vardı (yalnız uyarı, tahminler aynı) | [12-16](benchmarks/o1_2026-12-16/resmi_calistir/karsilastirma.txt), [12-11](benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/o1_1211_vs_o1_1214.txt), [12-11 r2](benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/o1_1211r2_vs_o1_1214.txt) |
| Model | Sıfırdan bizim eğittiğimiz küçük CNN (TinyMotionNet-W), 24.254 parametre, 98 KB ONNX; hazır model yok | [Model kartı](docs/MODEL_CARD.md), [`training/`](training/) |
| Hızlandırıcı | INT8 TIDL, 1 alt-graf, **14/14 düğüm** C7x/MMA'da ("Offloaded Nodes - 14, Total Nodes - 14") | [`calistirma.log`](benchmarks/o1_2026-12-16/resmi_calistir/0rce/calistirma.log), [`allowedNode.txt`](model/tidl/allowedNode.txt) |
| Sensör | Kartın kendi ICM-20948 IMU'su (SPI), kartta 375,0 Hz ölçüldü; ek donanım yok | [`imu_ilk_okuma.txt`](benchmarks/o1_2026-12-11/imu_ilk_okuma.txt) |
| Demo videosu | Gerçek O1'de tek çekim, 64 s: <https://youtu.be/DUqiuAoEDVY>. Uzaktan erişim oturumunun ekran kaydıdır, kart görüntüde görünmez; anlatım sesi sonradan eklendi. Karta dokunulamadığı için uyarım IMU'nun öz-testidir ve ekranda "simüle" diye belirtilir | [Çekim özeti](benchmarks/o1_2026-12-14/OZET.md) |
| Yük altında gerçek zamanlılık (ADR-0031) | TIDL'de R1–R4 geçti: CPU yükü altında pencere gecikmesi p99 **11,62 ms** (çekirdek sabitleme + RT) ↔ 28,60 ms (varsayılan). Genel karar **EKSİK**: CPU'nun bir hücresi geçersiz, yeniden koşulmalı | [`rt_yuk/OZET.md`](benchmarks/o1_2026-12-16/rt_yuk/OZET.md) |
| Test ve ön kayıt | 972 otomatik test geçiyor; 34 ADR (kararlar ve sonuç görülmeden yazılmış deney kuralları; olumsuz sonuçlar da yazılı) | [TESTING.md](docs/TESTING.md), [docs/adr/](docs/adr/README.md) |

**Sınır:** eğitim tek bir kamuya açık veri setine (UAV-FD, tek drone) dayanır; görülmemiş motorda çapraz doğrulama
(LOMO) gerçek veri F1'i resmî tanımda 0,58 (test 0,925), şiddet başlığı 0,55 (test 0,802) verir; test başlıkları iyimser; sensör
zinciri v2 (ADR-0027) kart denetimini geçmedi. Hepsi: [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

![Gerçek O1 üzerinde canlı pano: CİHAZ ANOMALİSİ](docs/img/o1_canli_pano_cihaz_anomalisi.jpg)

*Gerçek T3 Gemstone O1 (organizatörün uzaktan erişim kartı), 2026-12-14 ilk kesintisiz demo çekiminden (`poll` kipi) bir kare. Kart
hareket etmiyor; titreşim yerine sensörün 8 Hz öz-test uyarımı açık (benzetim, ekranda mavi şeritle yazılı) ve
öğren-izle katmanı bunu CİHAZ ANOMALİSİ olarak işaretliyor. Sağdaki CNN paneli masadaki kart için teşhis değildir.
Durum makinesindeki SENSÖR GEÇERSİZ, yoklamalı okumadaki zaman boşluğundan (validator: timestamp_gap) gelir; yayımlanan
video aynı günün FIFO kipindeki son çekimidir ve orada geçersiz pencere yoktur. Makine
kimliği karede gizlendi. Kanıt: [take_183342.txt](benchmarks/o1_2026-12-14/demo_cekim/take_183342.txt) (18:34:00,
skor 156.9/10.1).*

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

## Bir bakışta

- **Gerçek kartta çalıştı:** yukarıdaki kanıt kutusu; 2026-12-14 koşusu `main`'in temiz klonundandır, 2026-12-16
  koşusunda model SHA'ları da eşleşti ([O1 2026-12-16 özeti](benchmarks/o1_2026-12-16/OZET.md)).
- **Gerçek veride iyi, ama iyimser:** yalnız gerçek uçuş verisinde macro F1 **0,925**; test verisine dokunmadan
  yapılan çapraz doğrulama (LOMO) daha temkinli bir beklenti veriyor (aşağıda "Güvenilirlik").
- **Dürüst donanım bulgusu:** bu küçük modelde (24 bin parametre) TIDL ortalamada CPU'dan hızlı değil (1,37 ↔ 1,06 ms; ortanca 1,20 ↔ 0,89 ms);
  ikisi de 85 ms bütçenin altında. Tek bir oturumda, çekirdekler meşgulken TIDL p99'u CPU'dan düşük çıktı
  (1,56 ↔ 6,24 ms; boşta tersine 3,23 ↔ 1,15 ms) ve çağrı başına daha az süreç CPU'su harcadı (0,73 ↔ 1,11 ms);
  hız kazancı iddiası değildir.
- **Sınırlar açık:** darbe sınıfı yarı sentetik, başka bir drone'a eğitimsiz aktarım başarısız, demo videosu
  uzaktan erişim kartının ekran kaydıdır ([YouTube](https://youtu.be/DUqiuAoEDVY)); hepsi aşağıda ve [docs/LIMITATIONS.md](docs/LIMITATIONS.md) içinde yazılı.
- **Sekiz ön kayıtlı ek çalışma (2026-12-15):** eğitim süzgecini yazılımda kopyalayan sensör zinciri öykünmede gerçek
  veri F1'ini (2 sınıf) 0,79'dan 0,90'a çıkardı (tutarlılık denetimi), ama O1'deki kart denetimini geçmedi
  (600 s'de 3 FIFO sıfırlaması + 1 okuma hatası; süreç CPU'su %68,2 ↔ `dlpf` %31,6); varsayılan `dlpf` kaldı
  ([ADR-0023](docs/adr/0023-ardupilot-sensor-chain.md), olumsuz kart sonucu). Kanıt biriktiren EWMA / CUSUM alarmı
  üç tohumda yanlış alarm bütçesine uymadı, varsayılan alarm kuralı kaldı (kart dışı;
  [ADR-0024](docs/adr/0024-evidence-accumulating-alarm.md), olumsuz sonuç). TIDL ↔ CPU ölçekleme sondaları O1'de
  ölçüldü: batch 1'de TIDL pencere başına ~1,6 MMAC'tan itibaren (×2 genişlik) ya da batch 8/32 ile CPU'yu geçiyor;
  jüri modeli (~0,94 MMAC) bu noktanın altında, batch 1'de CPU çağrı başına daha hızlı (TIDL 1,16 ↔ CPU 0,87 ms). Batch 32
  çıktıları CPU ile tutmadığı için batch 32 yalnızca hız sondasıdır; sondalar eğitilmemiştir
  ([ADR-0025](docs/adr/0025-tidl-scaling.md)).
  Bunun devamında aynı tarifle eğitilen ×2 / ×4 genişlikli modeller doğrulamada jüri tarifinden daha doğru çıktı
  (val macro F1 3 tohum ort. 0,9293 / 0,9314 ↔ 0,9186), ama INT8 TIDL emülasyonunda FP32 kararlarını ön kayıtlı
  0,99 eşiği kadar korumadı (argmax uyumu 0,9574 / 0,9767; jüri modeli 0,9922); isteğe bağlı model eklenmedi, jüri
  modeli değişmedi ([ADR-0026](docs/adr/0026-wide-model-accelerator.md), olumsuz sonuç, kart dışı). Bu sonuç
  görüldükten sonra tasarlanan sabit 6 hücreli TIDL kalibrasyon ızgarası (daha çok kalibrasyon karesi ve yinelemesi,
  kanal başına ağırlık, karma ve tam 16 bit) iki adayda da hiçbir hücrede 0,99'a ulaşmadı (en iyisi yine ADR-0026
  ayarı); model eklenmedi ([ADR-0028](docs/adr/0028-int8-calibration-grid.md), olumsuz sonuç, kart dışı). ADR-0023'ün
  kart denetimindeki sorunlara yönelik sensör zinciri v2 (boşaltma başına 4 yerine 2 `ioctl`, FIFO olay günlüğü)
  simülatörde v1 ile birebir aynı çıkışı veriyor, ama 2026-12-16 kart denetimini geçmedi: 600 s dinlenmede 6 FIFO
  sıfırlaması (`misaligned`, 146 düşen örnek), süreç CPU'su %46,65 ↔ `dlpf` %30,83 (+15,82 puan; sınır +10; v1'de
  +36,6) ve öz-test çıkış 3; varsayılan `dlpf` kalır ([ADR-0027](docs/adr/0027-sensor-chain-v2.md), olumsuz kart
  sonucu).
  Canlı IMU akışına yazılımda simüle sensör arızası (donma, kesinti, doyma, jiroskop sapması; enjekte her örnek
  `simule` etiketli) ekleyen yol benzetilmiş ICM-20948 ile (gerçek IMU verisi kullanılmadı) benzeticide ön kayıtlı kapıyı geçti, ama ARM64 konteynerdeki gerçek zamanlı kuru
  çalıştırmada ana makine zamanlamasından gelen zaman damgası boşlukları yüzünden kaldı; kart koşusu yapılmadı
  ([ADR-0029](docs/adr/0029-live-sensor-fault-injection.md), kart dışı, kuru çalıştırma olumsuz). İsteğe bağlı
  dinlenme tutarlılık izleyicisi (`TINY_AERO_CONSISTENCY=1`, varsayılan kapalı) kartta kaydedilmiş ham dinlenmenin
  700 penceresinde ve iki doğrulama IMU'sunda yanlış bayrak vermedi, 40 enjeksiyonun 40'ını 1–2 dinlenme penceresinde
  yakaladı; ama üçüncü IMU'da hiç dinlenme penceresi olmadığından ön kayıtlı kapsama koşulu sağlanmadı ve sonuç
  olumsuzdur ([ADR-0030](docs/adr/0030-rest-cross-sensor-consistency.md), kart dışı). Yük altında uçtan uca gerçek
  zamanlılık için `live`'a isteğe bağlı çekirdek sabitleme ve `SCHED_FIFO` (`--cpu-affinity`, `--rt-priority`),
  pencere işleme gecikmesi (`--latency-stats`) ve kaynak kaydı (`--resource-interval`) eklendi; bayrak verilmezse
  davranış ve özet kaydı aynıdır. Bunu kartta CPU yükü altında ölçen ön kayıtlı matris 2026-12-16'da koşuldu ve
  karar **EKSİK** çıktı: TIDL'de dört kural da geçti (yük altında sabitleme + RT ile pencere gecikmesi p99 11,62 ↔
  varsayılan 28,60 ms; uçtan uca p99 33,58 ↔ 49,43 ms), ama CPU'nun yük altındaki varsayılan hücresi geçersizdi
  (IMU o hücrede ≈ 2 kat çerçeve hızı verdi, yük erken durdu), yani sonuç yoktur, hücre yeniden koşulmalı
  ([ADR-0031](docs/adr/0031-realtime-under-load.md)). Sensör arızası (ADR-0029) ve tutarlılık (ADR-0030) kart
  adımları aynı oturumda süre nedeniyle atlandı.

| Ne | Sonuç | Kaynak |
|---|---|---|
| Resmî değerlendirme, gerçek O1, TIDL INT8 (2026-12-14, `main`'in temiz klonu) | `basarili`, macro F1 **0,9499** (480 pencere), `commit_disi_degisiklik: false` | [O1 özeti](benchmarks/o1_2026-12-14/resmi_calistir_temiz/ozet.json) |
| Gerçek veri macro F1 (normal ↔ titreşim, 320 gerçek pencere) | **0,925** (O1 TIDL ve kart dışı CPU'da aynı) | [O1 README](benchmarks/o1_2026-12-11/README.md) |
| Aynı ölçü, motor-dışarıda çapraz doğrulama (LOMO, 5 kat, 3 tohum) | tohum ortalamalarının ortancası 2 sınıf **0,73** (0,51–0,86), resmî tanım **0,58** (0,51–0,74); tohum 1 tek başına 0,74 / 0,56 | [`lomo_cnn_tohum_1_3.json`](benchmarks/dogrulama_2026-12-14/lomo_cnn_tohum_1_3.json), [`lomo_cv.json`](benchmarks/dogrulama_2026-12-12/lomo_cv.json) |
| INT8 / TIDL derleme | 1 alt-graf, **14/14 düğüm** C7x/MMA'da; TIDL ↔ CPU karar uyumu 0,983 | [O1 README](benchmarks/o1_2026-12-11/README.md) |
| Model gecikmesi, O1 (2000 tekrar, ort.) | TIDL **1,37 ms** ↔ CPU **1,06 ms**; tüm işlem hattı 13,3 / 13,0 ms | [O1 README](benchmarks/o1_2026-12-11/README.md) §2–§3 |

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
| "tekrar çalıştırılabilir ve aynı sonuçları verebilir" | Resmî `calistir.py` gerçek O1'de, TIDL ile, `main`'in temiz klonundan: ilk koşuyla aynı skor, commit dışı değişiklik yok | `basarili`; macro F1 `0.949904` (iki koşuda da); `480` örnek; dosya dosya `480`/`480` aynı tahmin, güven farkı `0` (dört O1 koşusu, `scripts/sonuc_karsilastir.py`) | [temiz klon, 2026-12-14](benchmarks/o1_2026-12-14/resmi_calistir_temiz/ozet.json), [ilk koşu, 2026-12-11](benchmarks/o1_2026-12-11/resmi_calistir/ozet.json), [dosya dosya karşılaştırma](benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/o1_1211_vs_o1_1214.json), [r2](benchmarks/dogrulama_2026-12-16/sonuc_karsilastir/o1_1211r2_vs_o1_1214.json), [2026-12-16 karşılaştırması](benchmarks/o1_2026-12-16/resmi_calistir/karsilastirma.txt) | Dört koşu da organizatörün uzaktan erişim kartında; Edge AI paketi oturumda kuruldu ([md. 1](docs/LIMITATIONS.md)) |
| "test verisi, reponun içinde ilgili dizine takım tarafından yüklenmiş olmalıdır" | `test-seti/`: yalnızca test uçuşlarından pencereler, dosya başına SHA256; eğitimden önce seçildi, model donduruldu | `480` örnek, sınıf başına `160` | [test-seti/README.md](test-seti/README.md) | Darbe sınıfı yarı sentetik; `160` darbe örneğinin `66`'sının taban penceresi sette gerçek örnek olarak da var ([md. 2](docs/LIMITATIONS.md)) |
| "hangi metrikle ölçtüğünü ve bu metriğin neden uygun olduğunu bildirir" | Macro F1, sonuçlardan önce seçildi (gerekçe "Model" başlığında); gerçek veri macro F1 hep yanında; test verisine dokunmayan LOMO çapraz doğrulaması (üç tohum) daha temkinli beklentiyi verir | O1 gerçek veri macro F1 `0.924856`; LOMO tohum ortalamalarının ortancası, 2 sınıf `0.7327`, resmî tanım `0.5765` | [O1 özeti](benchmarks/o1_2026-12-14/resmi_calistir_temiz/ozet.json), [lomo_cnn_tohum_1_3.json](benchmarks/dogrulama_2026-12-14/lomo_cnn_tohum_1_3.json) | Test başlığı tek görülmemiş motora (M4) dayanıyor ve iyimser ([md. 27](docs/LIMITATIONS.md)) |
| "hız gibi yan metrikler, Jüri Heyeti'nin değerlendirmesinde ikincil referans olarak alınır" | Resmî koşuda TIDL INT8 çıkarımı. Ayrı, tek oturumluk `tidl_perf.py` ölçümünde boşta TIDL CPU'dan hızlı değil; yalnızca çekirdekler meşgulken p99 ve çağrı başına süreç CPU'su TIDL'de düşük. Bu, canlı hatta CPU kazancı demek değil | FPS `533.798`, ort. / p95 `1.4827` / `1.5694` ms; boşta p50 TIDL `1.201` ↔ CPU `0.887` ms; meşgulken p99 `1.564` ↔ `6.242` ms, süreç CPU / çağrı `0.728` ↔ `1.111` ms | [O1 özeti](benchmarks/o1_2026-12-14/resmi_calistir_temiz/ozet.json), [OZET.md](benchmarks/o1_2026-12-14/OZET.md) | Tek oturum; genel hız ya da CPU kazancı iddia edilmez: ilk oturumdaki canlı izlemede süreç CPU'su TIDL ile düşmedi ([md. 29](docs/LIMITATIONS.md)); kartta ölçülen eğitilmemiş ölçekleme sondalarına göre jüri modeli, TIDL'in batch 1'de CPU'yu geçtiği model büyüklüğünün altında ([ADR-0025](docs/adr/0025-tidl-scaling.md)) |
| "Açık kaynaklı GitHub reposu" | Kaynak kod, model (ONNX + TIDL artefaktları `model/` içinde, dış indirme yok), kurulum ve çalıştırma adımları bu README'de; fork herkese açık, "Takım klasörü kontrolü" `main` ve `tiny-aero/dev` üzerinde yeşil | TIDL alt-graf `1`, düğüm `14` / `14` hızlandırıcıda | [calistirma.log](benchmarks/o1_2026-12-14/resmi_calistir_temiz/0rce/calistirma.log), [uyumluluk No 12, 23](docs/COMPETITION_COMPLIANCE.md) | Jüri kartında Edge AI paketi hazır olmalı; bizim oturumda kurulması gerekti ([md. 1](docs/LIMITATIONS.md)) |
| "Demo videosu" … "Kart, düzenek ve canlı çalışma anlaşılır bir biçimde gösterilmelidir" … "en az 30, en çok 90 saniye" | Gerçek O1'de tek çekim, kurgusuz; TIDL, canlı ICM-20948, FIFO kipi; uyarım ekranda "simüle" diye yazılı; [YouTube](https://youtu.be/DUqiuAoEDVY) | `64 s`; geçersiz pencere `0 / 609`; cihaz anomalisi 8 Hz'de `0.29 s`, 3 Hz'de `0.28 s` sonra | [OZET.md](benchmarks/o1_2026-12-14/OZET.md) | Uzaktan erişim oturumunun ekran kaydı, kart görüntüde görünmez; uyarım mekanik değil, sensör öz-testi ([md. 24](docs/LIMITATIONS.md)) |
| "Demo videosu" … "Yapay zekâ modelinin gerçek zamanlı olarak gerçek bir ortamda test edilişini gösterir" | Videoda: gerçek O1'de kartın canlı ICM-20948 akışıyla TIDL çıkarımı, FIFO kipi, tek çekim (`take_193452`). Videonun dışında destekleyici kanıt (videoda yok): FIFO kipli dayanıklılık testi, 15 dakikalık `poll` testi, servis + MAVLink çıkışı | Video: geçersiz pencere `0 / 609`. Videonun dışında: FIFO `2812` pencere, geçersiz `0`; `poll`: yanlış alarm `0`, tepe bellek `59.8` MB; MAVLink: `1195` çerçeve, gönderim hatası `0` | [OZET.md](benchmarks/o1_2026-12-14/OZET.md), [take_193452.jsonl.gz](benchmarks/o1_2026-12-14/demo_cekim/take_193452.jsonl.gz), [O1 README §7, §9](benchmarks/o1_2026-12-11/README.md) | Kart masada hareketsiz, fiziksel titreşim yok; `poll` kipinde pencerelerin %2,4'ü geçersiz ([md. 1](docs/LIMITATIONS.md), [md. 28](docs/LIMITATIONS.md)); canlı süzgeç zinciri eğitimdekinden farklı, eğitim süzgecini kopyalayan zincir öykünmede tutarlı, ama kart denetimini geçmedi (FIFO sıfırlamaları, CPU payı) ([md. 8](docs/LIMITATIONS.md), [ADR-0023](docs/adr/0023-ardupilot-sensor-chain.md)) |
| "Demo videosu" … "test verisi olarak sunulan içeriğin modelin başarımında bir avantaj yaratmadığını" | Bölme uçuş bazlı ve eğitimden önce sabit; videodaki akış kartın kendi sensöründen, `test-seti/`'nden değil: çekim günlüğündeki her pencere kaydında kaynak `icm20948-spi+selftest` | `609` / `609` pencere kaydı | [take_193452.jsonl.gz](benchmarks/o1_2026-12-14/demo_cekim/take_193452.jsonl.gz), [OZET.md](benchmarks/o1_2026-12-14/OZET.md), [veri kartı](docs/DATASET_CARD.md) | Öz-test sinyali eğitim alanının dışında; o sırada sınıflandırıcı etiketi teşhis değildir ([md. 3](docs/LIMITATIONS.md), [md. 24](docs/LIMITATIONS.md)) |

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S), harici çevre birimi yok. Kart düz durur; düzlem içi açı serbest, ters olabilir (ADR-0007).
- **Sensör:** kart üstü **InvenSense ICM-20948** IMU (ivmeölçer + jiroskop), SPI üzerinden `/dev/spidev0.3`.
  Ayar: ±8 g, ±2000 °/s, **375 Hz**; kartta 375,0 Hz örnekleme ölçüldü.
- **Okuma kipi:** 2026-12-18'den beri varsayılan **donanım FIFO'su** (`fifo`,
  [ADR-0034](docs/adr/0034-fifo-default-read-mode.md)); zamanlayıcıyla yoklama (`poll`) isteğe bağlıdır
  (`--imu-read-mode poll` ya da `TINY_AERO_IMU_READ_MODE=poll`). O1'de FIFO koşularında (dinlenme, yük hücreleri) geçersiz pencere 0
  (2026-12-14…17, ör. 240 s testte 0; demo çekiminde 609 pencerede 0), yoklama kipinde uzun koşularda %2,4 ve %4,0
  (2026-12-11, 2026-12-17). FIFO varsayılanı kartta yalnızca bu koşularla doğrulandı; ön kayıtlı kabul protokolü
  (`scripts/board_fifo_default_check.sh`) bekliyor ([docs/SENSOR_INTEGRATION.md](docs/SENSOR_INTEGRATION.md) §3b).
- **Sensör zinciri:** varsayılan `dlpf` (yonga DLPF'si 23,9 / 51,2 Hz). İsteğe bağlı `--sensor-chain ardupilot-1125`
  eğitim verisinin ArduPilot süzgecini (20 / 46 Hz) yazılımda kopyalar; öykünmede 0,79 → 0,90, ama 2026-12-15 kart
  denetimini geçmedi (FIFO sıfırlamaları ve okuma hatası; süreç CPU'su `dlpf`'den 36,6 puan fazla), bu yüzden
  isteğe bağlı kalır ([ADR-0023](docs/adr/0023-ardupilot-sensor-chain.md), [§5b](docs/SENSOR_INTEGRATION.md)).
  Daha ucuz G/Ç'li v2 uygulaması (`TINY_AERO_CHAIN_IMPL=v2`) simülatörde v1 ile bit düzeyinde aynı, ama 2026-12-16
  kart denetimini de geçmedi (6 FIFO sıfırlaması; süreç CPU'su `dlpf`'den 15,82 puan fazla)
  ([ADR-0027](docs/adr/0027-sensor-chain-v2.md), [O1 2026-12-16](benchmarks/o1_2026-12-16/OZET.md)).
- **Kart denetimleri (2026-12-16):** `sudo bash scripts/board_pending.sh --randevu-2saat` ile ADR-0027 (geçmedi) ve
  ADR-0031 (EKSİK) koşuldu; ADR-0029 ve ADR-0030 süre nedeniyle atlandı. Kalanlar aynı betikle
  (`sudo bash scripts/board_pending.sh --randevu-2saat --skip-chain-v2`; ADR-0027 tek deneme kuralı gereği yeniden
  koşulmaz, betik onu varsayılan olarak atlar) ya da tek tek koşulur:
  `sudo bash scripts/board_rt_load_check.sh` (~20 dk; ADR-0031 yeniden koşusu),
  `scripts/board_sensor_fault_check.sh`, `scripts/board_consistency_check.sh`; önce
  `sudo bash scripts/remote_session.sh --setup`. Bilgisayardan bitiş
  `bash scripts/wait_board_done.sh <ssh-hedefi>` ile beklenir ([docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) §0.7).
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
  `inject-dropout`, `inject-saturate`, `inject-gyro-drift`; ADR-0029, kartta denenmedi) ve dinlenmede ivme ↔ jiroskop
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
uyumu 0,983). Hız kazancı yok: model tek başına TIDL 1,37 ms ↔ CPU 1,06 ms, süreç CPU kullanımı %44,1 ↔ %40,9. Bu kadar
küçük bir modelde hızlandırıcıya veri aktarma ve çağrı maliyeti hesaplamanın kendisinden büyüktür; TIDL yarışmanın
hızlandırıcı kullanımı koşulu için kullanılır, genel hız ya da CPU kazancı iddia edilmez. 2026-12-14'teki tek ölçümde 3 yük
süreciyle çekirdekler meşgulken TIDL p99 1,56 ↔ CPU 6,24 ms, süreç CPU'su / çağrı 0,73 ↔ 1,11 ms çıktı; ortanca yine
CPU lehine (1,27 ↔ 1,05 ms) (tek oturum; boşta p99 tersine 3,23 ↔ 1,15 ms; 30 s canlı izlemede toplam süreç CPU
payında kazanç yok, bu yüzden kazanç iddiası değildir;
[tidl_perf.json](benchmarks/o1_2026-12-14/tidl_perf/tidl_perf.json)). Daha büyük modellerde ya da batch'te TIDL'in
CPU'yu geçip geçmediğini ölçen ön kayıtlı, eğitilmemiş sondalar (genişlik ×1–×8 × batch 1/8/32) 2026-12-15'te
O1'de ölçüldü: TIDL çağrı başına ~1 ms'de neredeyse sabit, CPU MAC ile büyüyor. Batch 1'de kesişim ×2'de
(1,61 MMAC/pencere: TIDL 0,94 ↔ CPU 1,32 ms; ×8'de 0,98 ↔ 15,17 ms); jüri modeli (0,94 MMAC) altında kalıyor
(TIDL 1,16 ↔ CPU 0,87 ms). Batch 8/32'de TIDL her genişlikte pencere başına kazanıyor, ama batch 32 çıktıları CPU ile tutmuyor
(argmax uyumu 0,50–0,75), bu yüzden batch 32 yalnızca hız sondasıdır. Doğruluk iddiası yoktur
([ADR-0025](docs/adr/0025-tidl-scaling.md), [benchmarks/o1_2026-12-15/tidl_olcekleme/](benchmarks/o1_2026-12-15/tidl_olcekleme/OZET.md)). Eğitilmiş
×2 / ×4 genişlikli adaylar ön kayıtlı INT8 emülasyon uyumu kuralını (≥ 0,99) geçmedi (0,9574 / 0,9767), bu yüzden
hızlandırıcıyı haklı çıkaran bir model eklenmedi ([ADR-0026](docs/adr/0026-wide-model-accelerator.md)); sonradan
denenen 6 hücreli kalibrasyon ızgarası da bunu değiştirmedi ([ADR-0028](docs/adr/0028-int8-calibration-grid.md)).

**O1'de 15 dakikalık dayanıklılık testi** (TIDL, kart hareketsiz): yanlış anomali alarmı 0, bellek sabit, ama
yoklamalı okumada pencerelerin %2,4'ü zaman boşluğu yüzünden geçersiz sayıldı. 2026-12-14'te isteğe bağlı FIFO
okuma kipiyle 240 s'lik testte geçersiz pencere 0, etkin örnekleme 376,6 Hz
([FIFO özeti](benchmarks/o1_2026-12-14/OZET.md)). Ayrıntılar (belirsizlik aralıkları,
sınıf bazında sonuçlar, bilimsel bulgular, sağlık katmanları, genelleme, teşhis/uyarlama, ürün modu):
[docs/SONUCLAR_AYRINTI.md](docs/SONUCLAR_AYRINTI.md).

## Demo videosu

**Video 2026-12-14'te çekildi (64 s, tek çekim, kurgusuz; anlatım sesi sonradan ayrı ses kanalı olarak eklendi,
görüntü değiştirilmedi): <https://youtu.be/DUqiuAoEDVY> (YouTube, liste dışı).** Organizatörün uzaktan erişim
kartında çekildi ve uzaktan erişim oturumunun ekran kaydıdır: kart fiziksel olarak uzaktadır ve görüntüde görünmez;
kartın kimliği ekrandaki model sürümü, TIDL derleyici raporu ve commit ile gösterilir. Karta dokunulamadığı için
uyarım sensörün öz-testiyle verildi ve ekranda "simüle" diye yazılıdır. Dayanak, organizatörün katılımcı WhatsApp
grubundaki duyurusudur (2026-12-14), aynen: "Karta uzaktan erişim sağladığınız için sensör veya kamera verilerinin
temin edilmesi fiziksel müdahale gerektiriyorsa, ilgili verileri simülasyon yoluyla oluşturabilirsiniz. Bu durumda
kullanılan verilerin simülasyon verisi olduğunu belirtmeniz yeterlidir." Duyurunun tarihli ekran görüntüsü henüz
repoda yok ([BLOCKERS B9](docs/BLOCKERS.md)). Video mekanik arıza teşhisi değil, gerçek ICM-20948
verisinin O1'de TIDL ile gerçek zamanlı işlendiğini ve öğren-izle katmanının sapmayı yakaladığını gösterir: çekim
günlüğünde cihaz anomalisi 8 Hz uyarımda 0,29 s, 3 Hz'de 0,28 s sonra başladı, her uyarım kapanınca bitti, dinlenmede
cihaz alarmı olmadı ([çekim özeti](benchmarks/o1_2026-12-14/OZET.md), `take_193452.*`). Çekim donanım FIFO okuma
kipindedir (`TINY_AERO_IMU_READ_MODE=fifo`): 609 pencerenin hiçbiri "sensör geçersiz" değildir (aynı gün `poll` kipli
ilk çekimde 236'sı geçersizdi). Ana sinyal öğren-izle katmanının cihaz anomalisidir. Öz-test sırasında İHA
sınıflandırıcısının satırı "darbe" gösterir: masadaki kartın öz-test sinyali sınıflandırıcının eğitim alanının
dışındadır, bu yüzden oradaki sınıf etiketi anlamlı değildir ve gerçek darbe tespiti değildir.
Test verisinin avantaj sağlamadığı: bölme uçuş bazlıdır ve videodaki canlı akış modelin hiç görmediği veridir.
Ayrıntı: [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md), [docs/SONUCLAR_AYRINTI.md §12](docs/SONUCLAR_AYRINTI.md).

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
[LIMITATIONS md. 26](docs/LIMITATIONS.md)); jüri koşusu commit'li O1 referansıyla dosya dosya karşılaştırılabilir (ADR-0032); deney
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
[Model kartı](docs/MODEL_CARD.md) · [Deneyler](docs/EXPERIMENTS.md) · [Engeller](docs/BLOCKERS.md) · [ADR](docs/adr/README.md).
