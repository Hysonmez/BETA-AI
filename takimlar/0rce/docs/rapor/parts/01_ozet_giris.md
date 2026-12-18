## 1. Özet ve giriş

**Özet.** Bu çalışma, T3 Gemstone O1 (TI AM67A) kartının üzerindeki ICM-20948 IMU'sundan gelen 6 eksenli ivme ve
açısal hız verisinde mekanik titreşim ve darbe anomalilerini tamamen kart üzerinde tespit etmeyi amaçlar. Sistem
pasiftir: kontrol komutu üretmez, yalnızca olay durumu ve kayıt üretir. Yöntem olarak 375 Hz'de 128 örneklik
pencereler üzerinde çalışan, sıfırdan eğitilmiş küçük bir zamansal CNN (TinyMotionNet, ONNX'te 24.254 parametre;
`model/manifest.json`) kullanılmış ve TIDL derleyicisiyle INT8'e derlenmiştir. Modelin üzerinde sağlık skoru,
açıklama, bilinmeyen örüntü ve "öğren ve izle" katmanları çalışır. Eğitim ve değerlendirme, gerçek altı rotorlu
İHA uçuşlarından oluşan UAV-FD veri setinde uçuş bazlı bölmeyle yapılmıştır; darbe pencereleri ise gerçek
pencerelere modellenmiş şok eklenerek üretilmiştir (yarı sentetik). Dondurulmuş model test setinde, ARM64
sunucuda CPU FP32 ile 3 sınıflı macro F1 0,950 vermiştir (`benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`).
Darbe sınıfı yarı sentetik olduğundan, yalnızca gerçek uçuş verisinden oluşan normal ↔ titreşim alt kümesindeki
macro F1 0,925 ana sonuçla birlikte ve öncelikli olarak raporlanır (aynı dosya). x86 TIDL INT8 emülasyonunda macro F1 0,9499 ve
FP32 ile argmax uyumu 0,983'tür (`benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_sonuc.json`).
Sistem 2026-12-11'de organizatörün uzaktan erişim laboratuvarındaki **gerçek bir O1 kartında** çalıştırılmıştır:
resmî `olcum/calistir.py` TIDL etkin (`tidl_aktif` 1) olarak `basarili` vermiş, macro F1 0,9499, gerçek veri macro
F1 0,9249, model çıkarımı ortalama 1,47 ms olmuştur (`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json`). Kartta
iki olumsuz bulgu da ölçülmüştür: bu küçük modelde TIDL, CPU'dan hızlı değildir (1,37 ↔ 1,06 ms) ve 15 dakikalık
testte yoklamalı sensör okuması pencerelerin %2,4'ünü geçersiz kılmıştır (Bölüm 4.8). Test başlığı tek bir
görülmemiş motora dayanır; test verisine dokunmadan yapılan bir-motor-dışarıda çapraz doğrulamada gerçek veri F1
ortancası resmî tanımla 0,56, 2 sınıf görünümüyle 0,74'tür, yani 0,925 beklenen genellemeyi iyimser gösterir
(ADR-0020, Bölüm 4.9). Başka bir dört rotorlu araçta (DronePropA) hiç eğitim yapılmadan yapılan ön kayıtlı dış
doğrulamada sınıflandırıcı şans düzeyinde kalmıştır (pencere AUROC 0,475 / 0,481); sensör zinciri eşlenerek
tekrarlandığında da sonuç değişmemiştir (0,449; ADR-0018, ADR-0019, Bölüm 4.7). Sekiz ön kayıtlı ek çalışma ve yük altında
gerçek zamanlılık ön kaydı (ADR-0031) Bölüm 4.12'dedir: eğitim süzgecini kopyalayan sensör zinciri öykünmede gerçek veri F1'ini (2 sınıf) 0,79'dan 0,90'a
çıkarmış (tutarlılık denetimi), ama O1'deki kart denetimini FIFO sıfırlamaları ve süreç CPU'su yüzünden geçememiştir;
varsayılan değişmemiştir. Kanıt biriktiren alarm kuralları üç tohumda yanlış alarm bütçesine uymamıştır (kart dışı).
O1'de ölçülen eğitilmemiş TIDL ölçekleme sondalarında TIDL, batch 1'de ancak pencere başına ~1,6 MMAC'tan itibaren
ya da batch'le CPU'yu geçmektedir; jüri modeli (~0,94 MMAC) bu noktanın altındadır. Aynı tarifle eğitilen ×2 / ×4
genişlikli modeller doğrulamada daha doğrudur (val macro F1 3 tohum ort. 0,9293 / 0,9314 ↔ 0,9186), ama INT8 TIDL
emülasyonunda FP32 kararlarıyla uyumları (0,9574 / 0,9767) ön kayıtlı 0,99 eşiğinin altında kalmıştır; geniş model
eklenmemiş, jüri modeli değişmemiştir (ADR-0026, kart dışı, olumsuz). Bu sonuç görüldükten sonra tasarlanan sabit
6 hücreli TIDL kalibrasyon ızgarasında (daha çok kalibrasyon karesi ve yinelemesi, kanal başına ağırlık, karma ve tam
16 bit) da hiçbir hücre 0,99'a ulaşmamış, en iyisi yine ADR-0026 ayarı olmuştur (ADR-0028, kart dışı, olumsuz).
Kart denetimindeki sorunlara yönelik sensör
zinciri v2 simülatörde v1 ile birebir aynı çıkışı verir, ama 2026-12-16 kart denetimini de geçememiştir: 600 s'de
6 FIFO sıfırlaması ve `dlpf`'ye göre +15,82 puan süreç CPU'su (sınır +10); varsayılan `dlpf` kalmıştır (ADR-0027). Canlı IMU akışına yazılımda simüle sensör arızası ekleyen yol benzetilmiş ICM-20948 ile (gerçek IMU verisi kullanılmadan) benzeticide ön kayıtlı kapıyı
geçmiş, ARM64 konteynerdeki gerçek zamanlı kuru çalıştırmada ana makine zamanlamasından gelen zaman damgası boşlukları
yüzünden kalmıştır; 2026-12-17'de kartta da kalmıştır: dört simüle arızanın dördü doğru nedenle yakalanmış, ama dinlenmede örnek kaybından gelen zaman damgası boşlukları yanlış sensör alarmı vermiştir (ADR-0029); 2026-12-18'de FIFO okuma kipiyle yeniden koşulduğunda dinlenmede geçersiz pencere hiç oluşmamış, ama tek bir FIFO tampon sıfırlaması yüzünden kapı yine kalmıştır (ADR-0034). İsteğe bağlı dinlenme tutarlılık izleyicisi ölçülebildiği yerde
yanlış bayrak vermemiş ve 40 enjeksiyonun 40'ını yakalamıştır, ama ön kayıtlı üç IMU kapsama koşulu sağlanmadığı için
sonuç olumsuzdur; izleyici varsayılan olarak kapalıdır (ADR-0030). Yük altında uçtan uca gerçek zamanlılık için
isteğe bağlı çekirdek sabitleme ve `SCHED_FIFO` eklenmiş, bunu kartta CPU yükü altında ölçen matris ön kayda
alınmış ve 2026-12-16'da koşulmuştur: TIDL'de dört kural da geçmiştir (yük altında pencere gecikmesi p99 RT ile
11,62 ms, varsayılanda 28,60 ms), ama CPU'nun bir gerekli hücresi geçersiz olduğu için ön kayıtlı karar EKSİK'tir,
yani sonuç yoktur (ADR-0031). Aynı oturumda resmî koşu yine `basarili` olmuş ve önceki O1 koşusuyla dosya dosya
aynı çıkmıştır (480/480; ADR-0032). 2026-12-17'deki yeniden koşu ise aynı kurallarla GEÇTİ kararı vermiştir (8/8 hücre
geçerli; yük altında pencere gecikmesi p99 TIDL 16,78 → 11,66 ms, CPU 14,64 → 11,14 ms, varsayılan → sabitleme + RT);
2026-12-16 kararı değişmez. Aynı gün resmî koşu beşinci kez aynı sonucu vermiş, hareketsiz kartta 45,9 dakikalık
öğren-izle koşusunda anomali olayı görülmemiştir (pencerelerin %4,0'ı ise örnek kaybı yüzünden `SENSOR_INVALID`).

### 1.1 Problem ve motivasyon

İnsansız hava araçlarında, robotlarda ve döner makinelerde pervane ya da rotor hasarı, dengesizlik ve darbeler
çoğunlukla önce titreşim örüntüsünde görünür (`README.md`, "Problem ve kullanım senaryosu"). Bu örüntüyü sürekli
izlemek için kartın kendi üzerindeki ICM-20948 IMU'su kullanılır; harici çevre birimi gerekmez (`README.md`,
"Donanım düzeneği").

Bu projede izleme **pasif** olarak tanımlanmıştır: sistem aktüatör sürmez, araç kontrolüne müdahale etmez;
yalnızca anomali olasılığı, olay durumu (NORMAL / SUSPECTED_ANOMALY / ANOMALY / SENSOR_INVALID / UNKNOWN /
DEGRADED) ve yapılandırılmış olay kaydı üretir (`README.md`). Model kartına göre sistem uçuş kontrolü,
otonom müdahale ya da güvenlik açısından kritik kararlar için kullanılamaz (`docs/MODEL_CARD.md`, "Kullanım amacı").

Hesaplamanın uçta, yani kart üzerinde yapılmasının gerekçeleri şunlardır (`README.md`):

| Gerekçe | Açıklama |
|---|---|
| Gecikme | 375 Hz akışta her 85 ms'de bir pencere değerlendirilir; buluta gidiş-dönüş bu bütçeyi garanti edemez. |
| Bağlantı | Sahadaki araçta sürekli internet yoktur; sistem kurulumdan sonra çevrimdışı çalışır. |
| Bant genişliği ve gizlilik | Ham 375 Hz × 6 kanal veri dışarı gönderilmez, yalnızca olaylar kaydedilir. |
| Kaynak | Model 98 KB'lık bir ONNX dosyasıdır; 14/14 düğüm TIDL'ye atanır (derleyici raporu, `benchmarks/dogrulama_2026-12-09/tidl_karisik_hassasiyet.json`; gerçek O1'de TIDL günlüğüyle doğrulandı, `benchmarks/o1_2026-12-11/resmi_calistir/0rce/calistirma.log`). |

Örnekleme hızının seçimi de problemle doğrudan ilişkilidir: rotorun 1× bileşeni yaklaşık 100–108 Hz'dedir ve
100 Hz örneklemede kaybolur. Doğrulama verisinde (E03 yapılandırması) macro F1 100 Hz'de 0,686, 375 Hz'de
0,982'dir (`docs/EXPERIMENTS.md`, E-RATE).

### 1.2 Katkılar

Aşağıdaki katkılar bu projede tasarlanıp ölçülmüştür; literatürde ilk olma iddiası yoktur (`README.md`, "Bu
yarışmadaki katkı").

1. Kart üstü IMU için 375 Hz'de çalışan, derleyici raporuna göre tamamı (14/14 düğüm) TIDL'ye derlenen küçük bir
   CNN ve aynı çıkarımda ek maliyetsiz bir hasar şiddeti başlığı (yok / hafif / ağır). Şiddet başlığı, hiç
   görülmemiş M4 motorunda tek seferlik testte macro F1 0,801 vermiştir (`docs/adr/0008-damage-severity-head.md`,
   `benchmarks/dogrulama_2026-12-09/hasar_siddeti_test_tek_sefer.json`).
2. Uçuş bazlı bölmenin, rastgele pencere bölmesine göre başarımın ne kadar şiştiğini gösteren deney: RandomForest
   0,946 → 0,641, küçük CNN 0,959 → 0,775 (ikili görev, test dışı 14 uçuşta 5 katlı çapraz doğrulama, havuzlanmış katlar dışı tahmin;
   `benchmarks/dogrulama_2026-12-09/hipotezler_h2_h5.json`).
3. Montaja dayanıklılığın önceden yazılmış bir kuralla model seçimine katılması. Seçilen yapılandırma
   (E08yfw) 3 tohum ortalamasıyla temiz 0,919 / ters montaj 0,914 / düzlem içi döndürme + ters 0,915 doğrulama
   macro F1 vermiştir; düz montajda daha yüksek skorlu aday (E05dc, 0,987) kuralı geçemediği için seçilmemiştir
   (`docs/EXPERIMENTS.md`, "Final model seçimi"; `docs/adr/0007-mounting-constrained-robustness.md`,
   `benchmarks/dogrulama_2026-12-09/dayaniklilik.json`).
4. Makinenin normalini etiketsiz öğrenen "öğren ve izle" katmanı ve modelin üzerinde sağlık, açıklama ve
   bilinmeyen örüntü katmanları; hepsinin doğrulama protokolleri sonuçlardan önce yazılmıştır (ADR-0009'daki
   sonradan yapılan seçim kuralı değişikliği için bkz. Bölüm 1.3)
   (`docs/adr/0009-device-baseline-learning.md`, `benchmarks/dogrulama_2026-12-09/ogren_izle_cihaz_tabani.json`).
5. Kartı olmayan bir katılımcı için uzaktan erişim kartında dürüst bir demo tasarımı: sensörün kendi öz-testiyle
   uyarım, kod düzeyinde zorunlu etiketleme ve otomatik prova. Akış gerçek O1'de prova edilmiştir: öz-test tepkisi
   ivmede ~437–533 mg, cihaz anomalisi 0,60–0,92 s'de yakalanmış, dinlenmede yanlış cihaz-anomalisi bölümü 0'dır
   (`docs/adr/0013-remote-board-demo.md`, `benchmarks/o1_2026-12-11/oturum_olcumleri/rehearsal_ozet.json`).
6. Başarısız ya da eşik altı kalan ön kayıtlı denemelerin de raporlanması: arızalı motor konumu araştırması
   ortalama macro F1 0,561 ile önceden konan 0,6 eşiğinin altında kalmış ve ürüne eklenmemiştir
   (`docs/adr/0011-fault-isolation-research.md`, `benchmarks/dogrulama_2026-12-09/ariza_izolasyonu.json`);
   "n pencerenin k'sı" oylamalı alarm seçim verisinde fayda göstermemiş, kural gereği test koşulmamıştır
   (ADR-0017, `alarm_oylama_secim.json`); başka bir drone'a sıfır atış aktarım, sensör zinciri eşlendiğinde de
   şans düzeyinde kalmıştır (ADR-0018, ADR-0019, Bölüm 4.7); test başlığı bir-motor-dışarıda aralığın üstündedir
   ve alarm kuralı katlar dışında çok yanlış alarm verir (ADR-0020, Bölüm 4.9); üç tohumlu tekrarda EWMA / CUSUM
   dahil hiçbir alarm kuralı bütçeye uymamış, varsayılan değişmemiş ve test koşulmamıştır (ADR-0024, Bölüm 4.12);
   FP32'de daha doğru olan geniş modeller ön kayıtlı INT8 uyum kuralını, sonradan denenen kalibrasyon ızgarasında
   da geçememiş, eklenmemiştir (ADR-0026, ADR-0028, Bölüm 4.12); sensör arızası enjeksiyonu ARM64 kuru
   çalıştırmada kapıdan kalmış, dinlenme tutarlılık izleyicisi kapsama koşulu yüzünden olumsuz çıkmıştır
   (ADR-0029, ADR-0030, Bölüm 4.12);
   gerçek O1'de TIDL bu modelde hız kazancı sağlamaz (Bölüm 4.8).

**Değerlendirme ölçütlerine göre kanıt.** Organizatörün değerlendirme sayfası (2026-12-15'te okundu) puanlı ya da
ağırlıklı bir ölçüt listesi vermez; sayfadaki her hüküm için en güçlü kanıt, sayı, kaynak dosya ve sınır README'deki
"Değerlendirme ölçütlerine göre kanıt" tablosundadır. Her sayının aynı satırda kaynak gösterilen dosyada birebir geçtiğini ve
alıntıların sayfanın repodaki arşiv kopyasında (`docs/kaynaklar/`) geçtiğini `scripts/check_evidence_map.py` denetler.
Sayfadaki "Demo videosu" hükümleri için videoda görünen kanıt ile videonun dışındaki destekleyici ölçümler ayrı yazılır. Özetle: yeniden çalıştırılabilirlik için `main`'in temiz klonundan
gerçek O1'de `basarili`, macro F1 0,949904, ilk koşuyla aynı (Bölüm 4.8); metrik macro F1, yanında gerçek veri macro
F1 0,9249 ve test verisine dokunmayan üç tohumlu LOMO beklentisi 2 sınıf görünümüyle 0,7327, resmî
tanımla 0,5765 (Bölüm 4.11); yan metrikler O1'de ölçüldü,
hız kazancı iddia edilmez (Bölüm 4.8); teslim demo videosu (2026-12-18) gerçek O1'de tek çekim, 75 s; başta kartın
kimliğini, modeli ve test uçuşlarının eğitim/doğrulamadan ayrık olduğunu gösteren kanıt paneli (`denetim: TAMAM`),
sonra FIFO kipinde 562 pencerede geçersiz 0 ve simüle öz-test uyarımından 0,28 s sonra cihaz anomalisi
(Bölüm 4.8, 5.5).

### 1.3 Kapsam ve dürüstlük ilkeleri

**Ön kayıtlı protokoller.** Model seçim kuralı (ADR-0006), montaja göre kısıtlı dayanıklılık şartı (ADR-0007),
hasar şiddeti başlığı (ADR-0008), cihaz tabanı (ADR-0009), güven kalibrasyonu (ADR-0010), arıza izolasyonu
araştırması (ADR-0011), olay düzeyi değerlendirme (ADR-0015), alarm kalıcılığı (ADR-0016), oylamalı alarm
(ADR-0017), dış doğrulama (ADR-0018, ADR-0019), alan içi istatistiksel sağlamlık (ADR-0020), genelleme denemeleri
(ADR-0021, ADR-0022), yazılım sensör zinciri (ADR-0023), kanıt biriktiren alarm (ADR-0024), TIDL ölçekleme
(ADR-0025), geniş model (ADR-0026), sensör zinciri v2 (ADR-0027), canlı sensör arızası enjeksiyonu (ADR-0029) ve
dinlenme tutarlılığı (ADR-0030) ile yük altında gerçek zamanlılık (ADR-0031) ilgili deneylerin
sonuçları görülmeden yazılmıştır; INT8 kalibrasyon ızgarası (ADR-0028) ADR-0026'nın olumsuz sonucundan sonra
tasarlanmış bir takiptir ve yalnızca G1–G5 hücreleri sonuçlarından önce yazılmıştır (derlemelerin commit'ten sonra koşulduğu yalnızca dosya
zamanlarıyla desteklenir; ADR-0028 "Plandan sapmalar" 4) (G0, sonucu bilinen ADR-0026
ayarının yeniden üretimidir); her belge bunu tarihiyle belirtir
(`docs/adr/`). ADR-0009'un seçim kuralı, eğitim (ve doğrulama) sonuçları görüldükten sonra ama hiçbir gömme (embedding)
test koşusundan önce değiştirilmiştir; değişiklik belgede açıkça kayıtlıdır
(`docs/adr/0009-device-baseline-learning.md`). Kart günü uyarlaması (ADR-0012) jüri modelini dondurur ve uyarlanmış bir demo modelinin test
setinde değerlendirilmesini yasaklar. Uzaktan demo kararı (ADR-0013) uyarımın fiziksel olmadığını ve her zaman
etiketlenmesi gerektiğini tanımlar.

**Testin bir kez kullanılması.** Model seçimi ve eşikler yalnızca eğitim/doğrulama verisiyle belirlenmiştir.
Test seti, model dondurulduktan sonra değerlendirilmiştir ve sonucu hiçbir seçim ya da eşik kararında
kullanılmamıştır. Test verisine yapılan tüm erişimler tarihleriyle erişim kaydında tutulur
(`docs/EXPERIMENTS.md`, "Test seti erişim kaydı"):

| Tarih | Erişim | Not |
|---|---|---|
| 2026-12-09 | Seçilmemiş, önceden elenmiş E03 modeli; resmî betik uyumluluk denemesi (macro F1 0,9459) | Dondurmadan önceki tek erişim; hiçbir kararda kullanılmadı |
| 2026-12-09 | Final v1 model, resmî betik (ARM64 CPU, x86 TIDL emülasyonu) | Ön kayıtlı final değerlendirme |
| 2026-12-10 | Hasar şiddeti başlığı, test uçuşları (ADR-0008) | Tek sefer |
| 2026-12-10 | Cihaz tabanı ("öğren ve izle"), test uçuşları (ADR-0009) | Tek sefer |
| 2026-12-10 | v2 model, resmî betik; güven kalibrasyonu yalnızca raporlama (ADR-0010) | Sınıflandırma v1 ile aynı |
| 2026-12-11 | Olay düzeyi (ADR-0015) ve alarm kalıcılığı (ADR-0016), test uçuşları | Her biri tek çalıştırma |
| 2026-12-11 | Dondurulmuş v2 model, gerçek O1'de resmî betik (TIDL) | Jüri yolunun kartta doğrulanması; ilk deneme betik yolu hatasıyla sonuç üretmedi, sonraki iki koşu aynı sonuç |
| 2026-12-13 | Değişiklik sonrası denetim, resmî `degerlendir.sh` (Mac, CPU; O1 değil) | Yalnızca sonucun değişmediğini doğrulamak için (0,949951); hiçbir kararda kullanılmadı |
| 2026-12-13 | Test tahminlerinin uçuş dökümü (ADR-0022 C) | Yeni çıkarım yok; yalnızca mevcut `tahminler.csv` dosyaları okundu; tanımlayıcı |
| 2026-12-14 | Dondurulmuş v2 model, gerçek O1'de `main`'in temiz klonundan resmî betik (TIDL) | `basarili`, 0,949904, `commit_disi_degisiklik: false`; jüri yolunun yeniden doğrulanması, hiçbir kararda kullanılmadı |

ADR-0017, ADR-0020, ADR-0021, ADR-0023, ADR-0024, ADR-0025, ADR-0026, ADR-0027, ADR-0028, ADR-0029, ADR-0030, ADR-0031 ve ADR-0033 test verisine dokunmamıştır (ADR-0024'ün tek seferlik
test geçişi, kuralı geçmediği için çalıştırılmamıştır); ADR-0018 ve ADR-0019 UAV-FD test uçuşlarını kullanmaz.

**Ayrımlar.** Raporda doğrulama ve test sonuçları, gerçek ve yarı sentetik (darbe) veriler, simülasyon ve
ölçüm, ARM64 sunucu / x86 emülasyonu ve O1 kartı her yerde ayrı belirtilir. Darbe sınıfının test F1'i (1,000)
aynı şok üretecinden gelen örneklere dayandığı için bir üst sınır olarak okunmalıdır; 160 test darbesinin 66'sı
aynı gerçek taban pencereyi paylaşır (`README.md`, "Sonuçlar").

**Gerçek O1'de doğrulananlar ve doğrulanmayanlar.** 2026-12-11 oturumunda (uzaktan erişim kartı, kart masada
hareketsiz) TIDL bölümlemesi (14/14 düğüm), C7x ve CPU gecikmesi, resmî `calistir.py`'nin `basarili` vermesi, numpy
varlığı, `/dev/spidev0.3` ve root erişimi, ICM-20948 öz-test tepkisinin büyüklüğü, servis + MAVLink ve 15 dakikalık
dayanıklılık ölçülmüştür (`benchmarks/o1_2026-12-11/`). 2026-12-14 oturumunda resmî betik `main`'in temiz
klonundan yeniden `basarili` verdi (`commit_disi_degisiklik: false`), FIFO okuma kipi ve demo çekimi kartta
çalıştı (`benchmarks/o1_2026-12-14/`). 2026-12-15 oturumunda yazılım sensör zincirinin kart denetimi (ADR-0023;
kural 2 geçmedi) ve TIDL ölçekleme sondaları (ADR-0025) ölçüldü (`benchmarks/o1_2026-12-15/`). 2026-12-16
oturumunda resmî betik yine `basarili` verdi ve sonuç karşılaştırıcısına göre 2026-12-14 koşusuyla AYNI çıktı
(480/480); sensör zinciri v2 kart denetimi (ADR-0027) geçmedi ve yük altında gerçek zamanlılık matrisi (ADR-0031)
EKSİK karar verdi (`benchmarks/o1_2026-12-16/`). 2026-12-17 oturumunda resmî betik yine AYNI çıktı, ADR-0031 yeniden
koşusu GEÇTİ, ADR-0029 kart kapısı KALDI, ADR-0030 kart betiği (bilgi) 0 bayrak verdi ve 45,9 dakikalık yanlış alarm
ölçümünde anomali olayı 0 oldu (`benchmarks/o1_2026-12-17/`). 2026-12-18 oturumunda resmî betik yine AYNI çıktı ve
FIFO'yu varsayılan okuma kipi yapan ön kayıtlı kabul protokolü (ADR-0034) KALDI: ADR-0029 kapısının FIFO ile yeni
koşusu dinlenmenin "sonra" fazındaki 1 tampon sıfırlaması yüzünden kaldı (geçersiz pencere 0), 30 dakikalık FIFO
dinlenme öğren-izle koşusu geçti (21.093 pencerede geçersiz 0, alarm 0); ön kayıt gereği varsayılan yeniden `poll`
oldu; aynı oturumda teslim demo videosu FIFO açıkça seçilerek çekildi (`benchmarks/o1_2026-12-18/`). Hâlâ doğrulanmayanlar (`docs/LIMITATIONS.md`, madde 1, 3,
8, 10, 14, 28, 32 ve 33):

- sensör filtrelerinin titreşim altındaki gerçek davranışı (kart hareketsizdi; yalnızca öykünme, Bölüm 4.9; eğitim
  süzgecini kopyalayan yazılım zinciri ve v2 uygulaması (ADR-0027) kart denetimlerini geçmediği için varsayılan
  değildir, Bölüm 4.12);
- daha büyük, eğitilmiş bir modelin TIDL'deki davranışı (ADR-0025 sondaları eğitilmemiştir; batch 32 TIDL çıktıları
  CPU ile tutmamaktadır; eğitilmiş ×2 / ×4 adaylar (ADR-0026, ADR-0028) yalnızca x86 emülasyonunda denetlenmiş ve INT8 uyum
  kuralını geçememiştir, Bölüm 4.12) ve EWMA / CUSUM alarm kiplerinin kartta çalıştırılması (ADR-0024);
- fiziksel titreşim ya da darbe, gerçek bir İHA üzerinde çalışma;
- sensör sağlığı katmanının dinlenmede yanlış sensör alarmı vermemesi: simüle arıza enjeksiyonu (ADR-0029) kartta
  arızaları doğru nedenle yakaladı ama dinlenme koşulu (K3) kaldı; dinlenme tutarlılık izleyicisi (ADR-0030) kartta
  yalnızca bilgi amaçlı koşuldu (Bölüm 4.12);
- rakip CPU yükü altında uçtan uca canlı zincirin (sensör okuma → pencere → çıkarım → karar) davranışı ve isteğe
  bağlı çekirdek sabitleme + `SCHED_FIFO`'nun etkisi: ön kayıtlı matris (ADR-0031) 2026-12-16'da EKSİK, 2026-12-17
  yeniden koşusunda GEÇTİ; ama yük çıkarım çekirdeğini boş bıraktığından RT'nin kazancı değil zarar vermediği sınandı
  ve sonuç tek koşudur (Bölüm 4.12 (I));
- donanım FIFO'lu okumanın 15 dakikalık testi (FIFO kipi 2026-12-14'te kartta 240 s'de geçersiz pencere 0 verdi; 2026-12-18'de 30 dakikalık FIFO dinlenmede de 0; ama FIFO'yu varsayılan yapan ADR-0034 kabul protokolü tek bir tampon sıfırlaması yüzünden KALDI ve varsayılan `poll` kaldı; FIFO + öz-test uyarımı da 2026-12-14 demo çekiminde kartta çalıştı, 609 pencerede geçersiz 0, tek oturum);
