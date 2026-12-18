# Ön kayıtlı ek çalışmalar: kısa özet (README'den taşındı)

Bu sayfa, README'nin jüri için tek ekrana indirilmesi sırasında (2026-12-18) README'nin başından taşınan metni
toplar (yalnız bağlantılar ve "yukarıda / aşağıda" gibi yön ifadeleri uyarlandı); bilgi silinmedi. Sayılar ve kararlar taşındıkları andaki hâlleriyle durur. Sonraki gelişmeler
(2026-12-17 kart oturumu) en altta ayrıca yazılıdır. Ayrıntılı sayılar: [BENCHMARKS.md](BENCHMARKS.md) "Ön kayıtlı ek
çalışmalar", [SONUCLAR_AYRINTI.md](SONUCLAR_AYRINTI.md), [LIMITATIONS.md](LIMITATIONS.md).

## Önceki "Sınır" notu (kanıt kutusunun altından)

**Sınır:** eğitim tek bir kamuya açık veri setine (UAV-FD, tek drone) dayanır; görülmemiş motorda çapraz doğrulama
(LOMO) gerçek veri F1'i resmî tanımda 0,58 (test 0,925), şiddet başlığı 0,55 (test 0,802) verir; test başlıkları iyimser; sensör
zinciri v2 (ADR-0027) kart denetimini geçmedi. Hepsi: [docs/LIMITATIONS.md](LIMITATIONS.md).

## Önceki "Bir bakışta" bölümü

- **Gerçek kartta çalıştı:** README'deki kanıt kutusu; 2026-12-14 koşusu `main`'in temiz klonundandır, 2026-12-16
  koşusunda model SHA'ları da eşleşti ([O1 2026-12-16 özeti](../benchmarks/o1_2026-12-16/OZET.md)).
- **Gerçek veride iyi, ama iyimser:** yalnız gerçek uçuş verisinde macro F1 **0,925**; test verisine dokunmadan
  yapılan çapraz doğrulama (LOMO) daha temkinli bir beklenti veriyor (README, "Güvenilirlik").
- **Dürüst donanım bulgusu:** bu küçük modelde (24 bin parametre) TIDL ortalamada CPU'dan hızlı değil (1,37 ↔ 1,06 ms; ortanca 1,20 ↔ 0,89 ms);
  ikisi de 85 ms bütçenin altında. Tek bir oturumda, çekirdekler meşgulken TIDL p99'u CPU'dan düşük çıktı
  (1,56 ↔ 6,24 ms; boşta tersine 3,23 ↔ 1,15 ms) ve çağrı başına daha az süreç CPU'su harcadı (0,73 ↔ 1,11 ms);
  hız kazancı iddiası değildir.
- **Sınırlar açık:** darbe sınıfı yarı sentetik, başka bir drone'a eğitimsiz aktarım başarısız, demo videosu
  uzaktan erişim kartının ekran kaydıdır ([YouTube, teslim videosu v2, 2026-12-18](https://youtu.be/hIH9HSZU5as); kart fiziksel olarak görünmez, uyarım simüle öz-testtir); hepsi README'de ve [docs/LIMITATIONS.md](LIMITATIONS.md) içinde yazılı.
- **Sekiz ön kayıtlı ek çalışma (2026-12-15):** eğitim süzgecini yazılımda kopyalayan sensör zinciri öykünmede gerçek
  veri F1'ini (2 sınıf) 0,79'dan 0,90'a çıkardı (tutarlılık denetimi), ama O1'deki kart denetimini geçmedi
  (600 s'de 3 FIFO sıfırlaması + 1 okuma hatası; süreç CPU'su %68,2 ↔ `dlpf` %31,6); varsayılan `dlpf` kaldı
  ([ADR-0023](adr/0023-ardupilot-sensor-chain.md), olumsuz kart sonucu). Kanıt biriktiren EWMA / CUSUM alarmı
  üç tohumda yanlış alarm bütçesine uymadı, varsayılan alarm kuralı kaldı (kart dışı;
  [ADR-0024](adr/0024-evidence-accumulating-alarm.md), olumsuz sonuç). TIDL ↔ CPU ölçekleme sondaları O1'de
  ölçüldü: batch 1'de TIDL pencere başına ~1,6 MMAC'tan itibaren (×2 genişlik) ya da batch 8/32 ile CPU'yu geçiyor;
  jüri modeli (~0,94 MMAC) bu noktanın altında, batch 1'de CPU çağrı başına daha hızlı (TIDL 1,16 ↔ CPU 0,87 ms). Batch 32
  çıktıları CPU ile tutmadığı için batch 32 yalnızca hız sondasıdır; sondalar eğitilmemiştir
  ([ADR-0025](adr/0025-tidl-scaling.md)).
  Bunun devamında aynı tarifle eğitilen ×2 / ×4 genişlikli modeller doğrulamada jüri tarifinden daha doğru çıktı
  (val macro F1 3 tohum ort. 0,9293 / 0,9314 ↔ 0,9186), ama INT8 TIDL emülasyonunda FP32 kararlarını ön kayıtlı
  0,99 eşiği kadar korumadı (argmax uyumu 0,9574 / 0,9767; jüri modeli 0,9922); isteğe bağlı model eklenmedi, jüri
  modeli değişmedi ([ADR-0026](adr/0026-wide-model-accelerator.md), olumsuz sonuç, kart dışı). Bu sonuç
  görüldükten sonra tasarlanan sabit 6 hücreli TIDL kalibrasyon ızgarası (daha çok kalibrasyon karesi ve yinelemesi,
  kanal başına ağırlık, karma ve tam 16 bit) iki adayda da hiçbir hücrede 0,99'a ulaşmadı (en iyisi yine ADR-0026
  ayarı); model eklenmedi ([ADR-0028](adr/0028-int8-calibration-grid.md), olumsuz sonuç, kart dışı). ADR-0023'ün
  kart denetimindeki sorunlara yönelik sensör zinciri v2 (boşaltma başına 4 yerine 2 `ioctl`, FIFO olay günlüğü)
  simülatörde v1 ile birebir aynı çıkışı veriyor, ama 2026-12-16 kart denetimini geçmedi: 600 s dinlenmede 6 FIFO
  sıfırlaması (`misaligned`, 146 düşen örnek), süreç CPU'su %46,65 ↔ `dlpf` %30,83 (+15,82 puan; sınır +10; v1'de
  +36,6) ve öz-test çıkış 3; varsayılan `dlpf` kalır ([ADR-0027](adr/0027-sensor-chain-v2.md), olumsuz kart
  sonucu).
  Canlı IMU akışına yazılımda simüle sensör arızası (donma, kesinti, doyma, jiroskop sapması; enjekte her örnek
  `simule` etiketli) ekleyen yol benzetilmiş ICM-20948 ile (gerçek IMU verisi kullanılmadı) benzeticide ön kayıtlı kapıyı geçti, ama ARM64 konteynerdeki gerçek zamanlı kuru
  çalıştırmada ana makine zamanlamasından gelen zaman damgası boşlukları yüzünden kaldı; kart koşusu yapılmadı
  ([ADR-0029](adr/0029-live-sensor-fault-injection.md), kart dışı, kuru çalıştırma olumsuz). İsteğe bağlı
  dinlenme tutarlılık izleyicisi (`TINY_AERO_CONSISTENCY=1`, varsayılan kapalı) kartta kaydedilmiş ham dinlenmenin
  700 penceresinde ve iki doğrulama IMU'sunda yanlış bayrak vermedi, 40 enjeksiyonun 40'ını 1–2 dinlenme penceresinde
  yakaladı; ama üçüncü IMU'da hiç dinlenme penceresi olmadığından ön kayıtlı kapsama koşulu sağlanmadı ve sonuç
  olumsuzdur ([ADR-0030](adr/0030-rest-cross-sensor-consistency.md), kart dışı). Yük altında uçtan uca gerçek
  zamanlılık için `live`'a isteğe bağlı çekirdek sabitleme ve `SCHED_FIFO` (`--cpu-affinity`, `--rt-priority`),
  pencere işleme gecikmesi (`--latency-stats`) ve kaynak kaydı (`--resource-interval`) eklendi; bayrak verilmezse
  davranış ve özet kaydı aynıdır. Bunu kartta CPU yükü altında ölçen ön kayıtlı matris 2026-12-16'da koşuldu ve
  karar **EKSİK** çıktı: TIDL'de dört kural da geçti (yük altında sabitleme + RT ile pencere gecikmesi p99 11,62 ↔
  varsayılan 28,60 ms; uçtan uca p99 33,58 ↔ 49,43 ms), ama CPU'nun yük altındaki varsayılan hücresi geçersizdi
  (IMU o hücrede ≈ 2 kat çerçeve hızı verdi, yük erken durdu), yani sonuç yoktur, hücre yeniden koşulmalı
  ([ADR-0031](adr/0031-realtime-under-load.md)). Sensör arızası (ADR-0029) ve tutarlılık (ADR-0030) kart
  adımları aynı oturumda süre nedeniyle atlandı.

| Ne | Sonuç | Kaynak |
|---|---|---|
| Resmî değerlendirme, gerçek O1, TIDL INT8 (2026-12-14, `main`'in temiz klonu) | `basarili`, macro F1 **0,9499** (480 pencere), `commit_disi_degisiklik: false` | [O1 özeti](../benchmarks/o1_2026-12-14/resmi_calistir_temiz/ozet.json) |
| Gerçek veri macro F1 (normal ↔ titreşim, 320 gerçek pencere) | **0,925** (O1 TIDL ve kart dışı CPU'da aynı) | [O1 README](../benchmarks/o1_2026-12-11/README.md) |
| Aynı ölçü, motor-dışarıda çapraz doğrulama (LOMO, 5 kat, 3 tohum) | tohum ortalamalarının ortancası 2 sınıf **0,73** (0,51–0,86), resmî tanım **0,58** (0,51–0,74); tohum 1 tek başına 0,74 / 0,56 | [`lomo_cnn_tohum_1_3.json`](../benchmarks/dogrulama_2026-12-14/lomo_cnn_tohum_1_3.json), [`lomo_cv.json`](../benchmarks/dogrulama_2026-12-12/lomo_cv.json) |
| INT8 / TIDL derleme | 1 alt-graf, **14/14 düğüm** C7x/MMA'da; TIDL ↔ CPU karar uyumu 0,983 | [O1 README](../benchmarks/o1_2026-12-11/README.md) |
| Model gecikmesi, O1 (2000 tekrar, ort.) | TIDL **1,37 ms** ↔ CPU **1,06 ms**; tüm işlem hattı 13,3 / 13,0 ms | [O1 README](../benchmarks/o1_2026-12-11/README.md) §2–§3 |

## Önceki "Hızlandırıcı ↔ CPU" paragrafı (README "Sonuçlar")

**Hızlandırıcı ↔ CPU:** INT8 kuantalama doğruluğu korudu (FP32 ↔ INT8 macro F1 farkı ≈0,00005; aynı O1'de karar
uyumu 0,983). Hız kazancı yok: model tek başına TIDL 1,37 ms ↔ CPU 1,06 ms, süreç CPU kullanımı %44,1 ↔ %40,9. Bu kadar
küçük bir modelde hızlandırıcıya veri aktarma ve çağrı maliyeti hesaplamanın kendisinden büyüktür; TIDL yarışmanın
hızlandırıcı kullanımı koşulu için kullanılır, genel hız ya da CPU kazancı iddia edilmez. 2026-12-14'teki tek ölçümde 3 yük
süreciyle çekirdekler meşgulken TIDL p99 1,56 ↔ CPU 6,24 ms, süreç CPU'su / çağrı 0,73 ↔ 1,11 ms çıktı; ortanca yine
CPU lehine (1,27 ↔ 1,05 ms) (tek oturum; boşta p99 tersine 3,23 ↔ 1,15 ms; 30 s canlı izlemede toplam süreç CPU
payında kazanç yok, bu yüzden kazanç iddiası değildir;
[tidl_perf.json](../benchmarks/o1_2026-12-14/tidl_perf/tidl_perf.json)). Daha büyük modellerde ya da batch'te TIDL'in
CPU'yu geçip geçmediğini ölçen ön kayıtlı, eğitilmemiş sondalar (genişlik ×1–×8 × batch 1/8/32) 2026-12-15'te
O1'de ölçüldü: TIDL çağrı başına ~1 ms'de neredeyse sabit, CPU MAC ile büyüyor. Batch 1'de kesişim ×2'de
(1,61 MMAC/pencere: TIDL 0,94 ↔ CPU 1,32 ms; ×8'de 0,98 ↔ 15,17 ms); jüri modeli (0,94 MMAC) altında kalıyor
(TIDL 1,16 ↔ CPU 0,87 ms). Batch 8/32'de TIDL her genişlikte pencere başına kazanıyor, ama batch 32 çıktıları CPU ile tutmuyor
(argmax uyumu 0,50–0,75), bu yüzden batch 32 yalnızca hız sondasıdır. Doğruluk iddiası yoktur
([ADR-0025](adr/0025-tidl-scaling.md), [benchmarks/o1_2026-12-15/tidl_olcekleme/](../benchmarks/o1_2026-12-15/tidl_olcekleme/OZET.md)). Eğitilmiş
×2 / ×4 genişlikli adaylar ön kayıtlı INT8 emülasyon uyumu kuralını (≥ 0,99) geçmedi (0,9574 / 0,9767), bu yüzden
hızlandırıcıyı haklı çıkaran bir model eklenmedi ([ADR-0026](adr/0026-wide-model-accelerator.md)); sonradan
denenen 6 hücreli kalibrasyon ızgarası da bunu değiştirmedi ([ADR-0028](adr/0028-int8-calibration-grid.md)).

## Önceki "Kart denetimleri (2026-12-16)" maddesi (README "Donanım düzeneği")

- **Kart denetimleri (2026-12-16):** `sudo bash scripts/board_pending.sh --randevu-2saat` ile ADR-0027 (geçmedi) ve
  ADR-0031 (EKSİK) koşuldu; ADR-0029 ve ADR-0030 süre nedeniyle atlandı. Kalanlar aynı betikle
  (`sudo bash scripts/board_pending.sh --randevu-2saat --skip-chain-v2`; ADR-0027 tek deneme kuralı gereği yeniden
  koşulmaz, betik onu varsayılan olarak atlar) ya da tek tek koşulur:
  `sudo bash scripts/board_rt_load_check.sh` (~20 dk; ADR-0031 yeniden koşusu),
  `scripts/board_sensor_fault_check.sh`, `scripts/board_consistency_check.sh`; önce
  `sudo bash scripts/remote_session.sh --setup`. Bilgisayardan bitiş
  `bash scripts/wait_board_done.sh <ssh-hedefi>` ile beklenir ([docs/DEMO_GUIDE.md](DEMO_GUIDE.md) §0.7).

## 2026-12-17 kart oturumu (sonradan)

Beşinci O1 oturumunda ([`o1_2026-12-17/OZET.md`](../benchmarks/o1_2026-12-17/OZET.md)) resmî `calistir.py` yine
`basarili` (macro F1 0,949904) ve 2026-12-14 referansıyla **AYNI** (480/480). ADR-0031'in yeniden koşusu ön kayıtlı
kurallarla aynen değerlendirildi ve **GEÇTİ**: 8/8 hücre geçerli, TIDL ve CPU'da R1–R4 geçti; yükte pencere p99
tidl 16,78 → 11,66 ms, cpu 14,64 → 11,14 ms (sınır 42,67 ms; son tarih kaçırma 0). Bu yeni bir koşudur; 2026-12-16
kararı (EKSİK) değişmez. ADR-0029 sensör arızası kapısı kartta **KALDI**: K1, K2, K4 geçti (dört simüle arızanın
dördü yakalandı, her birinden sonra 1 pencerede dönüş), K3 (dinlenmede yanlış sensör alarmı yok) kaldı: arızalardan
önceki 120 s'de 141 geçersiz pencere / 36 `SENSOR_INVALID` olayı, sonraki 120 s'de 27 / 7 (`timestamp_gap`; örnek
kaybı). ADR-0030 dinlenme tutarlılığı (bilgi, karara girmez) 480 s'de 0 bayrak. Öğren-izle ile 45,9 dk'lık yanlış
alarm ölçümünde 31.640 pencerede anomali olayı 0; ama 318 `SENSOR_INVALID` olayı ve %4,0 geçersiz pencere. ADR-0027
tek deneme kuralı gereği koşulmadı.

Not (2026-12-18): "Dürüst donanım bulgusu" maddesindeki yük altındaki üstünlük (p99 ve çağrı başına süreç CPU'su)
2026-12-15 ölçekleme oturumunun jüri modeli satırında da görüldü (yük altında p99 1,5430 ↔ 5,5973 ms, süreç CPU'su /
pencere 0,7402 ↔ 1,0317 ms; [ölçekleme OZET.md](../benchmarks/o1_2026-12-15/tidl_olcekleme/OZET.md)); canlı hatta
ise 2026-12-17'de yük altında varsayılan hücrede çıkarım p99 TIDL 3,61 ↔ CPU 2,44 ms ve toplam süreç CPU payı
%29,5 ↔ %29,6 ölçüldü ([rt_yuk/OZET.md](../benchmarks/o1_2026-12-17/rt_yuk/OZET.md)). README "Hızlandırıcı neden
önemli?" tablosu bunları bir arada verir.
