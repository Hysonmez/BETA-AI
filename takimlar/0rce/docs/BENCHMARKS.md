# Ölçümler

Her ölçüm ortamıyla birlikte verilir; ortamlar birbirine eşdeğer **değildir**. **O1** yazan satırlar gerçek bir
T3 Gemstone O1 kartında (organizatörün uzaktan erişim laboratuvarı, 2026-12-11 ve 2026-12-14; Ubuntu 22.04.5,
çekirdek 6.12.24-ti, `t3-gem-o1-edgeai` 11.0-3, ONNX Runtime 1.15.0) ölçüldü; kaynak
[`benchmarks/o1_2026-12-11/`](../benchmarks/o1_2026-12-11/README.md) ve
[`benchmarks/o1_2026-12-14/`](../benchmarks/o1_2026-12-14/OZET.md) (son bölüm). Diğer satırlar O1 dışıdır.

Model: repodaki güncel model `tmn-w-375hz-dcyf-sev-v2` (ONNX SHA256 `3f25a9a156d0f52f…`, `model/manifest.json`);
sınıflandırma yolu ilk final model `tmn-w-375hz-dcyf-v1` (ONNX SHA256 `a286798f8013c775…`) ile bit düzeyinde
aynıdır. Aşağıda her satırın hangi sürümle ölçüldüğü yazılıdır. `manifest.extra.git_sha`
ve `arm64_calistir_ozet.json` → `olcum_commit`/`commit` alanları boştur ("unknown"/null); sonuçlar modele
yalnızca `onnx_sha256` ile bağlıdır. `*_meta.json` dosyalarındaki ortam açıklaması (`olcum_ortami`) sonradan
eklenmiştir.

## Doğruluk (test-seti/, 480 pencere; dondurulmuş model; O1 dışı ve gerçek O1)

| Ortam | Backend | Macro F1 | Gerçek veri macro F1 | Kaynak |
|---|---|---|---|---|
| ARM64 Neoverse-N1 sunucu, ubuntu:22.04 konteyner, Python 3.10.12, numpy 1.21.5, onnxruntime 1.15.1, resmî `olcum/calistir.py`, internetsiz | CPU FP32 | 0,9500 | 0,9249 | `benchmarks/final_test_2026-12-09/arm64_cpu_calistir_sonuc.json` |
| x86-64 sunucu, ubuntu:22.04 konteyner, TI onnxruntime_tidl 1.15 + tidl_tools 11_00_06_00 | TIDL INT8 **emülasyonu** | 0,9499 | 0,9249 | `benchmarks/final_test_2026-12-09/x86_tidl_emulasyon_sonuc.json` |
| ARM64 sunucu konteyneri, resmî `olcum/calistir.py`, internetsiz (**v2**) | CPU FP32 | 0,9500 (0,949951) | 0,9249 | `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json` |
| x86 TIDL emülasyonu (**v2**) | TIDL INT8 **emülasyonu** | 0,9499 (0,949904) | 0,9249 | `benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_sonuc.json` |
| **T3 Gemstone O1**, resmî `olcum/calistir.py`, internetsiz, `tidl_aktif=1` (**v2**) | TIDL INT8 (C7x/MMA, kartta 1 alt-graf 14/14 düğüm) | **0,9499 (0,949904)**, `basarili` | 0,9249 | `benchmarks/o1_2026-12-11/resmi_calistir/ozet.json` |
| **T3 Gemstone O1**, `main`'in temiz klonu (`ea64bcf`), resmî `olcum/calistir.py`, internetsiz, `tidl_aktif=1`, `commit_disi_degisiklik: false` (**v2**, 2026-12-14) | TIDL INT8 (C7x/MMA) | **0,9499 (0,949904)**, `basarili` | 0,9249 (0,924856) | `benchmarks/o1_2026-12-14/resmi_calistir_temiz/ozet.json` |

INT8 ↔ FP32: macro F1 farkı ≈0,00005 (0,005 yüzde puanı; hedef ≤ 2 puan); pencere bazında argmax uyumu 0,983
(v1 ve v2'de aynı; gerçek O1'de aynı kartta TIDL ↔ CPU uyumu da 0,9833). O1 koşusunda kurulum 3,51 s, çalıştırma
8,81 s (sınırlar 3600 / 1800 s). Resmî betik aynı oturumda düzeltilmiş `remote_session.sh` içinden ikinci kez
çalıştırıldı ve aynı sonucu verdi (`oturum_olcumleri_r2/calistir/ozet.json`). Resmî özet, ölçülen commit'i
`3e12c23` ve `commit_disi_degisiklik: true` olarak kaydeder; yani kartta takım klasöründe commit dışı bir değişiklik
vardı. Değişikliğin ne olduğu dosyada kayıtlı değildir; model SHA256 bağı runtime tarafından denetlenir.
2026-12-14'te `main`'in temiz klonundan (`ea64bcf`) yeniden koşuldu: `basarili`, macro F1 0,949904, `tidl_aktif` 1,
`commit_disi_degisiklik: false`, kurulum 3,91 s, çalıştırma 9,02 s; aynı oturumda resmî `kontrol.py` → `0rce: uygun`
(`benchmarks/o1_2026-12-14/resmi_calistir_temiz/ozet.json`, `kontrol.txt`).

**Genelleme aralığı (test dışı, ADR-0020):** bir-motor-dışarıda çapraz doğrulamada gerçek veri F1'i resmî tanımla
ortanca 0,5624 (0,3742–0,7440), 2 sınıf görünümüyle 0,7399 (0,4807–0,8437); test değeri 0,9249 bu aralığın üstünde
(`benchmarks/dogrulama_2026-12-12/lomo_cv.json`). Testteki pencere düzeyi bootstrap aralıkları (gerçek veri F1
0,9249 [0,8937–0,9529]) bağımlı pencereleri bağımsız saydığı için dardır
(`benchmarks/dogrulama_2026-12-12/guven_araliklari.json`).

### Hasar şiddeti (v2; `test-seti/` içindeki 320 gerçek örnek, ADR-0008)

| Ortam | Backend | Şiddet macro F1 | Şiddet doğruluğu | Kaynak |
|---|---|---|---|---|
| ARM64 sunucu konteyneri, resmî `calistir.py` | CPU FP32 | 0,802 | 0,834 | `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json` → `ek_metrikler.siddet_*` |
| x86 TIDL emülasyonu | TIDL INT8 emülasyonu | 0,789 | 0,825 | `benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_sonuc.json` |
| **T3 Gemstone O1**, resmî `calistir.py` | TIDL INT8 (C7x/MMA) | 0,789 | 0,825 | `benchmarks/o1_2026-12-11/resmi_calistir/ozet.json` |

Şiddette INT8 kaybı 1,3 puandır (sınıflandırmada ≈0,005 puan); gerçek O1'deki değer x86 emülasyonuyla aynıdır.
Şiddet başlığının LOMO ortancası tohum 1 ile 0,5724'tür (test 0,802 aralığın üst ucunda; `benchmarks/dogrulama_2026-12-12/siddet_kontrolleri.json`). Üç tohumla (ADR-0033) tohum ortalamalarının ortancası 0,5524, kat ortalamaları 0,3308–0,8416; 0,802'yi yalnızca M3 katı aşıyor (`benchmarks/dogrulama_2026-12-16/siddet_lomo_3tohum/siddet_lomo_3tohum.json`).

## Gecikme ve kaynak kullanımı (yalnızca model çıkarımı, batch 1, 1 iş parçacığı)

Isınma turları (değerlendirmede 10, `benchmark` komutunda 50) ölçüme katılmaz. `time.perf_counter_ns()` ile
ölçülür; önişleme dahil değildir.

| Ortam | Ölçüm | Ort. (ms) | Medyan | p95 | p99 | Tepe RSS (MB) |
|---|---|---|---|---|---|---|
| Apple M2, macOS, onnxruntime 1.19.2 CPU (`tiny_aero benchmark`, 3000 tur, **v2**; `benchmarks/dogrulama_2026-12-09/gelistirme_makinesi_gecikme.json`) | geliştirme | 0,036 | 0,036 | 0,041 | 0,052 | 54,6 |
| ARM64 sunucu konteyneri, `calistir.py` (480 test penceresi, v1) | resmî betik | 0,092 | 0,085 | 0,111 | 0,187 | 47,3 |
| ARM64 sunucu konteyneri, `calistir.py` (480 test penceresi, **v2**, üç çıkış tek çıkarımda) | resmî betik | 0,103 | 0,097 | 0,124 | 0,145 | 47,4 |
| ARM64 sunucu konteyneri, 20 dk sentetik akış ×3 mod (**v1** model; 450.000 örnek, 14.059 pencere; `benchmarks/dogrulama_2026-12-09/uzun_sureli_akis_arm64.json`) | uzun süreli | 0,126–0,127 | — | 0,145–0,147 | 0,162–0,171 | 45,4 |
| x86 TIDL emülasyonu (480 pencere, v1) | emülasyon | 2,40 | 2,30 | 3,15 | 3,42 | 63,5 |
| x86 TIDL emülasyonu (480 pencere, **v2**) | emülasyon | 2,31 | 2,24 | 2,81 | 3,29 | 63,7 |
| **O1**, resmî `calistir.py` (480 test penceresi, v2, TIDL; `o1_2026-12-11/resmi_calistir/ozet.json`) | resmî betik, kart | 1,47 | 1,46 | 1,54 | 1,57 | 60,6 |
| **O1**, `tiny_aero benchmark --backend tidl` (2000 tur; `o1_2026-12-11/oturum_olcumleri/benchmark_tidl.txt`) | kart, TIDL | 1,37 | 1,33 | 1,50 | 1,77 | 58,0 |
| **O1**, `tiny_aero benchmark --backend cpu` (2000 tur, Cortex-A53; `benchmark_cpu.txt`) | kart, CPU | 1,06 | 1,04 | 1,20 | 1,29 | 50,1 |
| **O1**, 15 dk canlı izleme, TIDL, gerçek ICM-20948 (10.546 pencere; `o1_2026-12-11/dayaniklilik_15dk/ozet.json`) | kart, uzun süreli | 1,74 | 1,72 | 1,86 | 2,08 | 59,8 |
| **O1**, resmî `calistir.py`, `main` temiz klonu (480 test penceresi, v2, TIDL; `o1_2026-12-14/resmi_calistir_temiz/ozet.json`) | resmî betik, kart | 1,48 | 1,47 | 1,57 | 1,61 | 60,9 |
| **O1**, 240 s canlı izleme, TIDL, gerçek ICM-20948, **FIFO** okuma kipi (2812 pencere; `o1_2026-12-14/dayaniklilik_fifo/ozet.json`) | kart, FIFO | 1,82 | 1,75 | 2,11 | 2,99 | 59,4 |

x86 emülasyon süreleri C7x hızını göstermez. ARM64 uzun süreli testinde kuyruk taşması, sıra dışı örnek ya da pencere
sıfırlaması görülmedi (`queue_overflow=0`, `dropped_out_of_order=0`, `window_resets=0`).

**Gerçek O1'de TIDL ↔ CPU (dürüst bulgu).** Bu kadar küçük bir modelde hızlandırıcı CPU'dan hızlı değildir
(1,37 ↔ 1,06 ms); TIDL'e veri aktarma ve çağrı maliyeti hesaplamanın kendisinden büyüktür. CPU yükü de azalmaz:
30 s canlı izlemede süreç TIDL ile tek çekirdeğin %44,1'ini, CPU arka ucuyla %40,9'unu kullandı (kart 4 çekirdekli;
`o1_2026-12-11/cpu_kullanimi.json`). Hedef (≤ 10 ms) iki arka uçta da karşılanır. TIDL, yarışmanın hızlandırıcı
koşulu için kullanılır; hız ya da CPU kazancı iddia edilmez. Ön kayıtlı ölçekleme sondaları (ADR-0025, eğitilmemiş)
2026-12-15'te O1'de bunu açıkladı: TIDL batch 1'de ancak ~1,6 MMAC/pencereden itibaren ya da batch'le CPU'yu geçiyor,
jüri modeli (~0,94 MMAC) bunun altında (aşağıda "Ön kayıtlı ek çalışmalar").

**15 dakikalık O1 dayanıklılık testi.** 907,5 s, 337.568 örnek, etkin örnekleme hızı 372,0 Hz (beklenen 375; ~%0,8
örnek kaçtı). Dakika başına çıkarım ortalaması 1,73–1,75 ms (ısınma ya da kayma yok), uçtan uca p95 15,5 ms, RSS
sabit 59,8 MB, yanlış anomali alarmı 0. **255 pencere (%2,4) `timestamp_gap` ile geçersiz**; 54 kısa SENSOR_INVALID
bölümü. Neden: o zamanki varsayılan `poll` kipinde sürücü sensörü donanım FIFO'su olmadan zamanlayıcıyla yokluyor.
Donanım FIFO okuma kipi (isteğe bağlı; 2026-12-18'de bir gün varsayılandı, ADR-0034 kabul protokolü KALDI ile geri alındı) 2026-12-14'te kartta denendi:
240 s'de geçersiz pencere 0 (aşağıda "O1 oturumu 2026-12-14"; [LIMITATIONS.md](LIMITATIONS.md) md. 28,
[SENSOR_INTEGRATION.md](SENSOR_INTEGRATION.md) §3b).

## Tüm işlem hattı, pencere başına (aşama profili; `python -m tiny_aero profile`, 1950 pencere, sentetik akış)

| Ortam | Toplam ort. (ms) | p99 | Çıkarım aşaması ort. | En pahalı aşamalar | Kaynak |
|---|---|---|---|---|---|
| Geliştirme makinesi (Apple M2), CPU | 0,42 | 0,46 | 0,038 | — | `dogrulama_2026-12-09/asama_gecikme_profili_gelistirme.json` |
| ARM64 sunucu konteyneri, CPU | 1,48 | 3,43 | 0,152 | yenilik 0,30, spektrum 0,27 | `dogrulama_2026-12-09/asama_gecikme_profili_arm64.json` |
| **O1, TIDL** | 13,3 | 14,6 | 1,70 | yenilik 2,8, spektrum 2,5, doğrulama 1,9 | `o1_2026-12-11/oturum_olcumleri/profile_tidl.json` |
| **O1, CPU** | 13,0 | 17,5 | 1,40 | yenilik 2,8, spektrum 2,5, doğrulama 1,9 | `o1_2026-12-11/oturum_olcumleri/profile_cpu.json` |

Pencere bütçesi 85,3 ms (adım 32 / 375 Hz); O1'de tüm hat bütçenin ~%16'sını kullanır.

## O1 oturumu 2026-12-14 (`benchmarks/o1_2026-12-14/`)

Aynı uzaktan erişim kartı türü, aynı Edge AI sürümleri (`resmi_calistir_temiz/ozet.json` → `ortam`). Özet:
[`OZET.md`](../benchmarks/o1_2026-12-14/OZET.md).

**Temiz resmî koşu** (`resmi_calistir_temiz/ozet.json`): `main`'in temiz klonu, commit `ea64bcf`,
`commit_disi_degisiklik: false`, internetsiz; `basarili`, macro F1 0,949904, gerçek veri macro F1 0,924856, şiddet
macro F1 0,789212, `tidl_aktif` 1, TIDL ↔ CPU karar uyumu 0,983333; FPS 533,8, gecikme ort. / p95 / p99
1,4827 / 1,5694 / 1,6101 ms, tepe RSS 60,9 MB; kurulum 3,91 s, çalıştırma 9,02 s.

**FIFO okuma kipi dayanıklılık testi** (TIDL, kart hareketsiz; `dayaniklilik_fifo/karsilastirma.json`; iki sütun
aynı betikle ham kayıtlardan yeniden hesaplandı, bu yüzden `poll` sütunu yukarıdaki 15 dk satırından son basamakta
farklı olabilir):

| | FIFO (2026-12-14) | `poll` (2026-12-11) |
|---|---|---|
| Süre (s) | 239,2 | 907,5 |
| Pencere | 2812 | 10.546 |
| Geçersiz pencere | 0 | 255 (`timestamp_gap`) |
| Geçersiz oran | 0,0000 | 0,0242 |
| Etkin örnekleme (Hz) | 376,6 | 372,0 |
| Geçerli pencerede alarm etiketi / ANOMALY'ye geçiş | 0 / 0 | 0 / 0 |
| Çıkarım ort. / p99 (ms) | 1,825 / 2,990 | 1,740 / 2,075 |
| Tepe bellek (MB) | 59,4 | 59,8 |

FIFO sürücü sayaçları (`dayaniklilik_fifo/ozet.json` → `sensor_stats`): `dropped` 0, `read_errors` 0,
`fifo_resets` 0, `timestamp_reanchors` 0, `late` 1. Uçtan uca p95 33,8 ms (`poll`'da 15,5 ms; fark büyük
olasılıkla FIFO'nun varsayılan olarak 21,3 ms'de bir boşaltılmasından; pencere bütçesi 85,3 ms). Test 240 s sürdü (15 dk değil). Varsayılan `poll` kalır (FIFO isteğe bağlı);
FIFO + öz-test uyarımı aynı gün demo çekiminde kartta çalıştı (aşağıda; [SENSOR_INTEGRATION.md](SENSOR_INTEGRATION.md) §3b).

**Hızlandırıcı ölçümü** (`tidl_perf/tidl_perf.json`; 2000 çağrı, 100 ısınma, meşgul koşulda 3 yük süreci):

| Arka uç | Koşul | p50 (ms) | p99 (ms) | std (ms) | süreç CPU / çağrı (ms) |
|---|---|---|---|---|---|
| TIDL | boşta | 1,201 | 3,229 | 0,473 | 0,856 |
| TIDL | meşgul çekirdekler | 1,266 | 1,564 | 0,181 | 0,728 |
| CPU | boşta | 0,887 | 1,147 | 0,075 | 0,911 |
| CPU | meşgul çekirdekler | 1,051 | 6,242 | 1,144 | 1,111 |

Ortanca gecikmede TIDL bu modelde hâlâ CPU'dan hızlı değil (boşta 1,201 ↔ 0,887 ms, meşgulde 1,266 ↔ 1,051 ms).
Meşgul çekirdeklerde bu ölçümde TIDL'in p99'u CPU'nunkinden düşük çıktı (1,564 ↔ 6,242 ms); tek ölçümdür, hız
kazancı iddiası değildir. Aynı meşgul koşulda TIDL çağrı başına daha az süreç CPU'su harcadı (0,728 ↔ 1,111 ms) ve
gecikmesi daha az saçıldı (std 0,181 ↔ 1,144 ms): hesap C7x'e (14/14 düğüm) gittiği için CPU'daki yük süreçleriyle
daha az yarışıyor olabilir. Bu tek oturumluk bir gözlemdir; p99 üstünlüğü boşta kartta geçerli değildir (boşta TIDL
p99 3,229 ↔ CPU 1,147 ms) ve 30 s canlı izlemedeki toplam süreç CPU payında da TIDL kazancı görülmedi (%44,1 ↔ %40,9, yukarıda).
Sonradan (2026-12-18) eklenen karşılaştırma, yeni ölçüm değildir: ertesi gün ADR-0025 ölçekleme oturumunun jüri modeli
satırında (aynı araç ailesi, 3 yük süreci) yük altında p99 TIDL 1,5430 ↔ CPU 5,5973 ms, süreç CPU'su / pencere 0,7402 ↔
1,0317 ms ölçüldü, yani yalıtılmış ölçümdeki yük altı üstünlük iki oturumda görüldü
([`o1_2026-12-15/tidl_olcekleme/OZET.md`](../benchmarks/o1_2026-12-15/tidl_olcekleme/OZET.md)). Canlı hatta ise
(ADR-0031 yeniden koşusu, 2026-12-17, yük altında varsayılan hücre) çıkarım p99 TIDL 3,61 ↔ CPU 2,44 ms ve toplam süreç
CPU payı %29,5 ↔ %29,6 çıktı; yalıtılmış p99 üstünlüğü canlı hatta görülmedi
([`o1_2026-12-17/rt_yuk/OZET.md`](../benchmarks/o1_2026-12-17/rt_yuk/OZET.md)). Hepsi bir arada: README "Hızlandırıcı
neden önemli?".

**Demo videosu çekimleri** (`demo_cekim/`, özet `OZET.md`): arka uç TIDL, kaynak `icm20948-spi+selftest`, uyarım
öz-testtir (simüle). Önceki video (2026-12-14, https://youtu.be/DUqiuAoEDVY; şimdi tarihçe) bu günün son çekimiydi (`take_193452.*`, okuma kipi `fifo`; öz-test oranı ivme 478,5 /
jiroskop 1709,9): 609 pencerede geçersiz 0; cihaz anomalisi 8 Hz uyarımda 0,29 s, 3 Hz'de 0,28 s sonra başladı ve her
uyarım kapanınca bitti; dinlenmede cihaz alarmı yok; ortalama çıkarım 1,79 ms; video 64 s. Aynı gün ilk çekim
(`take_183342.*`) `poll` kipindeydi (o sırada öz-test uyarımı yalnızca bu kipte çalışıyordu): 609 pencerenin 236'sı
"sensör geçersiz", cihaz anomalisi 0,87 / 1,02 s sonra, ortalama çıkarım 1,92 ms. Teslim videosu 2026-12-18 çekimidir (aşağıda).

## O1 oturumu 2026-12-17 (`benchmarks/o1_2026-12-17/`)

Beşinci gerçek O1 oturumu (uzaktan erişim, kart masada hareketsiz; repo `main` `52240e5`; özet
[`OZET.md`](../benchmarks/o1_2026-12-17/OZET.md)). Resmî `olcum/calistir.py` (TIDL) `basarili`, macro F1 0,949904,
`commit_disi_degisiklik: false`; ADR-0032 karşılaştırıcısı 2026-12-14 referansıyla **AYNI** (480/480, model SHA'ları
eşleşiyor; `resmi_calistir/karsilastirma.txt`). ADR-0031 yeniden koşusu **GEÇTİ**, ADR-0029 kart kapısı **KALDI**,
ADR-0030 (bilgi) 0 bayrak (ayrıntılar aşağıda ilgili ADR paragraflarında).

**Yanlış alarm ölçümü (öğren-izle, ADR-0009 katmanı; bu oturumda eklendi, ön kayıtlı bir kural değildir).** 60 s
öğrenme (`--ignore-idle-gate`; kart tamamen hareketsiz olduğundan ilk deneme taban üretmedi, `learn.txt` ikinci
denemedir), ardından 2.754 s (45,9 dk) `live --baseline`, TIDL: 31.640 pencere, anomali olayı (SUSPECTED_ANOMALY /
DEVICE_ANOMALY) **0**, yeni bölüm 0, sağlık indeksi 100; 0 olay için %95 üst sınır ≈ 3,9 / saat. Aynı koşuda 318
`SENSOR_INVALID` olayı ve 1.269 geçersiz pencere (%4,0): örnek kaybı / zaman damgası boşluğu (sürücü: kayıp 20.246, geç
20.019, yinelenen 66.431, FIFO sıfırlama 0, hız arızası 0). Bunlar sensör geçerlilik bayraklarıdır, anomali alarmı
değildir, ama sahada kullanıcıya görünür. Çıkarım p99 2,35 ms, uçtan uca p99 23,8 ms, en yüksek RSS 60,8 MB.
Hareketsiz kart en kolay durumdur; titreşen gerçek bir makinedeki yanlış alarm oranını göstermez
(`yanlis_alarm/izle.jsonl.gz`, `izle_konsol.txt`).

## O1 oturumu 2026-12-18 (`benchmarks/o1_2026-12-18/`)

Altıncı gerçek O1 oturumu (kart masada hareketsiz; repo `7898ee5`; özet
[`OZET.md`](../benchmarks/o1_2026-12-18/OZET.md)). Resmî `olcum/calistir.py` (TIDL) `basarili`, macro F1 0,949904,
`commit_disi_degisiklik: false`; ADR-0032 karşılaştırıcısı 2026-12-14 referansıyla **AYNI** (480/480, ΔF1 +0,000000,
model SHA'ları eşleşiyor; `resmi_calistir/karsilastirma.txt`; aynı akşam ikinci bir koşu da AYNI bildirildi, ham
çıktısı arşivde yok).

**ADR-0034 kart kabul protokolü: KALDI** (`fifo_varsayilan/karar.json`; 39 dk). A ve B'nin ikisi de geçerli koşu
(okuma kipi `fifo`, zincir `dlpf`, gerçek sensör).

| Bölüm | Karar | Ölçüm |
|---|---|---|
| A. ADR-0029 kapısı, FIFO ile yeni koşu (≈ 435 s) | **KALDI** | K1 4/4, K2 4/4, K4 geçti; K3 "önce" 1.408 pencere: geçersiz 0, `SENSOR_INVALID` 0, tampon sıfırlama 0 (geçti); K3 "sonra" 1.405 pencere: geçersiz 0, `SENSOR_INVALID` 0, **tampon sıfırlama 1** (kaldı). Sürücü: FIFO sıfırlama 1, kayıp 16, geç 1, okuma hatası 0 |
| B. Dinlenmede öğren-izle (60 s + 1.800 s) | **GEÇTİ** | 1.798,5 s, 21.093 pencere, geçersiz **0**, anomali geçişi 0, `DEVICE_ANOMALY` 0, `SENSOR_INVALID` 0; 375,60 Hz; FIFO sıfırlama 4 (100 s'de 0,22), kayıp 64, geç 1, okuma hatası 0, hız arızası 0; çıkarım p99 1,96 ms, uçtan uca p99 38,2 ms, RSS 60,4 MB |

Ön kayıt gereği varsayılan okuma kipi `poll`'a geri alındı; `fifo` isteğe bağlı. Karşılaştırma (aynı kart, dinlenme,
kayıtlı kanıt): 2026-12-17 `poll` 45,9 dk'da %4,0 geçersiz pencere ve 318 `SENSOR_INVALID`; 2026-12-18 `fifo` 30 dk'da
0 ve 0. Yani geri alınan kip aynı protokolü daha geniş farkla geçemez (ADR-0034 Ek not 3); 30 dk'lık FIFO koşusu
kartta şimdiye kadarki en güçlü dinlenme kanıtıdır.

**Teslim demo videosu v2 çekimi** (`demo_cekim/`; video https://youtu.be/hIH9HSZU5as, 75 s): FIFO açıkça seçildi
(`TINY_AERO_IMU_READ_MODE=fifo`), arka uç TIDL, kaynak `icm20948-spi+selftest`. Kanıt paneli (`kanit_171331.txt`)
`denetim: TAMAM`. Çekim `take_171352.*`: 562 pencerede geçersiz 0; tek uyarım öz-test 8 Hz, 12 s (simüle); cihaz
anomalisi uyarım açıldıktan 0,28 s sonra, uyarım kapanınca bitti; çıkarım ort. / p95 / p99 1,75 / 1,89 / 2,00 ms,
uçtan uca p99 36,5 ms, tepe RSS 59,2 MB.

## Ön kayıtlı ek çalışmalar (2026-12-15)

Sekizi de ön kayıtlıdır (ADR-0028, ADR-0026'nın olumsuz sonucundan sonra tasarlanmış bir takiptir), test uçuşlarını
ve `test-seti/`'ni kullanmaz, jüri modelini ve varsayılanları değiştirmez. ADR-0023 ve ADR-0025 için 2026-12-15'te
O1'de kart ölçümü yapıldı (`benchmarks/o1_2026-12-15/`); ADR-0024, ADR-0026 ve ADR-0028
yalnızca kart dışındadır; ADR-0029 ve ADR-0030 (şimdilik) yalnızca kart dışındadır. ADR-0027 (sensör zinciri v2)
ve 2026-12-16'da eklenen ADR-0031 (yük altında gerçek zamanlılık) 2026-12-16'da O1'de koşuldu
(`benchmarks/o1_2026-12-16/`): ADR-0027 geçmedi, ADR-0031 EKSİK (bölümün sonunda). 2026-12-17'de O1'de
(`benchmarks/o1_2026-12-17/`) ADR-0031 yeniden koşuldu ve GEÇTİ (2026-12-16 kararı değişmez), ADR-0029 kart kapısı
KALDI, ADR-0030 kart betiği (bilgi) 0 bayrak verdi; ADR-0027 tek deneme kuralı gereği yeniden koşulmadı.
2026-12-18'de ADR-0029 kapısı ADR-0034 protokolünün A bölümü olarak FIFO ile yeniden koşuldu: KALDI (yukarıda).

**Yazılım sensör zinciri (ADR-0023; `benchmarks/dogrulama_2026-12-16/dlpf_zincir.json`).** "Yerine koyma"
öykünmesinde (doğrulama pencereleri, dondurulmuş jüri ONNX'i, CPU FP32) gerçek veri F1 (2 sınıf); zincirsiz referans
0,8938, ön kayıtlı öykünme eşiği 0,8738:

| Zincir (`--sensor-chain`) | Gerçek veri F1 (2 sınıf) | 3 sınıf F1 | Öykünme koşulu |
|---|---|---|---|
| `dlpf` (mevcut, varsayılan; taban) | 0,7900 | 0,8596 | (taban) |
| `ardupilot-1125` | 0,9031 | 0,9348 | geçti |
| `ardupilot-375` | 0,6204 | 0,7466 | geçmedi |

Bu bir tutarlılık denetimidir (yazılım süzgeci tasarım gereği eğitim süzgecidir), kart üstü doğruluk değildir.
Benimseme için kart koşulu da gerekir. **O1 kart denetimi (2026-12-15, `scripts/board_chain_check.sh`;
`benchmarks/o1_2026-12-15/sensor_chain/karar.json`) kural 2'yi geçmedi; varsayılan `dlpf` kalır, `ardupilot-*`
zincirleri isteğe bağlıdır** ([SENSOR_INTEGRATION.md](SENSOR_INTEGRATION.md) §5b):

| Denetim (aday `ardupilot-1125`, 600 s dinlenme, TIDL, FIFO) | Ölçülen | Sonuç |
|---|---|---|
| geçersiz pencere 0 | 0 / 7031 | geçti |
| `fifo_resets` 0 ve `read_errors` 0 | 3 sıfırlama, 1 okuma hatası (88 örnek düştü) | **kaldı** |
| etkin hız 375 Hz ± %1 | 376,68 Hz | geçti |
| boşta oranı ≥ 0,99 / `ANOMALY` olayı 0 | 1,00 / 0 | geçti |
| süreç CPU'su ≤ `dlpf` + 10 puan | %68,19 ↔ `dlpf` %31,55 (+36,6 puan) | **kaldı** |
| öz-test 8 Hz, `rehearsal_summary.py` çıkış 0 | 0 (her dilimde ~0,3 s içinde cihaz anomalisi) | geçti |

Aynı oturumdaki `dlpf` referansında da 2 FIFO sıfırlaması ve 33 düşen örnek vardı. Bilgi amaçlı `ardupilot-375`
(180 s; kural 1'i geçmediği için aday değil): 0 sıfırlama, 0 okuma hatası, CPU %35,91. Basamak tepkisi (öz-test kenarı,
ivme t50 medyanı): `dlpf` ~6,7 ms, `ardupilot-1125` ~12,1 ms, `ardupilot-375` ~13,6 ms. Öykünmedeki 0,79 → 0,9031
yalnızca öykünme içi tutarlılık denetimi olarak geçerlidir.

**Kanıt biriktiren alarm (ADR-0024; `benchmarks/dogrulama_2026-12-16/alarm_kanit_oof.json`).** ADR-0020 (c) ızgarası
(58 aday) LOMO tohum 1–3 ile; havuzlanmış sağlam akış 10,31 dk, bütçe 1 bölüm. **Hiçbir aday üç kısıtı birlikte
sağlamadı:** kural geçmedi, varsayılan (6, 3) kaldı, olay düzeyi test çalıştırılmadı.

| Kural (havuzlanmış, 3 tohum) | Yanlış alarm bölümü [%95] | Tespit (ADR-0015) / yalnız yeni alarm | Ortanca gecikme, yalnız yeni alarm |
|---|---|---|---|
| Ardışık (6, 3), mevcut varsayılan | 75 [58,99–94,01] | 29/30 / 17/30 | 0,779 s |
| EWMA λ = 0,2, c = −1 (isteğe bağlı `ewma` kipinin hazır değeri) | 18 [10,67–28,45] | 30/30 / 16/30 | 0,523 s |
| CUSUM κ = 0, h = 16 (isteğe bağlı `cusum` kipinin hazır değeri) | 9 [4,12–17,08] | 29/30 / 17/30 | 0,797 s |

"Tespit (ADR-0015)" eklenmeden önce süren yanlış alarmı 0 s gecikmeli tespit sayar; bu yüzden "yalnız yeni alarm"
sütunu daha doğrudur. Çalışma zamanı ↔ çevrimdışı parite: 2850 akış koşusu, 2.091.558 pencere, uyuşmazlık 0.
Öğren-izle CUSUM'u çok oturumlu öğrenmede ×1,5 eşiğinden daha az duyarlı çıktı (0,0852 ↔ 0,0235, ikisi de 0 yanlış
alarm; `ogren_izle_cusum.json`). Kipler kartta çalıştırılmadı.

**TIDL ↔ CPU ölçekleme sondaları (ADR-0025; derleme `benchmarks/tidl_olcekleme/`, kart
`benchmarks/o1_2026-12-15/tidl_olcekleme/`).** Eğitilmemiş TinyMotionNet varyantları
(genişlik ×1/×2/×4/×8 × statik batch 1/8/32; pencere başına 446.656–23.758.336 MAC). 12 sondanın 12'si derlendi:
hepsi 1 alt-graf, 11/11 düğüm C7x'te (x86 derleyici raporu), toplam 206,6 s. x86 emülasyonunda batch 32 derlemelerinin
pencere başına doğru hesap yaptığı gösterilemedi (konum kaydırınca çıktı 0,42–0,81 değişiyor;
`emulasyon_slot_denetimi.json`). Jüri modelinin `subgraph_0_tidl_net.bin` dosyası yeniden derlemeyle SHA256
düzeyinde yeniden üretilemiyor (`batch1_kontrol.json`, `batch1_ek_derlemeler.json`; diğer dağıtım dosyaları
`model/manifest.json` ile aynı).

**O1 kart ölçümü (2026-12-15, `scripts/tidl_scaling_session.sh`; 12/12 sonda + jüri modeli çapası, boşta ve yük
altında, ölçüm 527,5 s).** Birincil (boşta) sonuç: **kesişim var.** Pencere başına p50, boşta (ms):

| Varyant (MAC/pencere) | Batch 1: TIDL ↔ CPU | Batch 8: TIDL ↔ CPU | Batch 32: TIDL ↔ CPU |
|---|---|---|---|
| jüri modeli, çapa (943.488) | 1,16 ↔ 0,87 | – | – |
| ×1 (446.656) | 0,97 ↔ 0,47 | 0,27 ↔ 0,35 | 0,20 ↔ 0,33 |
| ×2 (1.614.208) | 0,94 ↔ 1,32 | 0,28 ↔ 1,01 | 0,21 ↔ 0,95 |
| ×4 (6.112.000) | 0,95 ↔ 4,44 | 0,31 ↔ 3,63 | 0,23 ↔ 3,47 |
| ×8 (23.758.336) | 0,98 ↔ 15,17 | 0,36 ↔ 14,39 | 0,29 ↔ 14,31 |

- Batch 1'de MAC kesişimi ×2'de (1,61 MMAC/pencere); kaybeden yalnızca ×1 batch 1. TIDL çağrı başına ~1 ms'de
  neredeyse sabit (sabit ek yük), CPU MAC ile büyüyor. **Jüri modeli (0,94 MMAC) kesişimin altında: batch 1'de CPU
  çağrı başına daha hızlı** (TIDL/CPU 1,33). Batch 8 ve 32'de TIDL her genişlikte pencere başına kazanıyor.
- Batch 1'de TIDL altında süreç CPU'su pencere başına 0,59–0,70 ms; CPU arka ucunda gecikme mertebesinde. Büyük
  modellerde TIDL ARM çekirdeklerinin yükünü alıyor.
- Yük altında aynı kesişim; CPU p99 kuyrukları çok daha fazla büyüyor (ör. ×2 batch 1: CPU p99 8,59 ↔ TIDL 1,31 ms).
- **Batch 32 çıktıları CPU ile tutmuyor** (bilgi amaçlı denetim, ön kayıttan sonra eklendi, karara girmez): argmax
  uyumu 0,50–0,75, bir sıra kaydırma farkı en çok 0,80; batch 1 ve 8'de argmax uyumu 1,0 (`w2_b8` 0,875). Batch 32
  sayıları bu giderilmeden kullanılabilir hız olarak sunulmaz; yalnızca hız sondasıdır.
- Sondalar eğitilmemiştir, doğruluk iddiası yoktur. Grafik (`oran_grafigi.png`) kartta matplotlib olmadığı için aynı
  JSON'dan bilgisayarda üretildi.

**Geniş model (ADR-0026; `benchmarks/dogrulama_2026-12-16/genis_model/`, kart dışı). Sonuç olumsuz.** ADR-0025'in
devamı: jüri tarifiyle (E08yfw) eğitilen ×2 (E09w2, 32-64-128) ve ×4 (E09w4, 64-128-256) genişlikli TinyMotionNet,
tohum 1–3, yalnızca doğrulama bölmesi; test verisi okunmadı. Kural (A) doğrulukta ve sağlamlıkta E08yfw'den geri
kalmamayı, (C) INT8 TIDL derlemesinde 1 alt-graf / tüm düğümler C7x ve emüle INT8 ↔ FP32 argmax uyumu ≥ 0,99'u
ister (`karar_a_c.json`, `saglamlik.json`, `derleme/*/`):

| Kural | E09w2 (1.614.208 MAC) | E09w4 (6.112.000 MAC) | Eşik (E08yfw) |
|---|---|---|---|
| (A) val macro F1, 3 tohum ort. | 0,929347 | 0,931384 | ≥ 0,918554 |
| (A) flip180x / rot_random ort. | 0,915087 / 0,748413 | 0,927346 / 0,752645 | ≥ 0,904132 / ≥ 0,733367 |
| (C) alt-graf, C7x düğüm | 1, 11/11 | 1, 11/11 | 1, tümü |
| (C) emüle INT8 ↔ FP32 argmax uyumu (n=258) | **0,9574** (247/258) | **0,9767** (252/258) | ≥ 0,99 (jüri modeli 0,9922) |
| Sonuç | (A) geçti, (C) **geçmedi** | (A) geçti, (C) **geçmedi** | |

İki aday da FP32'de jüri tarifinden daha doğru, ama INT8 derlemesi FP32 kararlarını jüri modeli kadar korumuyor
(uyumsuzluklar normal ↔ anormal titreşim arasında). Seçilen aday yok: isteğe bağlı model klasörü eklenmedi, jüri
modeli değişmedi; (B) LOMO ön kayıtta planlandığı gibi koşulmadı. Kart betiği (`scripts/board_wide_model_check.sh`)
hazır, ama paket "bilgi amaçlı" işaretli: kart ölçümü sonucu değiştiremez. Eğitim koşularının `run.json`'u kod
commit'ini kaydetmedi (ADR-0026 "Plandan sapmalar" 5).

**Geniş model INT8 kalibrasyon ızgarası (ADR-0028; `benchmarks/dogrulama_2026-12-16/genis_model_kalibrasyon/`, kart
dışı). Sonuç olumsuz.** ADR-0026'nın (C) başarısızlığı görüldükten sonra tasarlanan takip: aynı iki aday (tohum 1,
yeniden eğitim yok), aday başına sabit 6 hücreli TIDL derleme ızgarası; seçim S1 = `val_emul_258` üzerinde, S2
(doğrulama bölmesinde S1 ile indeksçe ayrık 510 pencere) yalnızca geçen bir hücre için tek bakış. Eşik ADR-0026 ile
aynı: 1 alt-graf / tüm düğümler C7x ve emüle INT8 ↔ FP32 argmax uyumu ≥ 0,99 (`karar.json`, `secim_s1.json`,
`kumeler.json`, `derleme/`):

| Hücre | E09w2 S1 uyum (n=258) | E09w4 S1 uyum (n=258) |
|---|---|---|
| G0 (ADR-0026 ayarı: 64 kare, 5 yineleme) | 0,9574 (247) | 0,9767 (252) |
| G1 (510 kare, 25 yineleme) | 0,9186 (237) | 0,9225 (238) |
| G2 (G1 + kanal başına ağırlık) | 0,9186 (237) | 0,9225 (238) |
| G3 (G1 + ilk evrişim ve doğrusal 16 bit) | 0,8992 (232) | 0,9264 (239) |
| G4 (G1 + üç evrişim ve doğrusal 16 bit) | 0,8992 (232) | 0,9264 (239) |
| G5 (G1 + `tensor_bits=16`) | 0,9070 (234) | 0,9264 (239) |

Her hücre 1 alt-graf, 11/11 düğüm C7x; hiçbiri 0,99'a ulaşmadı, G1–G5 G0'dan da düşük (tam 16 bit dahil). Seçilen
hücre yok: S2'ye adaylar için bakılmadı, model klasörü eklenmedi, jüri modeli değişmedi. G0, ADR-0026'nın emülasyon
çıktılarını birebir yeniden üretti. G2'nin emüle çıktıları G1 ile bayt bayt aynı (kanal başına seçenek etkisizdi);
ölçülen 16 bit katman sayısı plandan farklı (G3 5, G4 8, G5 8). G1–G5 G0'a göre kalibrasyon kümesini, kare sayısını
ve yineleme sayısını birlikte değiştirdiği için düşüşün nedeni bu çalışmada ayrılamaz. Bilgi: jüri modelinin
gönderilen artefaktları aynı emülasyonda S1'de 0,9922 (256/258), S2'de 0,9882 (504/510); yani 0,99 eşiği jüri
modelinin kendi düzeyindedir. S2 yalnızca indeks düzeyinde ayrıktır (örtüşen pencereler); derlemelerin ön kayıt
commit'inden sonra koşulduğunun zamanlama kanıtı zayıftır (ADR-0028 "Plandan sapmalar" 4, 7).

**Sensör zinciri v2 (ADR-0027; kart dışı `benchmarks/dogrulama_2026-12-16/zincir_v2/`, kart
`benchmarks/o1_2026-12-16/zincir_v2/`).** ADR-0023 kart denetiminde kalan `ardupilot-1125` için isteğe bağlı uygulama (`TINY_AERO_CHAIN_IMPL=v2`):
kaynaşık ham boşaltma yolu, FIFO boşaltması başına 4 yerine 2 `ioctl`, olay başına FIFO tanılama satırı. **E1
(kapı): geçti**, simülatörde v2 ve v1 birebir aynı çıkış (26/26 test); bu yüzden ADR-0023 öykünme sonucu (0,9031) v2
için de geçerlidir. **E2 (bilgi amaçlı, simülatör):** okuma döngüsü iş parçacığının CPU'su, giriş örneği başına,
5 tekrarın ortancası:

| Ortam | v1 (µs) | v2 (µs) | v2 / v1, simüle veri yolu hariç | v2 / v1, veri yolu dahil | `ioctl` / giriş örneği v1 → v2 |
|---|---|---|---|---|---|
| Geliştirme Mac'i (arm64) | 7,69 | 3,10 | 0,403 | 0,654 | 0,500 → 0,250 |
| ARM64 konteyner (Neoverse-N1) | 14,92 | 6,04 | 0,405 | 0,681 | 0,500 → 0,250 |

Bu oranlar kartın CPU'sunu öngörmez (spidev sistem süresi ve SPI saati simülatörde yok). **Kart denetimi
(2026-12-16, `scripts/board_chain_v2_check.sh`, 26 dk): GEÇMEDİ.** Ön koşuda (SPI 1/4/7 MHz × boşaltma 8/12, 40 s)
2/6 ayar temizdi; seçilen SPI 1 MHz, boşaltma 12 (CPU %24,5). ADR-0023 kural 2 eşikleriyle 600 s:

| Koşu | FIFO sıfırlaması / okuma hatası / düşen | Süreç CPU'su | Hız (Hz) | Geçersiz pencere |
|---|---|---|---|---|
| `dlpf` (referans) | 5 / 1 / 64 (4 `misaligned` + 1 açılış) | %30,83 | 376,37 | 0 |
| `ardupilot-1125` v2 (aday) | **6 / 0 / 146** (hepsi `misaligned`) | **%46,65** (+15,82 puan; sınır +10) | 376,44 | 0 |

Öz-test `rehearsal_summary.py` çıkış 3 (`read_errors=1`; ilk örnekten ≈ 0,34 s önceki açılış olayı, 0 düşen örnek);
iki 8 Hz bölümü 0,295 / 0,276 s'de algılandı. Üç koşul kaldı; varsayılan `dlpf` kalır, v2 isteğe bağlı durur. CPU
farkının +13,29 puanı sistem (spidev), +2,54 puanı kullanıcı süresi; v1'de (2026-12-15) fark +36,64 puandı.
`misaligned` sıfırlamaları `dlpf`'de de görüldüğü için v2'ye özgü değildir
([`o1_2026-12-16/OZET.md`](../benchmarks/o1_2026-12-16/OZET.md)).

**Canlı sensör arızası enjeksiyonu (ADR-0029; `benchmarks/dogrulama_2026-12-16/sensor_ariza/`, kart dışı; kart
ölçümü değildir).** Gerçek akışa okunduktan sonra yazılımda dört arıza eklenir (`live --stimulus inject-freeze |
inject-dropout | inject-saturate | inject-gyro-drift`, ya da tek koşuda kontrol komutu `on <arıza>`); enjekte edilen
her örnek **simülasyon verisidir** (kaynak `+inject`, günlükte `simule`). Kapı K1 (beklenen neden, beklenen sürede),
K2 (en çok 3 pencerede dönüş), K3 (önce / sonra 120 s dinlenmede sıfır sensör alarmı), K4 (etiket):

| Koşu | Ortam | K1 | K2 | K3 önce / sonra | K4 | Karar |
|---|---|---|---|---|---|---|
| 1. benzetici (ön kayıtlı adım) | `SimClock`, Mac | 4/4 | 4/4 | geçti / geçti | geçti | **GEÇTİ** |
| 2. kuru çalıştırma (ön kayıtlı adım) | ARM64 konteyner, `--network none`, gerçek zaman | 3/4 (kesinti) | 4/4 | KALDI / KALDI | geçti | **KALDI** |
| bilgi: aynı komutun tekrarı | aynı | 4/4 | 4/4 | geçti / KALDI | geçti | KALDI |
| bilgi: plan dışı | Mac, gerçek zaman, aynı anda başka yük | 3/4 (jiroskop) | 2/4 | KALDI / KALDI | geçti | KALDI |

Benzeticide donma 2. pencerede `frozen_accel` + `frozen_gyro`, kesintide ilk pencerede `timestamp_gap`, doyma ilk
pencerede `saturation`, jiroskop bayrağı eşik geçişinden 4,395 s sonra (sınır 5,43 s); her arızadan sonra 1.
pencerede dönüş; önce / sonra fazlarında 1406 / 1407 pencerede sıfır alarm. ARM64 kuru çalıştırma enjeksiyondan
bağımsız nedenle kaldı: `--cpus=1.5` konteynerde gerçek zamanlı yoklama 32 kez geç kaldı, 37 örnek yuvası düştü;
dinlenmede önce 10 / sonra 27 geçersiz pencere (`timestamp_gap`). Kesinti K1'i de bu yüzden kaldı (enjeksiyondan
0,16 s önce bir ana makine boşluğu durum makinesini zaten `SENSOR_INVALID`'e almıştı). Eşikler değiştirilmedi.
Notlar: kesinti başlangıcı, boşluktan sonra teslim edilen ilk örnektir (gerçek etkinleşme ≈ 32 ms önce; arşiv
günlüklerinde yok); 600 s'lik kart dinlenme kanıtı FIFO kipindedir, kart betiği yoklama kipini kullanır; arşiv
dosyaları koşunun commit'ini kaydetmez. Kart koşusu (`sudo bash scripts/board_sensor_fault_check.sh`, ~8 dk, kart
hareketsiz, yoklama kipi, TIDL) 2026-12-16'da yapılmadı; ARM64 adımı geçmediği için kart sonucu "kart dışı kapıdan geçmiş"
diye sunulmaz.

**Kart sonucu (2026-12-17, `benchmarks/o1_2026-12-17/sensor_ariza/`): KALDI.** K1 4/4, K2 4/4, K4 geçti: dört
simüle arızanın dördü gerçek IMU akışında beklenen nedenle yakalandı (jiroskop bayrağı eşik geçişinden 4,509 s sonra),
her birinden sonra 1 pencerede dönüş. K3 önce / sonra KALDI: 141 / 27 geçersiz pencere, 36 / 7 `SENSOR_INVALID` olayı
(`timestamp_gap`); koşu boyunca sürücü 4.751 örnek kaybı, 4.518 geç, 10.859 yinelenen örnek saydı, FIFO sıfırlama 0.
Ön değerlendirme: betiğin okuma kipi (FIFO değil) örnek kaçırıyor; kesin neden incelenmedi. Kural gevşetilmedi
([`o1_2026-12-17/OZET.md`](../benchmarks/o1_2026-12-17/OZET.md)).

**Dinlenmede sensörler arası tutarlılık (ADR-0030; `benchmarks/dogrulama_2026-12-16/tutarlilik/`, kart dışı). Sonuç
olumsuz.** İsteğe bağlı `ConsistencyMonitor` (`TINY_AERO_CONSISTENCY=1`; varsayılan kapalı; yalnızca ek çıktı ve pano
kartı) yalnızca dinlenme pencerelerinde yerçekimi normu, ivme ↔ jiroskop tutarsızlığı ve takılı eksen bayrakları;
jiroskop bias ↔ sıcaklık etiketi yalnızca bilgi:

| Denetim | Sonuç |
|---|---|
| K1: kart ham dinlenme (O1 2026-12-11 kaydı, 60 s, 700 dinlenme penceresi) | 0 bayrak (norm 0,9883–0,9916 g, eğim ≤ 0,074°, jiroskop artığı ≤ 0,053 °/s) |
| K1: doğrulama `NO_FAULT4` IMU 0 / IMU 2 (211 / 211 dinlenme penceresi) | 0 bayrak |
| K1: `NO_FAULT4` IMU 1 | 0 dinlenme penceresi, ölçülemedi |
| K2: tespit (IMU 0 ve 2, 40 deneme) | 40/40: ölçek +%5 4/4, jiroskop +1 °/s 12/12, takılı kanal 24/24; jiroskop 1., diğerleri 2. dinlenme penceresinde |
| K2: her tür üç IMU'da | **sağlanmadı** (yalnız IMU 0 ve 2) |
| Bilgi: kart JSONL vekili (5 günlük) | 0 açılış; bias değişimi en çok 0,129 °/s |
| Bilgi: CPU, dinlenme penceresi başına | ARM64 konteyner ort. 75 µs (p99 139 µs; arşivli betikle yeniden koşu ort. 74 µs); Mac ort. 84 µs; kartta ölçülmedi |

Karar ön kayıtlı kurala göre **olumsuz**: dağıtılmış dinlenme kapısı `NO_FAULT4` IMU 1'in yer gürültüsünü (ivme AC
RMS ≈ 0,08–0,09 m/s², kapı 0,060) dinlenme saymadığı için kapsama koşulu sağlanmadı; kapı değiştirilmedi. Sıcaklık
dalı (`sicaklik_iliskili`) gerçek veride hiç çalışmadı (kart kaydında sıcaklık yok, doğrulama verisinde aralık
< 1 °C). Kart betiği (`scripts/board_consistency_check.sh`, ~9 dk, en çok 10, isteğe bağlı; ARM64 kuru çalıştırması
SİMÜLASYON etiketli) 2026-12-16'ya kadar kartta koşulmadı. Yalnızca doğrulama bölmesi ve kart dinlenme kayıtları kullanıldı.
2026-12-17'de kart betiği koşuldu (bilgi, karara girmez; `benchmarks/o1_2026-12-17/tutarlilik/ozet.json`): 480 s
dinlenmede 0 bayrak açılışı, yerçekimi normu 1,016 g, eğim 0,03°.

**Yük altında uçtan uca gerçek zamanlılık (ADR-0031; ön kayıt; kart koşusu 2026-12-16: EKSİK; yeniden koşu 2026-12-17: GEÇTİ).** Soru: başka süreçler CPU'yu meşgul
ederken canlı zincir (FIFO kipi okuma → pencere → çıkarım → karar) sensör örneği kaybeder mi, pencere geçersizleşir
mi, son tarihi kaçırır mı; isteğe bağlı çekirdek sabitleme + `SCHED_FIFO` (`live --cpu-affinity C --rt-priority 50`)
bunu korur mu. Matris: {`bosta`, `yuk` (çıkarım çekirdeği dışındaki her çekirdekte bir meşgul döngü)} × {`tidl`,
`cpu`} × {`varsayilan`, `rt`}, hücre başına 120 s, adım 32 (`hop_ms` 85,33). Kural (yalnızca `yuk_*_rt` hücreleri,
iki arka uçta): R1 sıfır FIFO sıfırlaması / okuma hatası / düşen örnek / kuyruk taşması; R2 sıfır geçersiz pencere;
R3 pencere gecikmesi p99 ≤ `hop_ms`'nin yarısı ve sıfır son tarih kaçırma; R4 p99, aynı yükteki varsayılan
hücreden kötü değil (pay: 1 ms ile varsayılan p99'unun %10'undan büyüğü). Karar GEÇTİ / KALDI / EKSİK
(EKSİK: geçersiz ya da eksik hücre). Kart betiği `sudo bash scripts/board_rt_load_check.sh` (~18–20 dk; çıktı
`benchmarks/o1_<tarih>/rt_yuk/`).

**Kart sonucu (2026-12-16, `benchmarks/o1_2026-12-16/rt_yuk/`): EKSİK.** Hiçbir kural kalmadı; TIDL'de R1–R4,
CPU'da R1–R3 geçti; CPU için R4 değerlendirilemedi çünkü gerekli `yuk_cpu_varsayilan` hücresi geçersiz (G6).

| Hücre (yük altında) | win p50 / p99 / max (ms) | e2e p99 / max (ms) | Son tarih kaçırma | FIFO sıf. / okuma hatası |
|---|---|---|---|---|
| `yuk_tidl_varsayilan` | 10,07 / 28,60 / 65,65 | 49,43 / 115,74 | 0 | 0 / 0 |
| `yuk_tidl_rt` | 9,87 / **11,62** / 13,11 | **33,58** / 35,31 | 0 | 0 / 0 |
| `yuk_cpu_rt` | 9,54 / 11,20 / 12,58 | 33,31 / 53,58 | 0 | 0 / 0 |
| `yuk_cpu_varsayilan` (geçersiz) | 9,44 / 29,17 / 49,35 | ölçü geçersiz (aşağıda) | 0 | 1 / 1 |

R4 (TIDL): 11,62 ≤ 28,60 + 2,86 = 31,46 ms. Boşta hücrelerinde win p99 12,01–13,08 ms; iki boşta RT hücresinde birer
koşu ortası FIFO sıfırlaması (16 / 17 düşen örnek; R1 yalnızca `yuk_*_rt`'ye uygulanır). Geçersiz hücrede IMU
baştan ≈ 2 kat çerçeve verdi (752,4 Hz; `timestamp_reanchors` 2790), örnek zaman damgaları ana makine saatinin
ilerisine kaydı ve e2e negatif çıktı (p99 −679,88 ms; özetteki "max 0,00" sayacın başlangıç değeriydi, oturumdan
sonra `runtime.py`'de düzeltildi); 1406 pencere 59,95 s'de doldu, yük 65,007 s'de durdu (< 120 s). Sonuç yoktur;
hücre yeniden koşulmalıdır. ARM64 Ubuntu 22.04 konteynerinde (simüle IMU, O1 değil) kuru çalıştırma yalnızca betiklerin
çalıştığını ve RT yolunun Linux ARM64'te uygulandığını gösterir; TIDL hücreleri kart dışında koşamadığından kuru karar
beklendiği gibi EKSİK'tir ve sayıları burada sonuç olarak yazılmaz. Bilinen sınır: yük çıkarım çekirdeğini boş
bıraktığı için R4 RT'nin zarar vermediğini sınar, kazancını değil ([`LIMITATIONS.md`](LIMITATIONS.md) md. 33).

**Kart sonucu, yeniden koşu (2026-12-17, `benchmarks/o1_2026-12-17/rt_yuk/`): GEÇTİ.** Aynı betik, matris ve kural;
kod `52240e5` (sürücü çerçeve hızı denetimi dahil). 8/8 hücre geçerli; TIDL ve CPU'da R1–R4 geçti. Bu yeni bir
koşudur; 2026-12-16 kararı (EKSİK) değişmez.

| Hücre (yük altında) | win p50 / p99 / max (ms) | e2e p99 / max (ms) | çıkarım p99 (ms) | Son tarih kaçırma | FIFO sıf. / okuma hatası / kayıp |
|---|---|---|---|---|---|
| `yuk_tidl_varsayilan` | 10,24 / 16,78 / 40,72 | 36,41 / 64,62 | 3,61 | 0 | 0 / 0 / 0 |
| `yuk_tidl_rt` | 9,92 / **11,66** / 14,59 | 34,03 / 52,36 | 1,83 | 0 | 0 / 0 / 0 |
| `yuk_cpu_varsayilan` | 9,75 / 14,64 / 37,05 | 35,36 / 51,10 | 2,44 | 0 | 0 / 0 / 0 |
| `yuk_cpu_rt` | 9,52 / **11,14** / 12,14 | 33,62 / 50,19 | 1,49 | 0 | 0 / 0 / 0 |

R4: tidl 11,66 ≤ 16,78 + 1,68 = 18,46 ms; cpu 11,14 ≤ 14,64 + 1,46 = 16,10 ms. Boşta hücrelerinde win p99 11,81–13,09 ms;
bütün hücrelerde geçersiz pencere, FIFO sıfırlaması, `rate_faults` ve `timestamp_reanchors` 0; süreç CPU payı
%28,9–29,7. 2026-12-16'daki ≈ 2 kat çerçeve hızı bu koşuda görülmedi. Sınırlar aynıdır (tek koşu, tek kart; R4
kazancı değil zarar vermemeyi sınar).

## Model boyutu

| Öğe | Değer |
|---|---|
| Öğrenilebilir parametre | v1: 21.219 (hedef ≤ 100K; BN katlandıktan sonra ONNX'te 21.051). **v2: ONNX'te 24.254** (gövde + sınıflandırma başlığı v1 ile aynı + şiddet başlığı) |
| MAC / pencere | v1: 940.320; **v2: 943.488** |
| ONNX FP32 dosyası | v1: 86.462 bayt; **v2: 99.994 bayt** |
| TIDL artefaktları (`subgraph_0_tidl_net.bin` + `subgraph_0_tidl_io_1.bin`) | v1: 1.327.532 + 189.208 bayt; **v2: 1.349.708 + 189.208 bayt** |
| TIDL bölümleme | v1: 1 alt-graf, 11/11 düğüm; **v2: 1 alt-graf, 14/14 düğüm** C7x'te (derleyici raporu, x86; v2 gerçek O1'de TIDL günlüğüyle doğrulandı) |

## Mühendislik hedefleri ↔ ölçülen

| Hedef | Ölçülen | Durum |
|---|---|---|
| Macro F1 ≥ 0,90 | 0,950 (test, ARM64 CPU) / 0,9499 (test, **O1 TIDL**) | karşılandı (tek test motoru; LOMO aralığı daha düşük, yukarıda) |
| INT8 kaybı ≤ 2 puan | ≈0,005 yüzde puanı (emülasyon); O1'de macro F1 0,9499 ↔ CPU FP32 0,9500, karar uyumu 0,983 | karşılandı (O1'de) |
| O1 gecikmesi ≤ 10 ms | 1,47 ms (resmî betik, TIDL); 1,06 ms (CPU) | karşılandı (O1'de) |
| Parametre ≤ 100K | 24.254 (v2, ONNX) | karşılandı |
| RSS ≤ 256 MB | 60,6 MB (O1, resmî betik); 15 dk canlıda 59,8 MB | karşılandı (O1'de) |
| %100 çevrimdışı | resmî betik internetsiz çalıştı (ARM64 konteyner ve O1, `internetsiz: true`) | karşılandı (O1'de) |
