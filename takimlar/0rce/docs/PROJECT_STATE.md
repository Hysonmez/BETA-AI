# Proje durumu

Son güncelleme: 2026-12-15 (ADR-0026 / ADR-0027 / ADR-0028 / ADR-0029 / ADR-0030 eklendi). Genel durum: **YAZILIM HAZIR / `main` GERÇEK O1'DE TEMİZ KLONDAN YENİDEN DOĞRULANDI (2026-12-14) / DEMO VİDEOSU YAYIMLANDI (LİSTE DIŞI) / RESMÎ REPOYA PR BEKLİYOR**.

Kısaca: ilk uzaktan erişim oturumunda resmî `calistir.py` kartta TIDL ile `basarili` döndü
([`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md)). İkinci oturumda (2026-12-14)
`main`'in temiz klonundan aynı sonuç alındı (`commit_disi_degisiklik: false`), FIFO okuma kipi kartta doğrulandı,
hızlandırıcı ölçümü tekrarlandı ve demo videosu çekildi ([`benchmarks/o1_2026-12-14/`](../benchmarks/o1_2026-12-14/OZET.md)).
Üçüncü oturumda (2026-12-15) iki ön kayıtlı kart denetimi yapıldı: yazılım sensör zinciri kural 2'yi geçmedi (ADR-0023,
varsayılan `dlpf` kalır) ve TIDL ↔ CPU ölçekleme ölçüldü (ADR-0025; [`benchmarks/o1_2026-12-15/`](../benchmarks/o1_2026-12-15/)).
Ardından iki ön kayıtlı kart dışı çalışma eklendi: geniş model (ADR-0026, olumsuz: INT8 uyum kuralı geçmedi) ve
sensör zinciri v2 (ADR-0027, kart dışı E1 geçti, kart denetimi bekliyor). Geniş model için sonradan tasarlanan INT8
kalibrasyon ızgarası da olumsuz çıktı (ADR-0028, kart dışı: 12 hücrenin hiçbiri 0,99 uyuma ulaşmadı).
Sonra iki ön kayıtlı sensör sağlığı çalışması eklendi, ikisi de kart dışı: canlı sensör arızası enjeksiyonu (ADR-0029;
benzetilmiş ICM-20948 ile benzeticide geçti, ARM64 kuru çalıştırmada ana makine zamanlama boşlukları yüzünden kaldı, kart koşusu yok) ve isteğe
bağlı dinlenme tutarlılık izleyicisi (ADR-0030; tespit iyi, ama ön kayıtlı kapsama koşulu yüzünden olumsuz, varsayılan kapalı).
Jüri modeli, ayarlar ve demo videosu değişmedi.
Video YouTube'a liste dışı yüklendi: https://youtu.be/DUqiuAoEDVY. Teslim son tarihi 20 Aralık 2026 23.59 TSİ.

## Tamamlananlar
- Resmî şartname, doküman sayfaları, `olcum/` betikleri ve forum Edge AI kategorisi incelendi; uyumluluk matrisi: [COMPETITION_COMPLIANCE.md](COMPETITION_COMPLIANCE.md).
- Fork ve takım klasörü `takimlar/0rce/`; `olcum/kontrol.py --takim 0rce` hatasız.
- Runtime: sensör soyutlaması (ICM-20948 SPI, CSV oynatma, sentetik), doğrulayıcı, ONNX/TIDL backend politikası, olay durum makinesi, CLI, çevrimdışı pano; 746 otomatik test (2026-12-15, `python -m pytest -q tests`: 746 passed, ADR-0030 birleştirmesinden sonra; [TESTING.md](TESTING.md)).
- Sağlık katmanı: sağlık skoru ve sağlık uyarısı (kademeli düşüş; öncü süre iddia edilmez), açıklanabilir alarm, bilinmeyen örüntü dedektörü, jiroskop sapma izleme; doğrulama ham çıktıları `benchmarks/dogrulama_2026-12-09/`.
- Tek komutlu demo başlatıcı `scripts/demo.sh` ([DEMO_GUIDE.md](DEMO_GUIDE.md)).
- E04 (dar ağ, 2.723 parametre): doğrulama 0,967 ± 0,007 (3 tohum; yeniden çalıştırıldı).
- Veri: UAV-FD, uçuş bazlı ayrım, 375 Hz, ön kayıtlı 480 pencerelik test seti.
- Deneyler: örnekleme hızı, E01–E08 ve dayanıklılık deneyleri, H1/H2/H5; seçim kuralı ADR-0006/0007 → `tmn-w-375hz-dcyf-v1`.
- TIDL 11_00_06_00 derlemesi (v1): 1 alt-graf, 11/11 düğüm C7x'te (x86 derleyici raporu). v2'nin 14/14 düğümü gerçek O1'de TIDL günlüğüyle doğrulandı.
- Model dondurulduktan sonra test değerlendirmesi: resmî `calistir.py`, ARM64 Ubuntu 22.04 konteynerinde internetsiz `basarili`, macro F1 0,9500; TIDL INT8 emülasyonu 0,9499.
- **v2 (2026-12-10), `tmn-w-375hz-dcyf-sev-v2`:** çok çıkışlı ONNX (`logits` / `severity_logits` / `embedding`), 24.254 parametre, TIDL'de 1 alt-graf 14/14 düğüm (x86 derleyici raporu); sınıflandırma yolu v1 ile bit düzeyinde aynı. Resmî betik v2 ile ARM64'te `basarili` (macro F1 0,949951).
- Hasar şiddeti başlığı (ADR-0008): görülmemiş M4 motorunda tek seferlik test macro F1 0,801; `test-seti/` gerçek örneklerinde 0,802 CPU / 0,789 TIDL INT8 emülasyonu.
- Öğren ve izle (ADR-0009): `tiny_aero learn` + `--baseline`; bands öznitelikleri (değiştirilmiş seçim kuralı belgelendi); test (bir kez): diğer sağlam uçuşta yanlış alarm 0, AUROC 0,937.
- Canlı spektrogram, pano kartları ("Hasar şiddeti", "Öğren ve izle"); oynatma panoda hiçbir zaman CANLI görünmez.

- Güven kalibrasyonu (ADR-0010, çevrimdışı analiz; ECE `degerlendir.sh` çıktısında), arızalı motor konumu araştırması (ADR-0011, eşik altı → sınırlama), `tiny_aero profile` (ARM64 1,48 ms/pencere), TIDL karışık hassasiyet çalışması (INT8 korundu).

- Kart günü araçları (ADR-0012): `scripts/board_day.sh` (tüm kart ölçümleri tek komutla), `training/device_update.py` (yalnızca sınıflandırma başlığı uyarlanır; şiddet başlığı korunur; jüri modeli değişmez). Sentetik kayıtlarla uçtan uca denendi: TIDL 14/14, emülasyon uyumu 1,00.

- Uzaktan erişim demosu (ADR-0013; forum /t/1049): IMU öz-test uyarımı (`live --stimulus selftest`, `scripts/stimulus.sh`), etiketli yazılım enjeksiyonu yedeği, pano uyarım bandı, `scripts/demo_remote.sh`, `tiny_aero selftest` ölçümü; simülasyonda (varsayılan öz-test büyüklükleri) kare dalgada cihaz anomalisi 0,33–0,46 s, 50 ms darbe yalnızca ≥25 mg varsayımında algılandı, dinlenmede yanlış bölüm 0. Forum cevabı belgelerle çelişiyor (BLOCKERS B9).

- Uzaktan oturum araçları: `scripts/remote_session.sh` (ön kontrol, ölçümler, otomatik demo provası, sonuç paketi), `scripts/rehearsal_summary.py`, `scripts/unpack_results.sh` (sha256 ve yol denetimi), pano tek ekran demo görünümü (`?view=demo`: manşette "öğren ve izle" cihaz anomalisi kartı; İHA kartı ADR-0018 gereği "eğitim alanı dışında" notuyla küçük; kanıt şeridinde sağlayıcı, pencere başı gecikme, işlenen pencere, pencere aralığı, kimlik kaydından kart/`host_id`, veri tazeliği, saat; `LIVE` yalnızca karttaki sensör, bitmemiş koşu ve ≤5 s taze veriyle).

- Kuru çalıştırma (`remote_session.sh --dry-run`): simüle IMU + CPU ile tüm oturum akışı ARM64 konteynerinde root olarak gerçek zamanda çalıştı (prova, demo_remote, base64 paketi).

- Ürün modu (ADR-0014): `serve` (yapılandırma, döndürme, otomatik toparlanma, `status.json`), systemd birimi, pasif MAVLink v2 telemetrisi (pymavlink ile bayt bayt aynı), `scripts/quality_gate.sh`.

- Olay düzeyinde değerlendirme (ADR-0015) ve alarm kalıcılığı seçimi (ADR-0016): test uçuşlarında yanlış alarm 8 → 3 (117 s), tespit 4/4 (hafif hasarda 4,7–4,9 s); yeni varsayılan giriş 6 pencere.

- "n pencerenin k'sı" oylamalı alarm (ADR-0017): eğitim+doğrulamada mevcut kuraldan iyi çıkmadı; ön kayıtlı kural gereği mevcut kural korundu, **test koşulmadı**; oylama modu kodda var ama kapalı.

- Dış doğrulama (ADR-0018, DronePropA, sıfır atış): sınıflandırıcı şans düzeyinde (pencere AUROC 0,475 / 0,481), öğren ve izle 0,58–0,59; projenin en önemli genelleme sınırlaması olarak raporlandı.

- Sensör zinciri eşlenmiş dış doğrulama (ADR-0019, ön kayıtlı, tek çalıştırma): girdi genliği eşlendiğinde de sınıflandırıcı AUROC 0,449 (≤ 0,60); "platform sınırı" yargısı korundu. Öğren ve izle SP2'de 0,74–0,90, SP1'de 0,58–0,66; karıştırıcı nedeniyle aktarılabilirlik kanıtı sayılmadı (`benchmarks/dis_dogrulama_dronepropa_v2.json`).

- Alan içi istatistiksel sağlamlık (ADR-0020, test verisine dokunulmadı; ADR-0020 analizleri tohum 1): LOMO gerçek veri F1 ortancası resmî 0,5624 / 2 sınıf 0,7399, test 0,9249 aralığın üstünde (başlık iyimser; LOMO tohum 2 ve 3 sonradan ADR-0022 (B) ile koşuldu: tohum ortalamalarının ortancası 2 sınıf 0,7327, resmî 0,5765, `benchmarks/dogrulama_2026-12-14/lomo_cnn_tohum_1_3.json`); OOF'ta (6, 3) 29 yanlış alarm bölümü, bütçeye uyan aday yok, varsayılan değişmedi; öğren-izle ×1,5 eşiği oturumlar arasında yanlış alarm veriyor, CUSUM önerildi; darbe sınıfı kısa biçimlere genelleşiyor; şiddet uçuş kimliğinden ayrıştırılamadı (negatif kontrol 0,7219); DLPF öykünmesi mevcut ayarda ~0,10 kayıp (`benchmarks/dogrulama_2026-12-12/`).

- **Gerçek O1 oturumu (2026-12-11, uzaktan erişim kartı):** Edge AI paketi oturumda kuruldu (1 yeniden başlatma). Resmî `calistir.py` TIDL ile `basarili` (macro F1 0,9499, `tidl_aktif` 1, TIDL ↔ CPU uyumu 0,9833, 1,47 / 1,54 ms); canlı ICM-20948 375,0 Hz; öz-test tepkisi güçlü (ivme ~437–533 mg); TIDL + öz-test demo provası (cihaz anomalisi 0,60–0,92 s, dinlenmede yanlış bölüm 0); servis + MAVLink 60 s (1195 çerçeve, 0 hata); 15 dk TIDL dayanıklılık testi (yanlış alarm 0, RSS sabit 59,8 MB). Olumsuz bulgular: TIDL bu modelde CPU'dan hızlı değil (1,37 ↔ 1,06 ms) ve CPU yükünü azaltmıyor (%44,1 ↔ %40,9); yoklamalı okuma 15 dakikada pencerelerin %2,4'ünü geçersiz kıldı (`benchmarks/o1_2026-12-11/`). Oturumda bulunan çıktı yolu hatası `board_day.sh`'ta düzeltildi (`055f130`).

- Donanım FIFO okuma kipi (`7c21116`, ilk O1 oturumundan sonra): isteğe bağlı (`--imu-read-mode fifo` / `TINY_AERO_IMU_READ_MODE`); varsayılan `poll` kaldı; FIFO + öz-test uyarımı 2026-12-14 demo çekiminde kartta çalıştı (tek oturum; [SENSOR_INTEGRATION.md](SENSOR_INTEGRATION.md) §3b).

- **İkinci gerçek O1 oturumu (2026-12-14, uzaktan erişim kartı; [`benchmarks/o1_2026-12-14/`](../benchmarks/o1_2026-12-14/OZET.md)):** `main`'in temiz klonundan (`ea64bcf`) resmî `kontrol.py` → `0rce: uygun`, `calistir.py` → `basarili`, macro F1 0,949904, `tidl_aktif` 1, `commit_disi_degisiklik: false`; FIFO kipi 240 s TIDL testinde geçersiz pencere 0 (`poll`: %2,4), etkin hız 376,6 Hz, yanlış alarm 0; `tidl_perf.py`: ortanca gecikmede TIDL hâlâ CPU'dan hızlı değil (boşta p50 1,201 ↔ 0,887 ms); demo videosu çekildi (yayımlanan çekim `take_193452`: 64 s, tek çekim, TIDL, okuma kipi `fifo`, 609 pencerede geçersiz 0; öz-test uyarımı ekranda simüle diye yazılı; cihaz anomalisi 0,29 / 0,28 s sonra, dinlenmede cihaz alarmı yok; aynı gün `poll` kipli ilk çekimde 236 geçersiz pencere).

- Tek randevuda çekim için `demo_remote.sh --prepare` / `--show --auto-stimulus` / `--cpu` / `--stop` ve ön kayıtlı öz-test kuralı (ADR-0013 ek 2026-12-12); `--prepare` ve `--show --auto-stimulus` 2026-12-14'te gerçek O1'de çalıştı (`benchmarks/o1_2026-12-14/demo_cekim/`); `--cpu` yalnızca kart dışında kuru çalıştırmayla denendi.

- ADR-0021 (ön kayıtlı genelleme denemeleri, LOMO): üç aday da olumsuz; jüri modeli değişmedi ([LIMITATIONS.md](LIMITATIONS.md) md. 27).

- Belgeler (2026-12-11): README'ye "Bir bakışta" bloğu, test erişim kaydının tamamlanması, DronePropA atfı, ham kanıt dizini (`benchmarks/README.md`), güven aralıkları (`benchmarks/guven_araliklari.json`), teknik rapora ADR-0017/0018.

- Belgeler (2026-12-15): README'ye "Değerlendirme ölçütlerine göre kanıt" tablosu (organizatörün değerlendirme sayfasındaki hükümler aynen; her sayı aynı satırın "Kaynak" sütunundaki dosyada birebir geçer, alıntılar sayfanın arşiv kopyasında ([kaynaklar/](kaynaklar/degerlendirme_sayfasi_2026-12-15.md)) geçer; `scripts/check_evidence_map.py` ve `tests/test_evidence_map.py` denetler; son üç satır sayfanın "Demo videosu" hükümleri, videoda olanla videonun dışındaki destekleyici kanıt ayrı yazıldı); uyumluluk No 4 düzeltildi (`src/` içinde üç ağ içe aktarımı var: yerel MAVLink UDP çıkışı, `host_id` özeti, yerel pano; hiçbiri jüri yolunda çalışmaz); "tek tohum" ifadeleri ADR-0022 (B) üç tohum sonucuyla güncellendi (resmî tanımla tek katta tohum farkı en çok 0,312, 2 sınıf görünümünde 0,1249; ikisi de M2); LIMITATIONS md. 29'a 2026-12-14 `tidl_perf.py` sonucu (tek oturum, çağrı düzeyi) eklendi; 2026-12-11 arşivindeki iki `ozet.json`'da kartın ana makine adı `<kaldirildi>` yapıldı (`tests/test_no_board_hostname.py`); BLOCKERS B8 çözüldü.

- Ön kayıtlı ek çalışmalar (2026-12-15; üçü de ön kayıtlı, test verisine dokunulmadı, jüri modeli ve varsayılanlar değişmedi; [BENCHMARKS.md](BENCHMARKS.md) "Ön kayıtlı ek çalışmalar"):
  - Yazılım sensör zinciri (ADR-0023, `--sensor-chain ardupilot-1125`): öykünmede gerçek veri F1 (2 sınıf) 0,79 → 0,9031, öykünme koşulunu geçti; `ardupilot-375` 0,6204 ile geçmedi (`benchmarks/dogrulama_2026-12-16/dlpf_zincir.json`; tutarlılık denetimi, kart ölçümü değil). O1 kart denetimi (2026-12-15, `benchmarks/o1_2026-12-15/sensor_chain/`) kural 2'yi **geçmedi**: 600 s'de 3 FIFO sıfırlaması + 1 okuma hatası (88 örnek düştü), süreç CPU'su %68,19 ↔ `dlpf` %31,55 (sınır +10 puan); diğer koşullar geçti. Varsayılan `dlpf` kalır, `ardupilot-*` zincirleri isteğe bağlıdır.
  - Kanıt biriktiren alarm (ADR-0024): 3 tohumlu OOF seçiminde 58 adaydan hiçbiri bütçeye uymadı; kural geçmedi, varsayılan (6, 3) kaldı, test çalıştırılmadı. EWMA / CUSUM isteğe bağlı kip (`TINY_AERO_ALARM_MODE`, `TINY_AERO_DEVICE_ALARM`) (`benchmarks/dogrulama_2026-12-16/`).
  - TIDL ↔ CPU ölçekleme sondaları (ADR-0025): 12/12 sonda x86'da derlendi (11/11 düğüm C7x'te; `benchmarks/tidl_olcekleme/`) ve 2026-12-15'te O1'de ölçüldü (`benchmarks/o1_2026-12-15/tidl_olcekleme/`): kesişim var, batch 1'de ×2'de (1,61 MMAC/pencere, TIDL 0,94 ↔ CPU 1,32 ms p50). Jüri modeli (0,94 MMAC) altında kalıyor: batch 1'de CPU daha hızlı (TIDL 1,16 ↔ CPU 0,87 ms). Batch 8/32'de TIDL her genişlikte kazanıyor; batch 32 çıktıları CPU ile tutmuyor (argmax uyumu 0,50–0,75), yalnızca hız sondası. Sondalar eğitilmemiş, doğruluk iddiası yok.
  - README "Değerlendirme ölçütlerine göre kanıt" tablosu, LIMITATIONS, BENCHMARKS, ADR dizini ve teknik rapor bu üç çalışmayla güncellendi.
- Ön kayıtlı ek çalışmalar, devam (2026-12-15; üçü de kart dışı, test verisine dokunulmadı, jüri modeli ve varsayılanlar değişmedi):
  - Geniş model (ADR-0026; `benchmarks/dogrulama_2026-12-16/genis_model/`): E09w2 (32-64-128) ve E09w4 (64-128-256), 3 tohum, yalnızca doğrulama. (A) ikisi de geçti (val macro F1 3 tohum ort. 0,9293 / 0,9314 ↔ E08yfw 0,9186; sağlamlık eşiklerin üstünde); (C) ikisi de **geçmedi**: emüle INT8 ↔ FP32 argmax uyumu 0,9574 / 0,9767 < 0,99 (jüri modeli 0,9922), derleme tam (1 alt-graf, 11/11 düğüm C7x). Sonuç olumsuz: isteğe bağlı model klasörü eklenmedi. Eğitim koşularının `run.json`'u commit'i kaydetmedi (ADR "Plandan sapmalar" 5; `TINY_AERO_GIT_COMMIT` yedeği eklendi).
  - Geniş model INT8 kalibrasyon ızgarası (ADR-0028; `benchmarks/dogrulama_2026-12-16/genis_model_kalibrasyon/`): ADR-0026'nın olumsuz sonucundan sonra tasarlanan takip; aynı iki aday (tohum 1, yeniden eğitim yok), aday başına sabit 6 hücre (G0 = ADR-0026 ayarı, yeniden üretim kontrolü; G1 510 kare / 25 yineleme; G2 + kanal başına ağırlık; G3/G4 karma 16 bit; G5 tam 16 bit), seçim S1 = `val_emul_258`, S2 yalnızca geçen hücre için tek bakış. **Olumsuz:** hiçbir hücre S1'de 0,99'a ulaşmadı (en iyisi G0: 0,9574 / 0,9767; G1–G5 daha düşük, tam 16 bit dahil); S2'ye adaylar için bakılmadı, model klasörü eklenmedi. G1–G5 kalibrasyon kümesini ve yineleme sayısını birlikte değiştirdiği için neden ayrılamadı. Bilgi: jüri modeli aynı emülasyonda S1 0,9922, S2 0,9882 (eşik jüri modelinin kendi düzeyinde; S2 yalnızca indeks düzeyinde ayrık).
  - Sensör zinciri v2 (ADR-0027; `benchmarks/dogrulama_2026-12-16/zincir_v2/`): `ardupilot-1125` için isteğe bağlı `TINY_AERO_CHAIN_IMPL=v2` (kaynaşık ham boşaltma yolu, boşaltma başına 4 yerine 2 `ioctl`, FIFO olay günlüğü, kartta SPI 1/4/7 MHz × boşaltma 8/12 ön koşusu). E1: simülatörde v1 ile birebir aynı çıkış (ADR-0023 öykünme 0,9031 v2'ye taşınır). E2 (simülatör, kart değil): Python CPU / giriş örneği v2/v1 0,403 (Mac) / 0,405 (ARM64 konteyner), toplam iş parçacığı CPU'su oranı 0,654 / 0,681; kart CPU'sunu öngörmez. Kart denetimi yapılmadı; varsayılan `dlpf`.
- Ön kayıtlı sensör sağlığı çalışmaları (2026-12-15; ikisi de kart dışı, test verisine dokunulmadı, jüri yolu ve varsayılanlar değişmedi; [BENCHMARKS.md](BENCHMARKS.md) "Ön kayıtlı ek çalışmalar"):
  - Canlı sensör arızası enjeksiyonu (ADR-0029; `benchmarks/dogrulama_2026-12-16/sensor_ariza/`): `live --stimulus inject-freeze|inject-dropout|inject-saturate|inject-gyro-drift` ve tek koşuda `on <arıza>` kontrol komutları; enjekte her örnek simülasyon verisi olarak etiketli (`+inject`, `simule`). Kapı K1–K4. Benzetici adımı **GEÇTİ** (donma / kesinti / doyma 1.–2. pencerede beklenen nedenle, jiroskop bayrağı eşik geçişinden 4,395 s sonra, sınır 5,43 s; her arızadan sonra 1 pencerede dönüş; dinlenmede 0 alarm). Ön kayıtlı ARM64 kuru çalıştırma **KALDI**: `--cpus=1.5` konteynerde ana makine zamanlama boşlukları dinlenmede önce 10 / sonra 27 geçersiz pencere verdi, kesinti K1'i de aynı nedenle kaldı. Tekrar ve plan dışı Mac koşusu bilgi amaçlı, onlar da kaldı. Eşikler değiştirilmedi.
  - Dinlenmede sensörler arası tutarlılık (ADR-0030; `benchmarks/dogrulama_2026-12-16/tutarlilik/`): isteğe bağlı `ConsistencyMonitor` (`TINY_AERO_CONSISTENCY=1`, varsayılan kapalı; `health` kaydına `consistency` bloğu, `health_event` (`category: "consistency"`) ve pano kartı). Kartta kaydedilmiş ham dinlenmenin 700 penceresinde ve `NO_FAULT4` IMU 0 / IMU 2'de 0 yanlış bayrak; 40/40 enjeksiyon 1–2 dinlenme penceresinde yakalandı. Sonuç **olumsuz**: `NO_FAULT4` IMU 1'de dinlenme penceresi olmadığından üç IMU kapsama koşulu sağlanmadı (kapı değiştirilmedi). Maliyet ARM64 konteynerde dinlenme penceresi başına ort. 75 µs. Sıcaklık dalı gerçek veride çalışmadı.

## Bekleyenler
- Demo videosu: 2026-12-14'te çekildi, 2026-12-15'te YouTube'a liste dışı yüklendi (https://youtu.be/DUqiuAoEDVY); bağlantı README'de; PR açıklamasına da yazılacak ([BLOCKERS.md](BLOCKERS.md) B5).
- FIFO kipi: kartta doğrulandı ama isteğe bağlı (varsayılan `poll`); dayanıklılık testi 240 s sürdü (15 dk değil); FIFO + öz-test yalnızca bir oturumda (demo çekimi, geçersiz pencere 0) sınandı ([LIMITATIONS.md](LIMITATIONS.md) md. 28, [BLOCKERS.md](BLOCKERS.md) B11).
- Tohum değişkenliği: LOMO sınıflandırma (ADR-0022 (B)) ve OOF alarm seçimi (ADR-0024) üç tohumla koşuldu; LOMO şiddet analizi hâlâ yalnızca tohum 1 (LIMITATIONS md. 30, 31).
- Kart denetimleri: ADR-0023 (`scripts/board_chain_check.sh`) ve ADR-0025 (`scripts/tidl_scaling_session.sh`) 2026-12-15'te yapıldı (yukarıda). **Bekleyen kart koşuları** (her biri kart masada hareketsiz, ayrı ayrı; aynı IMU'yu kullandıkları için aynı anda koşulmaz):
  - ADR-0027 kart denetimi (`sudo bash scripts/board_chain_v2_check.sh`, ~29 dk; ADR-0023 kural 2 eşikleri değişmeden; geçerse `ardupilot-1125` v2 ayrı bir commit'le varsayılan olabilir, geçmezse `dlpf` kalır).
  - ADR-0029 sensör arızası enjeksiyonu (`sudo bash scripts/board_sensor_fault_check.sh`, ~8 dk, yoklama kipi, TIDL; enjekte arızalar simülasyon verisi). ARM64 kuru çalıştırma adımı geçmediği için sonuç, geçse bile, "kart dışı kapıdan geçmiş" diye sunulmaz.
  - İsteğe bağlı: ADR-0030 tutarlılık izleyicisi (`sudo bash scripts/board_consistency_check.sh`, ~8 dk; kartta sıcaklıklı ilk ham dinlenme kaydı; ADR-0030 kararına girmez).
  - İsteğe bağlı, yalnızca bilgi amaçlı: ADR-0026 kart betiği (`scripts/board_wide_model_check.sh`; sonucu değiştiremez) ve `scripts/board_alarm_check.sh` (EWMA / CUSUM kiplerinin duman testi; alarm davranışının kanıtı değildir).
- Uzaktan demo: demo uzaktan erişim kartında çekildi ve videoda uyarımın simüle olduğu yazılı; organizatör 2026-12-14'te uzaktan erişim kartlarında simüle olduğu belirtilen verinin kullanılabileceğini bildirdi (BLOCKERS B9).
- Teslim: fork public; fork'ta "Takım klasörü kontrolü" iş akışı 2026-12-15'te `main` ve `tiny-aero/dev` push'larında yeşil (`gh run list`; uyumluluk No 23); sonraki değişikliklerin `main`'e alınması ve resmî repoya PR (form gönderildi; [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md)).

## Yeni bir kart oturumunda ilk komutlar
Tam sıra: [DEMO_GUIDE.md](DEMO_GUIDE.md) §0.0.
```bash
cd <fork>/takimlar/0rce
sudo bash scripts/remote_session.sh --setup   # her randevuda: Edge AI paketi kurulumu (gerekirse bir kez reboot)
bash scripts/remote_session.sh --check   # ortam ön kontrolü
sudo bash scripts/remote_session.sh      # board_day.sh + otomatik demo provası + sonuç paketi (scp / --base64)
cat benchmarks/o1_*/OZET.md      # ilk oturumun sonuçları: benchmarks/o1_2026-12-11/README.md
```
