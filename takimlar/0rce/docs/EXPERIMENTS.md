# Deney günlüğü

Sayılar aksi belirtilmedikçe **doğrulama** split'inden (NO_FAULT4 + 3. motor uçuşları) hesaplanmıştır. Test
uçuşlarını ya da `test-seti/`'ni kullanan her çalıştırma aşağıdaki erişim kaydında tarihiyle listelenir ve dosya
adında `test` geçer. Tam dosya dizini: [`benchmarks/README.md`](../benchmarks/README.md). Ham çıktılar repoda: [`benchmarks/dogrulama_2026-12-09/`](../benchmarks/dogrulama_2026-12-09/README.md)
(yerel `runs/` klasöründen `python -m training.collect_results` ile toplanır; `runs/` git dışıdır):

| Dosya | İçerik |
|---|---|
| `deneyler_dogrulama_ozeti.json` | Her deney ve tohum için doğrulama macro F1, sınıf F1, parametre/MAC, yapılandırma |
| `dayaniklilik.json` | Ters montaj, rastgele SO(3), yaw/ters, masa vekilleri (`training/robustness.py`) |
| `klasik_yontemler.json`, `hipotezler_h2_h5.json` | Klasik yöntemler (E01), eksen alt kümeleri, rastgele ↔ uçuş bazlı bölme |
| `izleme_gercek_ucus_akislari.json` | Olay durum makinesi, sağlık skoru, sentetik kademeli bozulma vekili |
| `aciklanabilirlik.json`, `bilinmeyen_oruntu.json` | Açıklama doğrulaması, bilinmeyen örüntü dedektörü |
| `uzun_sureli_akis_arm64.json`, `gelistirme_makinesi_gecikme.json` | 20 dk akış testi, geliştirme makinesi gecikmesi |
| `hasar_siddeti_secim.json`, `hasar_siddeti_test_tek_sefer.json` | Hasar şiddeti başlığı: doğrulamada seçim, tek seferlik test (ADR-0008) |
| `ogren_izle_cihaz_tabani.json` | Öğren ve izle: öznitelik seçimi, doğrulama, sentetik masa senaryosu, tek seferlik test (ADR-0009) |

Bu belgedeki "H" etiketleri çalışma hipotezlerinin kısa adlarıdır: H1 küçük CNN klasik yöntemleri geçer,
H2 çok eksen alt kümelerden iyidir, H3 INT8 kuantalama başarımı korur, H5 rastgele pencere bölmesi başarımı
şişirir. Numaralar sürekli değildir; yalnızca bu dördü raporlanır.

## Test seti erişim kaydı (dürüstlük günlüğü)

| Tarih | Ne oldu | Etki |
|---|---|---|
| 2026-12-09 | Bağımsız kod inceleme ajanı, `degerlendir.sh` / `olcum/calistir.py` uyumluluğunu sınamak için E03_s1 modelini `test-seti/` üzerinde çalıştırdı ve test macro F1 = 0,9459 (CPU) gördü. | E03, test sonucundan önce ADR-0006 dayanıklılık şartıyla zaten elenmişti (ters montaj 0,167, rastgele rotasyon 0,217). Bu sayı model seçiminde, eşik ayarında ya da herhangi bir kararda kullanılmadı. Final aday seçildikten sonra test seti değerlendirildi (aşağıda). |
| 2026-12-09 | Final model (`tmn-w-375hz-dcyf-v1`) seçilip dondurulduktan sonra resmî betikle `test-seti/` üzerinde değerlendirildi (ARM64 CPU FP32, x86 TIDL INT8 emülasyonu; `benchmarks/final_test_2026-12-09/`). | Ön kayıtlı final değerlendirme (ADR-0006); sonuç ne olursa olsun raporlandı, hiçbir seçimde kullanılmadı. |
| 2026-12-10 | Hasar şiddeti başlığı seçilip dondurulduktan sonra test bölmesinde (M4 + NO_FAULT5/6) bir kez değerlendirildi (`training/severity.py test`, ikinci koşuyu reddeder). | Ön kayıtlı (ADR-0008 md. 5); sonuç hiçbir seçimde kullanılmadı. |
| 2026-12-10 | Cihaz tabanı, öznitelik türü ve tüm ayarlar sabitlendikten sonra test uçuşlarında yalnızca `bands` için bir kez değerlendirildi. | Ön kayıtlı (ADR-0009 md. 4); seçim kuralındaki değişiklik testten önce yapıldı (ADR-0009 "Sonuç"). |
| 2026-12-10 | v2 modeli (`tmn-w-375hz-dcyf-sev-v2`) resmî betikle `test-seti/` üzerinde çalıştırıldı (ARM64 CPU, x86 TIDL emülasyonu). | Sınıflandırma çıktısı v1 ile bit düzeyinde aynı; şiddet metriği ön kayıtlı ek metriktir (ADR-0008 md. 5). |
| 2026-12-10 | Güven kalibrasyonu (ADR-0010): sıcaklık T ve eşik doğrulamada sabitlendikten sonra `training.calibrate` ECE/Brier'i `test-seti/` üzerinde yalnızca raporlama için hesapladı (`guven_kalibrasyonu.json` → `test_seti`). | Ön kayıtlı (ADR-0010 md. 4); sınıf kararları değişmez, test hiçbir seçimde kullanılmadı. Aynı ölçüler v2 resmî koşusunda da `ek_metrikler.ece*` olarak çıkar. |
| 2026-12-11 | Olay düzeyi değerlendirme (ADR-0015): dondurulmuş izleyici test uçuşlarında (NO_FAULT5/6, FAULT_M4_5/10 ve bunların eklenmiş başlangıçları) bir kez çalıştırıldı (`olay_duzeyi_test.json`; betik ikinci koşuyu reddeder). | Ön kayıtlı, sonuçtan önce yazıldı; hiçbir seçimde kullanılmadı. Gösterdiği yüksek yanlış alarm, ayrı bir ön kayıtlı çalışmayı (ADR-0016) başlattı; o çalışmanın seçimi yalnızca eğitim/doğrulama uçuşlarıyla yapıldı. |
| 2026-12-11 | Alarm kalıcılığı (ADR-0016): eğitim/doğrulamada seçilen (6, 3) ayarı test uçuşlarında bir kez çalıştırıldı (`alarm_kaliciligi_test.json`). | Ön kayıtlı; ayar testten önce varsayılan yapılmıştı; test sonucu ayarı değiştirmedi. |
| 2026-12-11 | "n pencerenin k'sı" oylama (ADR-0017). | **Test kullanılmadı:** ön kayıtlı kural gereği seçim verisinde fayda görülmediği için test koşulmadı (`alarm_oylama_secim.json`). |
| 2026-12-11 | Dondurulmuş v2 modeli gerçek O1'de (uzaktan erişim kartı) resmî `olcum/calistir.py` ile `test-seti/` üzerinde çalıştırıldı: ilk deneme oturum betiğinin çıktı yolu hatası yüzünden `olcum_hatasi` verdi (sonuç üretilmedi), elle yeniden çalıştırma `basarili` (macro F1 0,9499), düzeltilmiş betikle ikinci çalıştırma aynı sonuç (`benchmarks/o1_2026-12-11/resmi_calistir/`, `oturum_olcumleri_r2/calistir/`). | Jüri yolunun kartta doğrulanması; model, eşik ya da varsayılan değiştirilmedi. |
| 2026-12-11 | Sensör zinciri eşlenmiş dış doğrulama (ADR-0019, DronePropA). | **Test kullanılmadı:** UAV-FD test uçuşları yüklenmedi. |
| 2026-12-11 | Alan içi istatistiksel sağlamlık (ADR-0020): LOMO, kesin aralıklar, OOF alarm, öğren-izle eşiği, darbe stres, şiddet kontrolleri, DLPF, boşta kapısı. | **Test kullanılmadı:** test uçuşları ve `test-seti/` hiçbir analizde yüklenmedi; `guven_araliklari.json` yalnızca commit edilmiş test özetlerini okur. |
| 2026-12-12 | Motorlar arası genelleme müdahaleleri (ADR-0021): AdaBN, uçuş düzeyi artırım, mixup; LOMO, tek tohum. | **Test kullanılmadı:** test uçuşları ve `test-seti/` yüklenmedi. |
| 2026-12-13 | Klasik taban LOMO'da ve CNN LOMO tohum 2–3 (ADR-0022 A, B). | **Test kullanılmadı:** test uçuşları ve `test-seti/` yüklenmedi. |
| 2026-12-13 | Değişiklik sonrası denetim: resmî `degerlendir.sh` bu Mac'te (CPU geri dönüşü, O1 değil) `test-seti/` üzerinde çalıştırıldı. | Yalnızca sonucun değişmediğini doğrulamak için: macro F1 0,949951, sınıf adları aynı, `tahminler.csv` 2026-12-10 ARM64 koşusuyla bayt düzeyinde aynı. Hiçbir karar için kullanılmadı. |
| 2026-12-13 | Test tahminlerinin uçuş dökümü (ADR-0022 C, `training/flight_breakdown.py`). | **Yeni çıkarım yok, model çalıştırılmadı:** yalnızca resmî koşuların daha önce üretilmiş `tahminler.csv` dosyaları (ARM64 CPU 2026-12-10, O1 TIDL 2026-12-11) ile `test-seti/etiketler.csv` ve `kaynak_bilgisi.json` okundu; pencere verisi okunmadı. Resmî macro F1 dosyalardan birebir yeniden üretildi (0,949951; 0,949904). Tanımlayıcıdır, hiçbir seçimde kullanılmadı. |
| 2026-12-14 | Dondurulmuş v2 modeli gerçek O1'de (uzaktan erişim kartı) `main`'in temiz klonundan (`ea64bcf`) resmî `olcum/kontrol.py` + `olcum/calistir.py` ile `test-seti/` üzerinde çalıştırıldı (`benchmarks/o1_2026-12-14/resmi_calistir_temiz/`): `basarili`, macro F1 0,949904, `commit_disi_degisiklik: false`. | Jüri yolunun temiz klondan yeniden doğrulanması; model, eşik ya da varsayılan değiştirilmedi, hiçbir kararda kullanılmadı. |
| 2026-12-15 | Kanıt biriktiren alarm (ADR-0024): EWMA / CUSUM, 3 tohumlu OOF seçimi ve öğren-izle CUSUM'u, çok oturum. | **Test kullanılmadı:** ön kayıtlı kural geçmedi (uygun aday yok), bu yüzden tek seferlik olay düzeyi test geçişi çalıştırılmadı (`training.alarm_persistence evidence-test` reddeder); test uçuşları ve `test-seti/` yüklenmedi (`benchmarks/dogrulama_2026-12-16/`). Aynı gün inceleme sonrası OOF raporu ek alanlarla yeniden üretildi (ADR-0024 "Plandan sapmalar" (a)); test yine kullanılmadı. |
| 2026-12-16 | Dondurulmuş v2 modeli gerçek O1'de (uzaktan erişim kartı, dördüncü oturum, commit `b42e3d1`) resmî `olcum/calistir.py --takim 0rce` ile `test-seti/` üzerinde çalıştırıldı (`benchmarks/o1_2026-12-16/resmi_calistir/`): `basarili`, macro F1 0,949904, `commit_disi_degisiklik: false`; `scripts/sonuc_karsilastir.py` 2026-12-14 referansına göre AYNI (480/480). Aynı oturumdaki ADR-0027 / ADR-0031 kart denetimleri test verisi kullanmadı (canlı kart sensörü). | Jüri yolunun yeniden doğrulanması; model, eşik ya da varsayılan değiştirilmedi, hiçbir kararda kullanılmadı. |

Türetilmiş istatistikler (ör. güven aralıkları, `benchmarks/guven_araliklari.json`) yalnızca
yukarıdaki koşuların repoya yazılmış sayılarından hesaplanır; yeni erişim değildir. Dış doğrulama (ADR-0018,
ADR-0019) UAV-FD test uçuşlarını kullanmaz.

## Örnekleme hızı (E-RATE)
| Konfigürasyon | Val macro F1 (3 tohum) |
|---|---|
| TinyMotionNet, 100 Hz (R100) | 0,686 ± 0,004 |
| TinyMotionNet, 375 Hz (E03) | 0,982 ± 0,004 |

Neden: rotorun 1× frekansı ≈100–108 Hz (ESC ≈6000–6500 rpm); kırık kanadın yarattığı dengesizlik bu
bileşeni değiştirir. 100 Hz'de Nyquist 50 Hz; bileşen kayboluyor. Kart üstü ICM-20948, 1125/(1+2) = 375 Hz ile birebir aynı hızda okunabiliyor.

## Mimari ve eğitim ablasyonları (375 Hz)
| Deney | Açıklama | Val macro F1 |
|---|---|---|
| E02 | 2 katmanlı hafif CNN | 0,946 ± 0,006 |
| E03 | TinyMotionNet 16-32-64, MaxPool | 0,982 ± 0,004 |
| E03np | Havuzlamasız (tek tohum) | 0,975 |
| E04 | Dar ağ (8-16-32; 2.723 parametre, 0,13 M MAC) | 0,967 ± 0,007 (ilk deneme klasör yeniden adlandırması sırasında yarıda kaldı; yeniden çalıştırıldı) |
| E05dc | İvmede pencere içi DC çıkarımı | 0,987 ± 0,002 |
| E06 | Artırımsız | 0,979 ± 0,003 |
| E07 | Tam SO(3) döndürme artırımı | 0,747 ± 0,028 |
| E07dc | DC çıkarımı + tam SO(3) artırımı | 0,855 ± 0,023 |
| E08yf | DC çıkarımı + yaw/ters artırımı | 0,892 ± 0,012 |
| E08yfw | E08yf, geniş ağ (24-48-96) | 0,919 ± 0,009 |

Kaynak: `deneyler_dogrulama_ozeti.json` (3 tohum ortalaması ± standart sapma). Daha geniş E09w2 / E09w4 aşağıda
"Geniş model (ADR-0026)" bölümünde (ayrı ön kayıt; model seçimine girmedi; INT8 kalibrasyon takibi ADR-0028).

## Klasik yöntemler (E01) ve hipotezler
- **H1:** En iyi klasik model (RandomForest, 6 eksen × 14 = 84 öznitelik) 3 sınıf val macro F1 0,847
  (büyüklükler eklenmiş 112 öznitelikle 0,835); LR 0,812; eşik kuralları ≤ 0,652; IsolationForest ikili 0,30.
  TinyMotionNet 0,98 (E03, yönelim artırımsız); seçilen montaja dayanıklı E08yfw 0,919. Fark normal ↔ titreşim
  ayrımından geliyor.
- **H2 (RandomForest ile):** 6 eksen birlikte (0,847) > yalnız ivme (0,826) > tek eksen (0,766) > yalnız jiro
  (0,728) ≈ büyüklükler (0,729).
- **H5:** Rastgele pencere ayrımı başarımı şişiriyor: RF 0,946 → uçuş bazlı 0,641; küçük CNN (8-16-32) 0,959 →
  0,775 (ikili görev, test dışı 14 uçuşta 5 katlı çapraz doğrulama, havuzlanmış katlar dışı tahmin). Grup
  katlarının sınıf dağılımı dengesiz; fold ortalaması değil OOF raporlanmalı.

## Dayanıklılık (yalnızca doğrulama; `training/robustness.py`)
| Aday | Temiz | Ters montaj | Rastgele SO(3) | Masada duran kart vekili | Masa darbesi vekili |
|---|---|---|---|---|---|
| E03_s1 | 0,980 | 0,167 | 0,217 | %100 darbe (yanlış) | %100 |
| E05dc_s1 (ivme DC çıkarımı) | 0,989 | 0,623 | 0,691 | 400/400 normal (eşik sonrası %57 normal, %43 UNKNOWN) | %100 |
| E07dc_s1 (DC + SO(3)) | 0,830 | 0,826 | 0,852 | 400/400 titreşim (yanlış) | %99 |
| **E08yfw_s2 (seçilen)** | 0,928 | 0,926 | 0,711 | 400/400 titreşim (model tek başına yanlış; kural tabanlı boşta kapısı `idle` olarak işaretler) | %100 |

E08yfw'nin üç tohumu da masa vekilini 400/400 titreşim olarak sınıflar. Durağan kartta NORMAL kararı
modelden değil, kural tabanlı boşta kapısından gelir; fan denemesinde beklenen sınıf garanti değildir
(30 Hz / 2 m/s² sinüs vekili %100 `impact_or_shock` olarak sınıflanıyor, `bilinmeyen_oruntu.json`). Planlanan
önlem kart üstü kayıtlarla ince ayardır (`tiny_aero record` + `training/finetune_device.py`).

Kural: ADR-0006 → ADR-0007 (montaja göre kısıtlı şart; E08yf/E08yfw sonuçlarından önce yazıldı).

## Final model seçimi (ADR-0007; test setinden önce)

3 tohum ortalamaları (yalnızca doğrulama):

| Aday | Temiz | Ters montaj | Yaw/ters | Rastgele SO(3) | Uygun? |
|---|---|---|---|---|---|
| E05dc | 0,987 | 0,626 | 0,721 | 0,692 | hayır |
| E08yf | 0,892 | 0,882 | 0,889 | 0,760 | hayır |
| **E08yfw** | **0,919** | **0,914** | **0,915** | 0,743 | **evet** |

Seçilen: **E08yfw tohum 2** (doğrulama F1 0,928) → `model/` (`tmn-w-375hz-dcyf-v1`, 21.219 öğrenilebilir
parametre; BN katlandıktan sonra ONNX'te 21.051; 0,94 M MAC, ONNX 86 KB). Not: düz montajda (test seti koşulu) en yüksek doğrulama skoru E05dc'dedir; kural gereği
montaja dayanıklı aday seçildi.

## TIDL derlemesi (edgeai-tidl-tools 11_00_06_00, c7x_firmware 11_00_00_00, x86 konteyner)

258 doğrulama penceresinde x86 TIDL emülasyonu ↔ CPU FP32 (manifestteki `final_full_test.npy` adı,
`run_on_host.sh`'ın emülasyon girdisine verdiği kopya adıdır; içerik `val_emul_258.npy` doğrulama pencereleridir,
test seti değildir):

| Varyant | C7x düğüm | Argmax uyumu | Maks. logit farkı | Ort. fark |
|---|---|---|---|---|
| INT8, 64 kalibrasyon karesi (**seçilen**) | 11/11 | 0,992 | 2,05 | 0,239 |
| INT8, Gemm CPU'da | 10/11 | 0,992 | 1,63 | 0,234 |
| INT16 | 11/11 | 0,992 | 2,05 | 0,227 |
| INT8, kırpma kapalı | 11/11 | 0,992 | 2,05 | 0,239 |
| INT8, 120 kare / 10 iterasyon | 11/11 | 0,965 | 2,05 | 0,287 |

Teşhis: büyük farklar darbe pencerelerinde (normalize girişte 20–100σ); TIDL çıktısında bir logit −3,25'te
doyuyor. INT16 ve kırpma ayarı bunu değiştirmiyor; sınıf kararını nadiren etkiliyor. Gemm CPU'ya alınmadı
(argmax uyumu aynı; tek alt-graf korunur). Bölümleme x86 derleyici raporundandır; v2 için gerçek O1'de TIDL
günlüğüyle doğrulandı ("Offloaded Nodes - 14, Total Nodes - 14"; `benchmarks/o1_2026-12-11/resmi_calistir/0rce/calistirma.log`).

## Final test değerlendirmesi (model dondurulduktan sonra; aynı model, iki backend)

| Ortam | Backend | Macro F1 (3 sınıf) | Gerçek veri macro F1 | Normal F1 | Titreşim F1 | Darbe F1 | Ham çıktı |
|---|---|---|---|---|---|---|---|
| ARM64 sunucu, ubuntu:22.04, resmî `calistir.py`, internetsiz | CPU FP32 (açık geri dönüş, `tidl_aktif=0`) | **0,9500** | 0,9249 | 0,927 | 0,923 | 1,000 | `benchmarks/final_test_2026-12-09/arm64_cpu_*` |
| x86 sunucu, TI tidl_tools 11_00_06_00 emülasyonu | TIDL INT8 (`tidl_aktif=1`) | **0,9499** | 0,9249 | 0,928 | 0,922 | 1,000 | `benchmarks/final_test_2026-12-09/x86_tidl_*` |
| **Gerçek T3 Gemstone O1** (2026-12-11, uzaktan erişim kartı), resmî `calistir.py`, internetsiz, v2 | TIDL INT8, C7x/MMA (`tidl_aktif=1`) | **0,9499** | 0,9249 | 0,928 | 0,922 | 1,000 | `benchmarks/o1_2026-12-11/resmi_calistir/` |

- Karışıklık matrisi (CPU): normal 153/7/0, titreşim 17/143/0, darbe 0/0/160.
- INT8 ↔ FP32: macro F1 farkı ≈0,00005 (0,949951 − 0,949904); pencere bazında argmax uyumu 0,983 (H3 destekleniyor).
- İlk iki satır O1 dışıdır. O1 satırında aynı kartta TIDL ↔ CPU argmax uyumu 0,9833; çıkarım ort. / p95 1,47 / 1,54 ms.
- Genelleme aralığı (test dışı, ADR-0020): LOMO gerçek veri F1 ortancası resmî tanımla 0,5624, 2 sınıf görünümüyle
  0,7399; test 0,9249 bu aralığın üstünde (aşağıda "Alan içi istatistiksel sağlamlık").

## Sistem sağlığı katmanı (test seti kullanılmadı)

Kodlar: `src/tiny_aero/monitor.py`, `health.py`, `explain.py`, `ood.py`. Çalışma zamanı ile doğrulama aynı
`Monitor` sınıfını kullanır. Doğrulama betikleri: `training/validate_monitor.py`, `training/validate_explain.py`,
`training/fit_ood.py`.

### Gerçek uçuş akışlarında uçtan uca (IMU 0, 375 Hz, adım 32; eşikler yalnızca eğitim sağlıklı uçuşlarından)
Kalibrasyon (`model/health_calibration.json`): `warn_level` 72,66, `slope_k` 10, `slope_h_max` 82,66.

| Küme | Uçuş | Süre (s) | Ort. P(normal) | ANOMALY'de geçen süre | ANOMALY epizodu/dk | İlk ANOMALY (s) | Sağlık uyarısı | Yeni örüntü epizodu/dk |
|---|---|---|---|---|---|---|---|---|
| val | NO_FAULT4 (sağlam) | 43,1 | 0,89 | %1,4 | 1,39 | 24,5 | 0 | 0 |
| val | FAULT_M3_5 | 42,7 | 0,20 | %88,8 | 11,2 | 0,42 | 0 | 1,40 |
| val | FAULT_M3_10 | 57,3 | 0,05 | %99,9 | 1,05 | 0,42 | 0 | 0 |
| train | NO_FAULT1–3 (sağlam) | 35–47 | 0,88–0,96 | %0–1,8 | 0–2,56 | — / 0,42 | 0 | 0–1,69 |
| train | 8 arızalı uçuş | 36–101 | 0,03–0,37 | %76–100 | 0,6–20,6 | 0,42–0,85 | 0–1 | 0 |

- (Bu bölümdeki sayılar ADR-0016 öncesindeki 2 pencerelik giriş ayarıyladır.) Arızalı doğrulama uçuşlarında akış başlar başlamaz (ilk 2 pencere, 0,42 s) ANOMALY. 0,42 s mümkün olan en
  erken karardır: ≈ (128 + 32) / 375 s (iki pencere, adım 32; `persist_count` 2). Arıza uçuş boyunca mevcut olduğundan bu bir tespit
  gecikmesi değildir; sağlam eğitim uçuşu NO_FAULT3 de 0,42 s'de alarm veriyor. Sağlam doğrulama uçuşunda 43 s'de
  1 yanlış alarm epizodu var (24,49 s; 1,39/dk).
- **Sağlık uyarısı (kademeli düşüş; kademeli kötüleşme vekili, SENTETİK):** Sağlam bir doğrulama uçuşunun
  titreşim bileşeni, 60–180 s arasında arızalı uçuşunkine doğru karıştırıldı. Geçişteki ilk ANOMALY 92,07 s'de
  geldi (arıza karışımı %26,7). Sağlık uyarısı (`EARLY_WARNING` kaydı) 94,89 s'de geldi, yani alarmdan sonra;
  öncü süre iddia edilmez. Değeri sürekli şiddet/eğilim göstergesi olmasıdır: geçişte 7 kez açılıp kapanan
  pencere alarmını tek eğriye çeviriyor (vekildeki 8 ANOMALY epizodunun ilki, 24,49 s'de, geçiş başlamadan
  önceki yanlış alarmdır). Veri setinde gerçek kademeli bozulma uçuşu yoktur.

### Açıklanabilir alarm (`training/validate_explain.py`, doğrulama verisi)
- Eksen örtme, sinyali zayıflatan/kaldıran işlemlerle tutarlı: en çok katkı veren ekseni yarıya indirmek ya da
  4 noktalı hareketli ortalama alçak geçiren süzgeç (−3 dB ≈ 43 Hz, 93,75 Hz'de sıfır) uygulamak, rastgele bir
  ekseni değiştirmekten daha fazla olasılık düşürüyor (%75,5'inde; n=2932).
  Zaman permütasyonu ve gürültüyle değiştirme bunu doğrulamıyor. Bu yüzden "kanıtlanmış sadakat" değil,
  "zayıflatma/kaldırma altında tutarlı" diye raporlanır.
- Darbe yönü için model değil sinyal kanıtı kullanılır: sentetik enjekte darbelerde (n=600, bilinen eksen,
  1,5–8 g) en yüksek enerjili ivme ekseni = gerçek darbe yönü %99,2 (şans %33). Yalnızca model örtmesiyle bu
  oran %40,3'tür.
- Frekans (bant-durdurma örtmesi, doğru tahmin edilen pencereler): modelin en çok dayandığı bant titreşim
  pencerelerinde %62,8 (1711/2726) 95–140 Hz, %24,0 (653) 50–95 Hz, %11,6 (317) 25–50 Hz; normal pencerelerde de
  %76,2 (642/843) 95–140 Hz. Model genel olarak rotor bandına bakıyor; bu, arızaya özgü bir imzanın kanıtı
  değildir (`aciklanabilirlik.json` → `frequency_attribution_band_stop`).
- Açıklama başına 27 çıkarım (1 temel + 6 eksen + 2 sensör grubu + 5 bant + 13 zaman); yalnızca alarm
  girişlerinde çalışır. Geliştirme makinesi CPU'sunda açıklama başına ortalama 1,22 ms (O1 değil).
  Çalışma zamanı özeti "Alarm kararı en çok {eksen} eksenine duyarlı (…); model en çok X–Y Hz bandına
  dayanıyor." biçimindedir: fiziksel neden değil, model duyarlılığı bildirir.

### Bilinmeyen örüntü (`training/fit_ood.py`; eğitimden fit, doğrulamada raporlama)
- 32 öznitelik (6 eksen × 5 bant log enerji + 2 AC RMS), sınıf ortalamaları + ortak Ledoit-Wolf kovaryansı,
  eşik = eğitim skorlarının 99,5. yüzdeliği. Pencere bazında yanlış "yeni" oranı: val normal %1,15, val titreşim
  %2,18. Çalışma zamanında 4 ardışık pencere şartı (debounce) var; gerçek doğrulama akışlarında sağlam uçuşta
  0 epizod.
- Sentetik "görülmemiş" ailelerden: gürültü patlamaları %99,6, tek eksen donması %76,2, 30 Hz/0,5 m/s² zayıf
  sinüs %27,6 yakalandı. Gürültü patlamalarının %33'ünü CNN emin biçimde "normal" diyordu; OOD bunların %98,8'ini
  yakaladı. Jiroskop sapması tek pencerede görünmüyor (%0,6); bunu sağlık katmanındaki sapma izleyicisi yapar.

## Hasar şiddeti başlığı (ADR-0008; `training/severity.py`)

Dondurulmuş E08yfw tohum 2 gövdesinin GAP çıkışı (96 boyut) üzerinde ayrı bir başlık; etiketler uçuş kimliğinden
(yok = NO_FAULT*, hafif = FAULT_M*_5, ağır = FAULT_M*_10), yalnızca gerçek pencereler. Eğitim 14.010 gerçek
pencere (3.273 / 4.197 / 6.540), doğrulama 3.886 (954 / 1.639 / 1.293). AdamW lr 1e-3, en fazla 30 epoch,
sınıf ağırlıklı kayıp, artırım yaw/ters + ölçek + gürültü. Ham çıktı: `hasar_siddeti_secim.json`.

| Aday (doğrulama macro F1) | Tohum 1 | Tohum 2 | Tohum 3 | Ort. ± std |
|---|---|---|---|---|
| linear, Gemm(96→3) | 0,811 | 0,814 | 0,812 | 0,812 ± 0,002 |
| **mlp32**, Gemm(96→32)–ReLU–Gemm(32→3) | 0,811 | 0,811 | **0,818** | 0,813 ± 0,004 |
| Bant enerjisi (32) + lojistik regresyon (C doğrulamada seçildi: 0,1) | — | — | — | 0,583 |

Seçilen mlp32 tohum 3, doğrulamada uçuş bazında doğruluk: NO_FAULT4 0,827, FAULT_M3_5 0,802, FAULT_M3_10 0,821.
İki başlık arasındaki fark tohumlar arası sapmanın altındadır.

**Tek seferlik test** (`hasar_siddeti_test_tek_sefer.json`; M4 + NO_FAULT5/6, n = 682):

| | yok | hafif | ağır |
|---|---|---|---|
| Gerçek yok (342) | 319 | 18 | 5 |
| Gerçek hafif (153) | 19 | 123 | 11 |
| Gerçek ağır (187) | 0 | 60 | 127 |

Macro F1 0,801, doğruluk 0,834, dengeli doğruluk 0,805. Uçuş bazında doğruluk: NO_FAULT5 0,950, NO_FAULT6 0,918,
FAULT_M4_5 0,804, FAULT_M4_10 0,679. Ağır hasarın hafif sayılması baskın hata türüdür.

**`test-seti/` (320 gerçek örnek; `benchmarks/final_test_2026-12-10_v2/`):**

| Ortam | Şiddet macro F1 | Doğruluk | F1 yok / hafif / ağır |
|---|---|---|---|
| ARM64 CPU FP32, resmî `calistir.py` | 0,802 | 0,834 | 0,937 / 0,715 / 0,755 |
| x86 TIDL INT8 emülasyonu | 0,789 | 0,825 | 0,935 / 0,686 / 0,747 |

INT8 paritesi (x86 emülasyonu, 258 doğrulama penceresi; `benchmarks/dogrulama_2026-12-09/tidl_karisik_hassasiyet.json`, "int8 (deployed)"):
`logits` argmax uyumu 0,992, `severity_logits` argmax uyumu 0,915, `embedding` kosinüsü 0,974.

## Öğren ve izle: cihaz tabanı (ADR-0009; `training/validate_baseline.py`)

Gerçek sürekli uçuş akışları (IMU 0, 375 Hz, adım 32); her bölmede bir sağlam uçuşun ilk 20 s'si öğrenilir.
Eşik = öğrenme skorlarının 99,5. yüzdeliği × 1,5; epizot için 4 ardışık pencere. Ham çıktı:
`ogren_izle_cihaz_tabani.json`.

**Öznitelik seçimi (yalnızca eğitim; NO_FAULT1'den öğren):**

| Uçuş | bands alarm süresi | bands epizot/dk | embedding alarm süresi | embedding epizot/dk |
|---|---|---|---|---|
| NO_FAULT1 kalanı (sağlam) | %0 | 0 | %0 | 0 |
| NO_FAULT2 (sağlam) | %5,6 | 5,1 | %96,4 | 6,8 |
| NO_FAULT3 (sağlam) | %0,9 | 1,3 | %48,8 | 26,8 |
| 8 arızalı uçuş | %0–99,8 | 0–15,7 | %32,6–99,8 | 0,6–17,2 |
| AUROC (959 sağlam ↔ 6.100 arızalı pencere) | 0,688 | | 0,722 | |

Değiştirilmiş kural (alarm süresi ≤ %10 şartı, ardından AUROC) bands'i seçti; değişikliğin zamanı ve gerekçesi
ADR-0009 "Sonuç" bölümündedir.

**Doğrulama ve test:**

| Bölme | Tür | Sağlam: epizot/dk | %5 hasar: alarm süresi | %10 hasar: alarm süresi | AUROC |
|---|---|---|---|---|---|
| val (NO_FAULT4'ten öğren) | bands | kalan 0 | M3_5 %22,7 | M3_10 %99,6 | 0,992 |
| val | embedding | kalan 0 | M3_5 %87,8 | M3_10 %99,6 | 0,993 |
| **test** (NO_FAULT5'ten öğren, bir kez) | bands | kalan 0, NO_FAULT6 0 | M4_5 %5,8 (ilk epizot 15,3 s) | M4_10 %2,4 (ilk epizot 30,4 s) | 0,937 |

Doğrulamada başka sağlam uçuş olmadığı için val AUROC'u yalnızca öğrenilen uçuşun kalanıyla hesaplanır;
eğitim ve test AUROC'larıyla karşılaştırılamaz.

**Sentetik masa senaryosu (SENTETİK; 40 Hz dengeli fan, 60 s öğrenme, değişiklik 180 s'de, 5 tohum):**

| Dengesizlik | bands | embedding |
|---|---|---|
| 1× ×3 + 2× harmonik | 5/5, 0,39 s | 5/5, 0,31 s |
| 1× ×2 | 5/5, 0,39 s | 5/5, 0,31 s |
| 1× ×1,5 | 5/5, medyan 0,48 s (en kötü 6,2 s) | 5/5, 0,31 s |
| 1× ×1,25 | 0/5 | 5/5, medyan 0,48 s |
| Değişiklik öncesi yanlış alarm (toplam 10 dk) | 0 | 0 |
| Kart 30° eğilip tutuluyor (arızasız) | eğilme sırasında 1 epizot, sonra 0 (5/5) | aynı (5/5) |

Masa senaryosunda embedding daha duyarlıdır; uçuşlar arası sağlam uçuşlarda ise yanlış alarmı kabul edilemez
düzeydedir. Varsayılan `bands`; `learn --features embedding` seçeneği kodda durur ama doğrulanmış varsayılan değildir.

## Güven kalibrasyonu (ADR-0010)
Sıcaklık ölçekleme doğrulamada uyduruldu: sınıflandırma T = 0,671 (model az emin), şiddet T = 0,971. ECE
(sınıflandırma) doğrulama 0,0434 → 0,0077, `test-seti/` 0,0611 → 0,0163; şiddette önemli değişiklik yok. Sınıf
kararları değişmez. Ayrıntı ve uygulama kapsamı: [adr/0010](adr/0010-confidence-calibration.md#sonuç-2026-12-10).

## Arızalı motorun konumu (ADR-0011, araştırma)
Şiddetler arası iki katlı protokol, resmî test uçuşları hariç 5 motor: CNN 0,703 / 0,420 (ort. 0,561), lojistik
regresyon 0,520 / 0,533 (ort. 0,527); şans 0,20, eşik 0,6 → sınırlama. Ayrıntı:
[adr/0011](adr/0011-fault-isolation-research.md#sonuç-2026-12-10).

## TIDL karışık hassasiyet (şiddet başlığı)
258 doğrulama penceresinde, x86 emülasyonu: gerçek pencerelerde şiddet argmax uyumu INT8 0,936; şiddet katmanları
16-bit 0,942; gövdenin son katmanlarıyla birlikte 16-bit 0,948 (172 pencerede en fazla 2 pencere fark). INT8 korundu.
Kayıp esas olarak gövde kuantalamasından geliyor. Ham çıktı:
[`tidl_karisik_hassasiyet.json`](../benchmarks/dogrulama_2026-12-09/tidl_karisik_hassasiyet.json).

## Aşama aşama gecikme profili (`python -m tiny_aero profile`)
Sentetik akış, 2000 pencere, ısınma hariç, CPU, 1 iş parçacığı (O1 değil):

| Ortam | Toplam/pencere ort. (ms) | p99 | Çıkarım ort. | Açıklama (alarm girişi) | Bütçe payı (p99) |
|---|---|---|---|---|---|
| Geliştirme makinesi (Apple M2, boşta) | 0,42 | 0,46 | 0,038 | 1,25 | ×185 |
| ARM64 sunucu konteyneri | 1,48 | 3,43 | 0,152 | 3,96 | ×25 |

Bütçe 32/375 s = 85,3 ms. JSONL yazımı ve şiddet EWMA'sı sayılmaz; yenilik skoru her pencerede hesaplanır
(çalışma zamanında kapılı), yani toplam temkinlidir. Ham çıktılar: `asama_gecikme_profili_*.json`.

## Kart günü uyarlaması (ADR-0012; sentetik masa kayıtları, boru hattı denemesi)

`training/device_update.py`, 6 sentetik fan kaydı (6 × 30 s, 48–52 Hz; **gerçek kart kaydı değil**).
İnce ayarsız macro F1 0,00; başlık uyarlaması LORO 1,00; şiddet/gömme çıkışı farkı 0. Tekrar verisi
taraması (yalnızca UAV doğrulama; test seti okunmadı):

| Kayıp payı w | Pencere/sınıf | UAV doğrulama sonrası (önce 0,928) | Sentetik LORO |
|---|---|---|---|
| 0,5 | 200 | 0,878 | 1,000 |
| **0,5** | **600** | **0,906** (seçilen) | **1,000** |
| 0,7 | 600 | 0,914 | 0,994 |
| 0,85 | 600 | 0,919 | 0,961 |

Aday model TIDL 11_00_06_00 ile derlendi: 1 alt çizge, 14/14 düğüm; x86 emülasyonu ↔ CPU karar uyumu
64/64. Kaynak: `benchmarks/dogrulama_2026-12-09/kart_uyarlama_sentetik.json`.

## Uzaktan demo simülasyonu (ADR-0013; simülasyon, kart ölçümü değil)

`training/simulate_remote_demo.py`: gerçek sürücü kodu, simüle ICM-20948 (dinlenme gürültüsü + öz-test bitleri,
DLPF köşesinde birinci dereceden yanıt), dağıtılan ONNX (CPU). Öz-test büyüklüğü varsayımdır (2–400 mg).
Tüm büyüklüklerde dinlenmede yanlış cihaz bölümü 0, uyarım kapanınca bölüm kapanıyor; cihaz anomalisi 8 Hz kare
dalgada 0,33–0,41 s, 3 Hz'de 0,38–0,46 s, 50 ms darbede ≥25 mg için 0,35 s (2–10 mg'da yok). Sınıflandırıcı
(8 Hz kare dalga) 10–50 mg'da çoğunlukla `abnormal_vibration`, ≥100 mg'da `impact_or_shock` diyor; 3 Hz'de 100 mg'da
çoğunluk `unknown` (83/129), ≥200 mg'da `impact_or_shock`; 50 ms darbede birkaç pencere `abnormal_vibration`
ya da `impact_or_shock`; öz-test İHA arızası olmadığı
için bu etiket teşhis sayılmaz. Kaynak: `benchmarks/dogrulama_2026-12-09/uzaktan_demo_simulasyon.json`.

## Olay düzeyinde değerlendirme ve alarm kalıcılığı (ADR-0015, ADR-0016; gerçek test uçuşları, tek çalıştırma, O1 değil)

Pencere düzeyindeki test başarımı (macro F1 0,950) sahadaki yanlış alarm sıklığını göstermez. Önceden yazılmış
protokolle dondurulmuş izleyici test uçuşlarında bir kez çalıştırıldı:
- Eski varsayılan (ANOMALY'ye girmek için 2 pencere): başlangıç tespiti 4/4, 0,32–0,52 s; ancak sağlam
  uçuşlarda 117 s'de 8 yanlış alarm bölümü.
- Kalıcılık, yalnızca eğitim ve doğrulama uçuşlarıyla ve önceden yazılmış kuralla 6 pencereye çıkarıldı
  (yeni varsayılan).
- Testte yeni varsayılanla yanlış alarm 3 bölüm (%1,1 süre). Tespit 4/4, ancak hafif hasarda (M4_5) 4,7–4,9 s
  sürdü.

Ayrıntı: `benchmarks/dogrulama_2026-12-09/olay_duzeyi_{val,test}.json`, `alarm_kaliciligi_{secim,test}.json`.
- "n pencerenin k'sı" oylama kuralı (ADR-0017) eğitim ve doğrulamada mevcut ardışık kuraldan iyi çıkmadı.
  Hızlı adaylar yanlış alarm üretti; diğerleri eşit kaldı. Önceden yazılmış eşitlik kuralı mevcut kuralı seçti,
  test çalıştırılmadı (`alarm_oylama_secim.json`).

## Dış doğrulama: DronePropA (ADR-0018; sıfır atış, başarısız)

Başka bir dört rotorlu araçta (QDrone 2; kenar kesiği, çatlak, yüzey kesiği; 60 uçuş) hiç eğitim yapılmadan:
- sınıflandırıcının pencere AUROC değeri 0,475 / 0,481, yani şans düzeyi;
- sağlam pencerelerin %57–72'si anomali sayıldı;
- öğren ve izle katmanının AUROC değeri 0,58–0,59.

Model başka bir platforma doğrudan taşınamıyor. **Çekince:** DronePropA'nın 1 kHz sinyali yalnızca kenar
örtüşmesi süzgeciyle 375 Hz'e indirildi; eğitim verisindeki uçuş kontrolcüsü süzgeci (ivme 20 Hz, jiroskop 46 Hz)
ya da kartın DLPF'si uygulanmadı. Model, eğitim/dağıtım zinciri yerine filtresiz 1 kHz zincirle beslendi; bu
yüzden sonuç platform farkını girdi zinciri farkından ayıramaz; bu çekince ADR-0019 ile kapatıldı (aşağıda). Kaynak:
[`benchmarks/dis_dogrulama_dronepropa.json`](../benchmarks/dis_dogrulama_dronepropa.json).

## Dış doğrulama, sensör zinciri eşlenmiş: DronePropA (ADR-0019; ön kayıtlı, tek çalıştırma)

Ön kayıt SP2 verisi indirilmeden önce commit edildi; SP2 (onay seti) ve SP1, IMU 1 ve IMU 2, CPU FP32. Ayrıntı ve
sapmalar: [ADR-0019](adr/0019-external-validation-matched-chain.md) "Sonuç". Kaynak:
[`benchmarks/dis_dogrulama_dronepropa_v2.json`](../benchmarks/dis_dogrulama_dronepropa_v2.json).

| Soru | Bulgu |
|---|---|
| Girdi eşlendi mi? (ivme AC RMS / UAV-FD sağlam) | Ham zincir 7,29–15,22 ×, eşlenmiş zincir 0,78–0,90 × |
| Sınıflandırıcı, eşlenmiş zincir (A2), pencere AUROC | SP2 IMU 1 **0,449**, SP2 IMU 2 0,409, SP1 IMU 1 0,433; sağlam pencerelerin 0,969'u anomali |
| AdaBN tarzı yeniden standartlaştırma (A3/A4) | En fazla 0,580 (SP2 IMU 1, A3); SP1'de etkisiz (0,478) |
| S1 kararı (ön kayıtlı kural) | AUROC ≤ 0,60 ve genlik eşlenmiş → **"platform sınırı" yargısı savunulabilir** |
| Öğren ve izle (B1–B5), pencere AUROC | SP2 0,74–0,90, SP1 0,58–0,66; B5 (doğal hız, LORO) SP2 IMU 1 0,894, bütçede tespit 0,667 |
| S2 kararı | Kural geçildi, ama **kanıt sayılmaz**: değiştirilmemiş yöntem (B1) de SP2'de 0,846; B5 SP1'de kuralı geçemiyor (0,643); arıza/oturum karışıklığı dışlanamıyor; sabit eşikte tespit ≤ %29 |
| IMU 1 ↔ IMU 2 | Ham zincirde IMU 2'nin ivme AC RMS'i yaklaşık iki kat (4,96 ↔ 2,74 m/s²); fark sensör yerleşiminden ve titreşim yolundan |

## Alan içi istatistiksel sağlamlık (ADR-0020; test verisine dokunulmadı, tek tohum)

Ön kayıt: [ADR-0020](adr/0020-in-domain-statistical-rigour.md). Ham çıktılar:
[`benchmarks/dogrulama_2026-12-12/`](../benchmarks/dogrulama_2026-12-12/README.md) (kod commit'i `d26e76a`).
Bütçe kuralı gereği yalnızca tohum 1 koştu (ön kayıt 3 tohum istiyordu); tohum 2 ve 3 sonradan ADR-0022 (B) ile
tamamlandı (aşağıda). Erken
durdurma kapatıldı (son dönem birincil). Çalışma zamanı varsayılanları değişmedi.

| Analiz | Bulgu | Kaynak |
|---|---|---|
| (a) LOMO, 5 kat (M1, M2, M3, M5, M6 + birer sağlam uçuş) | Gerçek veri F1 resmî tanımla ortanca **0,5624** (0,3742–0,7440); 2 sınıf görünümüyle ortanca **0,7399** (0,4807–0,8437); havuzlanmış OOF resmî 0,4585 [0,4466–0,6959], 2 sınıf 0,6877 [0,6686–0,7057]. **Test 0,9249 aralığın üstünde:** test motoru M4 elverişli, başlık sayısı iyimser. NO_FAULT1 iki katta da ~%45 doğru (uçuştan uçuşa değişkenlik büyük) | `lomo_cv.json` |
| (b) Kesin aralıklar (yeniden çalıştırma yok) | (6, 3) test yanlış alarmı 3 bölüm [0,62–8,77], saatte 92,2 [19,0–269,3]; başlangıç tespiti 4/4 Wilson [0,5101–1]; pencere bootstrap 3 sınıf F1 0,9500 [0,9292–0,9682], gerçek veri 0,9249 [0,8937–0,9529] (iid, iyimser dar) | `guven_araliklari.json` |
| (c) OOF alarm kuralı | Sağlam akış 3,44 dk, bütçe 0 bölüm; 58 adaydan **hiçbiri** sağlamadı, öneri yok. Mevcut (6, 3): **29 yanlış alarm bölümü** (saatte 506,3), başlangıç 10/10, ortanca 0,711 s; seçim verisinde 0'dı (ADR-0016 seçim yanlılığı). EWMA λ 0,1, c −1: 3 bölüm, 0,54 s | `alarm_oof_secim.json` |
| (c2) Öğren-izle eşiği | Bir-sağlam-uçuş-dışarıda (8,29 dk): ×1,5 (mevcut) 22 yanlış alarm, ×2,0 0 ama arızalı alarm oranı 0,3866 → 0,0529. CUSUM κ 0,5, h 2: 0 bölüm, oran 0,2739. Çok oturumlu öğrenmede ×1,5 bütçeye uyuyor | `ogren_izle_esik.json` |
| (d) Darbe stres (doğrulama pencereleri) | Eğitimde olmayan kısa biçimler 0,9675–1,0 (genelleşiyor); uzun tümsek 0,88 (kısmi); %50 tespit 0,366 g (jiroskop korunur) / 0,683 g (jiroskop ölçekli); gerçek pencerelerde yanlış "darbe" normal 0/954, titreşim 2/2932 | `darbe_stres.json` |
| (e) Şiddet karıştırıcıları | Negatif kontrol: sağlam uçuş kimliği dengeli doğruluk 0,7219 (şans 0,333) → belirsiz; doğrulama uçuşları 0,8184; ESC ortak değişkenleri şiddet etkisini açıklamıyor; LOMO şiddet ortancası 0,5724 (tohum 1; üç tohumla ADR-0033: tohum ortalamalarının ortancası 0,5524, aşağıda) | `siddet_kontrolleri.json` |
| (f) DLPF taraması (öykünme, kart değil) | Referans gerçek veri 0,8938; eğitim süzgeci yerine mevcut DLPF (23,9 / 51,2 Hz) 0,7900; DLPFCFG 4–6 0,46–0,62; ardışık (çift süzme) zincirde mevcut ayar 0,4574 | `dlpf_taramasi.json` |
| (g) Boşta kapısı marjı (sentetik) | Sınıflandırıcı tek başına tüm hücrelerde %100 titreşim; boşta kapısı 25–30 Hz'de 0,15, 35 Hz'de 0,2 m/s²'de bozuluyor | `bosta_kapisi_marj.json` |

## Motorlar arası genelleme müdahaleleri (ADR-0021; test verisine dokunulmadı, tek tohum)

Ön kayıt: [ADR-0021](adr/0021-generalisation-lomo.md). Ham çıktı: `benchmarks/dogrulama_2026-12-13/genelleme_lomo.json`.
Gerçek veri F1 (2 sınıf görünümü) LOMO ortancası: taban 0,7399; (A) AdaBN 0,3189, (B) uçuş düzeyi artırım 0,7342,
(C) mixup 0,7329. Üçü de önceden yazılan kuralı (ortanca +0,05) geçemedi → **olumsuz**, jüri modeli değişmedi.
(B) en kötü iki katı iyileştirdi (M1 0,48 → 0,65, M2 0,56 → 0,62) ama ortancayı yükseltmedi. AdaBN tüm katlarda
zarar verdi; keşif amaçlı kontrol, bunun nedeninin BatchNorm istatistiklerinin yeniden kestirilmesi olduğunu gösteriyor.

## Klasik taban ve CNN tohum değişkenliği LOMO'da; test uçuş dökümü (ADR-0022)

Ön kayıt: [ADR-0022](adr/0022-lomo-classical-baseline.md). Ham çıktılar:
[`benchmarks/dogrulama_2026-12-14/`](../benchmarks/dogrulama_2026-12-14/README.md).

| Analiz | Bulgu | Kaynak |
|---|---|---|
| (A) RandomForest (E01'in en iyisi, 84 öznitelik), aynı 5 LOMO katı, tohum 1 | Gerçek veri F1 2 sınıf ortancası RF **0,7734** (0,6499–0,8835), CNN 0,7399 (0,4807–0,8437); fark +0,0335 < 0,05 → ön kayıtlı kurala göre **fark yok sayılır**. RF 3/5 katta önde; resmî tanımla RF 0,6499, CNN 0,5624; 3 sınıf RF 0,8488, CNN 0,8263. Havuzlanmış OOF 2 sınıf RF 0,7969, CNN 0,6877 (eşleştirilmiş fark CNN − RF −0,1092 [−0,1263; −0,0922], uçuş içi bloklar, dar). RF tohum 1/2/3: 0,7734 / 0,7736 / 0,7691. E01 yeniden üretimi (M3, `random_state=0`): 0,8475 = 0,8475. **LOMO'da CNN üstünlüğü görülmedi** | `lomo_klasik_rf.json` |
| (B) CNN LOMO tohum 2 ve 3 (Apollon, Docker; ADR-0020 ön kaydı tamamlandı) | Tohum başına 2 sınıf ortanca 0,7399 / 0,6846 / 0,7447; tohum ortalamalarının ortancası **0,7327** (0,5059–0,8647), resmî tanımla 0,5765; tohumlar arası en büyük kat farkı 2 sınıf görünümünde 0,1249, resmî tanımla 0,312 (ikisi de M2). Test 0,9249 hiçbir tohum ve katta aşılmıyor (en yüksek 0,8979) | `lomo_cnn_tohum_1_3.json` |
| (C) Test tahminlerinin uçuş dökümü (yeni çıkarım yok) | Gerçek pencere doğruluğu (CPU): NO_FAULT5 69/72, NO_FAULT6 84/88, **FAULT_M4_5 60/76 = 0,7895** [0,6850–0,8660], FAULT_M4_10 83/84; 24 hatanın 16'sı hafif hasarlı uçuşta. O1 TIDL: 70/72, 85/88, 58/76, 83/84. Darbe: 160 örnek 160 ayrı taban penceresinden, 66'sının tabanı sette gerçek örnek; ikisinde de 1,0. CPU ↔ O1 8 örnekte farklı | `ucus_dokumu_test.json` |

Hata türleri farklı: CNN arızalı uçuşları "normal" sayıyor (FAULT_M2_5 0,0543), RF sağlam uçuşları "titreşim"
sayıyor (NO_FAULT1 0,2340 / 0,3177). Jüri modeli değişmedi; CNN montaj dayanıklılığı (ADR-0007) ve TIDL için seçildi,
RF'nin yön değişimine dayanıklılığı bu çalışmada sınanmadı.

## Şiddet başlığının LOMO analizi üç tohumla (ADR-0033; ön kayıtlı, test verisine dokunulmadı)

Ön kayıt: [ADR-0033](adr/0033-siddet-lomo-3-tohum.md) (`be944ca`). Ham çıktı:
[`benchmarks/dogrulama_2026-12-16/siddet_lomo_3tohum/`](../benchmarks/dogrulama_2026-12-16/siddet_lomo_3tohum/README.md).
ADR-0020 (e) 4 ölçüsü (katın son dönem gövdesinden sabit gömme + mlp32 başlığı, 30 dönem, son dönem; dışarıdaki üç
uçuşta şiddet macro F1) önce yalnızca tohum 1 ile vardı: `training/severity_controls.py` kontrol noktasını her tohum
için tohum 1 klasöründe arıyor, tohum 2–3'ü (ADR-0022 (B) gövdeleri) bulamayınca sessizce atlıyordu. Düzeltildi
(`lomo_run_dir`; eksik kontrol noktası hesaplamadan önce hata verir). Bu Mac'te CPU, 106 s; yeni gövde eğitilmedi.

| Kat | Tohum 1 | Tohum 2 | Tohum 3 | Ortalama ± SS |
|---|---|---|---|---|
| M1 | 0,3317 | 0,3367 | 0,3241 | 0,3308 ± 0,0063 (şansa yakın) |
| M2 | 0,4883 | 0,5140 | 0,4926 | 0,4983 ± 0,0138 |
| M3 | 0,8272 | 0,8461 | 0,8515 | 0,8416 ± 0,0128 |
| M5 | 0,6626 | 0,5779 | 0,6984 | 0,6463 ± 0,0619 |
| M6 | 0,5724 | 0,4743 | 0,6106 | 0,5524 ± 0,0703 |
| Tohum ortancası | 0,5724 | 0,5140 | 0,6106 | 0,5657 ± 0,0487 |

- Parite: tohum 1 commit'li `siddet_kontrolleri.json` ile **birebir** (5 katta F1, her uçuşta `k` / `n`).
- Birincil M (tohum ortalamalarının ortancası) **0,5524 → K1**: tek tohum yorumu korunur; şiddet başlığının motorlar
  arası genellemesi zayıf, test 0,802 (M4) iyimser. 0,802'yi yalnızca M3 katı aşıyor. En büyük tohum aralığı 0,1363
  (M6) < 0,15; tohum değişkenliği katlar arası farktan çok küçük.
- Uçuş kimliği karıştırıcısını çözmez (negatif kontrol 0,7219; LIMITATIONS md. 17).

## Öğren ve izle katmanı görülmemiş motorda (ADR-0035; ön kayıtlı, test verisine dokunulmadı; sonuç olumsuz)

Ön kayıt: [ADR-0035](adr/0035-learn-monitor-unseen-motor.md) (`7689e9d`, analizden önce tek başına commit'li). Ham çıktı:
[`benchmarks/dogrulama_2026-12-18/ogren_izle_lomo/`](../benchmarks/dogrulama_2026-12-18/ogren_izle_lomo/README.md)
(`python -m training.learn_monitor_lomo`, bu Mac, CPU, 33 s; yeni eğitim yok). Her LOMO katında eşli sağlam uçuşun
ilk 20 s'sinden cihaz tabanı (ADR-0009 sabit ayarları, `bands`) öğrenildi; kalanı ↔ o motorun %5 ve %10 uçuşları.
Karşılaştırma: aynı motor olmadan eğitilmiş CNN'in commit'li karışıklık matrislerinden dengeli tespit (3 tohum
ortalaması; 15 kontrol noktasında yeniden hesap birebir aynı). Kontrol: başka sağlam uçuşlar.

| Kat | AUROC (kalan ↔ arızalı) | AUROC_ctrl (kalan ↔ başka sağlam) | Tespit (eşikte) | BAL_det | BAL_clf (CNN) |
|---|---|---|---|---|---|
| M1 | 0,9863 | 0,9457 | 0,1032 | 0,5516 | 0,5492 |
| M2 | 0,9999 | 0,9604 | 0,7639 | 0,8819 | 0,7219 |
| M3 | 0,9922 | 0,7170 | 0,6790 | 0,8395 | 0,8996 |
| M5 | 0,9615 | 0,7194 | 0,0305 | 0,5153 | 0,8007 |
| M6 | 0,9761 | 0,9457 | 0,1492 | 0,5746 | 0,7003 |

- Kural: ortalama AUROC ≥ 0,70 **ve** en az 4/5 katta BAL_det > BAL_clf. Birinci koşul tuttu (0,9832), ikinci
  tutmadı (2/5) → **DESTEKLENMEDİ**.
- Uçuş kimliğinin payı kata göre değişiyor: M1/M6/M2'de taban başka sağlam uçuşları da iyi ayırıyor (AUROC_ctrl
  0,9457 / 0,9457 / 0,9604), skor büyük ölçüde uçuş kimliği; M3/M5'te AUROC_ctrl 0,7170 / 0,7194 ve başka sağlam ↔
  arızalı AUROC 0,9706 / 0,8624, arızaya özgü bileşen var. Fark koşulu bilgi olarak tuttu (0,1256 ≥ 0,10; karara girmez).
  Öğrenilen uçuşun kalanında yanlış alarm 0, ama başka sağlam uçuşlarda pencerelerin %0,2–13,1'i eşiği aşıyor.
- M3 katı ADR-0009 doğrulamasının birebir yeniden üretimidir (AUROC 0,9922; alarm süresi %22,7 / %99,6).

## Geniş model (ADR-0026; ön kayıtlı, yalnızca doğrulama, test verisine dokunulmadı; sonuç olumsuz)

E08yfw tarifi, yalnızca genişlik değişti; tohum 1–3; derleme/eğitim sunucusunda Docker. Kaynak:
[`benchmarks/dogrulama_2026-12-16/genis_model/`](../benchmarks/dogrulama_2026-12-16/genis_model/README.md)
(`karar_a_c.json`, `saglamlik.json`, `derleme/*/`).

| Deney | Genişlik | MAC / pencere | Parametre | Val macro F1 (tohum 1 / 2 / 3; ort.) | flip180x ort. | rot_random ort. | INT8 emülasyon ↔ FP32 argmax uyumu (paketlenen tohum 1, n=258) |
|---|---|---|---|---|---|---|---|
| E08yfw (referans, eşik) | 24-48-96 | 940.320 | 21.219 | 0,9168 / 0,9279 / 0,9110; 0,918554 | 0,914132 | 0,743367 | 0,9922 (jüri modeli, `model/manifest.json`) |
| E09w2 | 32-64-128 | 1.614.208 | 36.995 | 0,9443 / 0,9292 / 0,9146; 0,929347 | 0,915087 | 0,748413 | 0,9574 |
| E09w4 | 64-128-256 | 6.112.000 | 143.619 | 0,9376 / 0,9321 / 0,9244; 0,931384 | 0,927346 | 0,752645 | 0,9767 |

Kural (A) (ortalamalar ≥ E08yfw; sağlamlıkta en çok 0,01 geri) iki adayda da geçti. Kural (C) (1 alt-graf, tüm
düğümler C7x ve argmax uyumu ≥ 0,99) iki adayda da **geçmedi**: derleme tam (1 alt-graf, 11/11 düğüm C7x), ama uyum
eşiğin altında; uyumsuzluklar normal ↔ anormal titreşim arasında. Seçilen aday yok: isteğe bağlı model klasörü
eklenmedi, jüri modeli değişmedi. LOMO (B) koşulmadı, kartta ölçülmedi. Altı koşunun `run.json`'u kod commit'ini
kaydetmedi (ADR-0026 "Plandan sapmalar" 5).

### INT8 kalibrasyon ızgarası (ADR-0028; ADR-0026'dan sonra tasarlanan ön kayıtlı takip; sonuç olumsuz)

Aynı iki aday (paketlenen tohum 1; yeniden eğitim yok), yalnızca TIDL derleme/nicemleme ayarları değişti. Aday başına
sabit 6 hücre; seçim S1 = `val_emul_258` (n=258), S2 (doğrulama bölmesinde S1 ile indeksçe ayrık 510 pencere)
yalnızca geçen hücre için tek bakış. Kalibrasyon yalnızca eğitim bölmesinden; test verisi okunmadı. Kaynak:
[`benchmarks/dogrulama_2026-12-16/genis_model_kalibrasyon/`](../benchmarks/dogrulama_2026-12-16/genis_model_kalibrasyon/README.md)
(`karar.json`, `secim_s1.json`).

| Hücre | Ayar | E09w2 S1 uyum | E09w4 S1 uyum |
|---|---|---|---|
| G0 | ADR-0026 ayarı (`calib_120`, 64 kare, 5 yineleme, 8 bit); yeniden üretim kontrolü | 0,9574 (247/258) | 0,9767 (252/258) |
| G1 | `calib_510`, 510 kare, 25 yineleme | 0,9186 (237) | 0,9225 (238) |
| G2 | G1 + kanal başına ağırlık (`accuracy_level=9`) | 0,9186 (237) | 0,9225 (238) |
| G3 | G1 + ilk evrişim ve doğrusal katman 16 bit | 0,8992 (232) | 0,9264 (239) |
| G4 | G1 + üç evrişim ve doğrusal katman 16 bit | 0,8992 (232) | 0,9264 (239) |
| G5 | G1 + `tensor_bits=16` | 0,9070 (234) | 0,9264 (239) |

Her hücre 1 alt-graf, 11/11 düğüm C7x; eşik ≥ 0,99 (256/258) hiçbir hücrede tutmadı, seçilen hücre yok: S2'ye
adaylar için bakılmadı, model klasörü eklenmedi. G0, ADR-0026 emülasyonunu birebir yeniden üretti; G2'nin emüle
çıktıları G1 ile bayt bayt aynı (kanal başına seçenek etkisizdi); ölçülen 16 bit katman sayısı G3'te 5, G4 ve G5'te
8. Okuma (karara girmez): G1–G5 G0'a göre kalibrasyon kümesini, kare ve yineleme sayısını birlikte değiştirir; emüle
INT8 bu hücrelerde sınıf 0'ı fazla tahmin ediyor, ama neden (yanlılık kalibrasyonu yinelemeleri ya da kalibrasyon
kümesi ↔ etkinlik aralıkları) ayrılamaz. Bilgi: jüri modelinin gönderilen artefaktları S1'de 0,9922 (256/258), S2'de
0,9882 (504/510). S2 yalnızca indeks düzeyinde ayrıktır (örtüşen pencereler); derlemelerin ön kayıt commit'inden
sonra koşulduğunun zamanlama kanıtı zayıftır (ADR-0028 "Plandan sapmalar").

## Yük altında gerçek zamanlılık (ADR-0031; ön kayıt 2026-12-16, kart koşusu 2026-12-16: EKSİK; yeniden koşu 2026-12-17: GEÇTİ)

Protokol, kod ve betikler herhangi bir koşudan önce commit edildi. Etiketli veri ve test kümesi kullanılmaz; sonuç
yalnızca gerçek O1'den gelir (`benchmarks/o1_<tarih>/rt_yuk/`: ham JSONL, `karar.json`, `OZET.md`).

| Öğe | Değer |
|---|---|
| Hipotez | FIFO kipinde, çıkarım çekirdeği dışındaki çekirdekler meşgulken `--cpu-affinity <son çekirdek> --rt-priority 50` hem TIDL hem CPU arka ucunda sıfır sensör kaybı ve geçersiz pencere, p99 pencere gecikmesi < adımın yarısı verir ve varsayılandan kötü değildir |
| Matris | {`bosta`, `yuk`} × {`tidl`, `cpu`} × {`varsayilan`, `rt`} = 8 hücre × 120 s, sabit sıra |
| Geçerlilik | G1–G6 (tek özet, gerçek sensör ve `fifo`, arka uç düşmemiş, ≥ 1266 pencere, RT ayarı tüm iş parçacıklarına uygulanmış, yük özeti) |
| Kural | R1 sensör bütünlüğü, R2 geçersiz pencere 0, R3 p99 ≤ 42,67 ms ve kaçırma 0, R4 RT varsayılandan kötü değil; GEÇTİ / KALDI / EKSİK (`scripts/rt_load_score.py`) |
| Kart dışı kuru çalıştırma | ARM64 Ubuntu 22.04 konteyneri, simüle IMU (O1 değil): sabitleme ve `SCHED_FIFO` uygulandı, CPU hücreleri geçerli, TIDL hücreleri koşamadığı için karar EKSİK (beklenen; SİMÜLASYON, sayıları sonuç değildir) |
| Jüri yolu | Değişmedi: bayraksız özet anahtarları aynı (testle); `tiny-aero/dev` temiz klonundan ARM64 konteynerinde (O1 değil) ağsız resmî değerlendirme `basarili`, macro F1 0,949951 |
| Kart koşusu (2026-12-16, `benchmarks/o1_2026-12-16/rt_yuk/`) | **EKSİK** (geçerli karar, kalan kural yok). TIDL: R1–R4 geçti (yük altında win p99 RT 11,62 ↔ varsayılan 28,60 ms, sınır 31,46; e2e p99 33,58 ↔ 49,43 ms). CPU: R1–R3 geçti (win p99 11,20 ms, kaçırma 0); R4 değerlendirilemedi: `yuk_cpu_varsayilan` geçersiz (G6, yük 65,007 s < 120 s). O hücrede IMU baştan ≈ 2 kat çerçeve verdi (752,4 Hz, `timestamp_reanchors` 2790), e2e negatif çıktı (p99 −679,88 ms; "max 0,00" sayacın başlangıç değeriydi, oturumdan sonra düzeltildi). Sonuç yok; hücre yeniden koşulmalı |
| Yeniden kart koşusu (2026-12-17, `benchmarks/o1_2026-12-17/rt_yuk/`) | **GEÇTİ** (geçerli karar, kalan kural yok; kod `52240e5`, sürücü düzeltmesi dahil). 8/8 hücre geçerli; TIDL ve CPU'da R1–R4 geçti; tüm hücrelerde FIFO sıfırlama / okuma hatası / kayıp 0, kaçırma 0, `rate_faults` 0. Yük altında win p99 varsayılan → RT: TIDL 16,78 → 11,66 ms, CPU 14,64 → 11,14 ms (max 40,72 → 14,59 / 37,05 → 12,14 ms; sınır 42,67). Varsayılan hücreler de R1–R3'ü geçti (bilgi). 2026-12-16 kararı (EKSİK) değişmez |

Bilinen sınır (ön kayıtta yazıldı): yük çıkarım çekirdeğini boş bırakır, bu yüzden R4 RT'nin zarar vermediğini sınar;
yükün tüm çekirdekleri kapsadığı ağır senaryo bu matriste yoktur.

## Gerçek O1 oturumu (2026-12-17; beşinci oturum, kart hareketsiz)

Kaynak: [`benchmarks/o1_2026-12-17/OZET.md`](../benchmarks/o1_2026-12-17/OZET.md). Kod `52240e5` (ICM-20948 FIFO hız
arızası düzeltmesi dahil); kurulum yeniden başlatmasız. Model değiştirilmedi; kart verisiyle eğitim ya da eşik ayarı
yapılmadı.

| Ölçüm | Sonuç |
|---|---|
| Resmî `calistir.py` (TIDL) | `basarili`, macro F1 0,949904; `sonuc_karsilastir.py`: AYNI (480/480, model SHA'ları eşleşiyor) |
| ADR-0031 yük altında gerçek zamanlılık (yeniden koşu) | **GEÇTİ** (yukarıda) |
| ADR-0029 sensör arızası kapısı (`benchmarks/o1_2026-12-17/sensor_ariza/`, varsayılan `poll` kipi) | **KALDI**: K1, K2, K4 geçti (dört simüle arızanın dördü zamanında yakalandı, her birinden sonra 1 pencerede normale dönüldü); K3 kaldı: arızalardan önceki 120 s'de 141 geçersiz pencere / 36 `SENSOR_INVALID` olayı, sonraki 120 s'de 27 / 7, neden `timestamp_gap` (sürücü: 4.751 kayıp, 4.518 geç, 10.859 yinelenen örnek, FIFO sıfırlama 0). Ön kayıtlı kural gevşetilmez |
| ADR-0030 dinlenme tutarlılığı (`benchmarks/o1_2026-12-17/tutarlilik/`; yalnız bilgi, karara girmez) | 480 s, 0 bayrak; yerçekimi normu 1,016 g, eğim 0,03°. Ön kayıtlı sonuç (kart dışı, kapsama koşulu) olumsuz kalır |
| Öğren-izle yanlış alarm (`benchmarks/o1_2026-12-17/yanlis_alarm/`) | 45,9 dk, 31.640 pencere: anomali olayı 0; 318 `SENSOR_INVALID` olayı, 1.269 geçersiz pencere (%4,0), örnek kaybı / zaman boşluğu; okuma kipi kanıt dosyalarında kayıtlı değil |
| ADR-0027 sensör zinciri v2 | Atlandı (tek deneme kuralı; 2026-12-16'da kaldı) |

## Gerçek O1 oturumu (2026-12-16; dördüncü oturum, kart hareketsiz)

Kaynak: [`benchmarks/o1_2026-12-16/OZET.md`](../benchmarks/o1_2026-12-16/OZET.md). Kod `b42e3d1`; kurulumda bir
yeniden başlatma gerekti. Model değiştirilmedi; kart verisiyle eğitim ya da eşik ayarı yapılmadı.

| Ölçüm | Sonuç |
|---|---|
| Resmî `calistir.py` (TIDL) | `basarili`, macro F1 0,949904, `tidl_aktif` 1; `sonuc_karsilastir.py`: AYNI (480/480, model SHA'ları eşleşiyor) |
| ADR-0027 sensör zinciri v2 | **GEÇMEDİ**: aday (SPI 1 MHz, boşaltma 12) 600 s'de 6 FIFO sıfırlaması (`misaligned`, 146 düşen), süreç CPU'su %46,65 ↔ `dlpf` %30,83 (+15,82 puan > +10), öz-test çıkış 3 (açılış okuma hatası). Varsayılan `dlpf` kalır |
| ADR-0031 yük altında gerçek zamanlılık | **EKSİK**: TIDL R1–R4 geçti; CPU `yuk_cpu_varsayilan` hücresi geçersiz (yukarıda) |
| ADR-0029, ADR-0030 kart adımları | Süre nedeniyle atlandı |

## Gerçek O1 oturumu (2026-12-11; uzaktan erişim kartı, kart hareketsiz)

İlk gerçek donanım ölçümleri. Kaynak ve ortam: [`benchmarks/o1_2026-12-11/README.md`](../benchmarks/o1_2026-12-11/README.md).
Edge AI paketi (`t3-gem-o1-edgeai` 11.0-3) kartta yoktu; oturumda kuruldu ve kart bir kez yeniden başlatıldı. Model
değiştirilmedi; kart verisiyle eğitim ya da eşik ayarı yapılmadı.

| Ölçüm | Sonuç |
|---|---|
| Resmî `calistir.py` (TIDL) | `basarili`, macro F1 0,9499, gerçek veri 0,9249, şiddet 0,7892, `tidl_aktif` 1, TIDL ↔ CPU uyumu 0,9833, çıkarım 1,47 / 1,54 ms (ort. / p95), RSS 60,6 MB |
| Model tek başına (2000 tekrar) | TIDL 1,37 ms (p99 1,77), CPU 1,06 ms (p99 1,29); **TIDL bu küçük modelde CPU'dan hızlı değil** |
| Süreç CPU kullanımı (30 s canlı) | TIDL %44,1, CPU %40,9 (tek çekirdeğin yüzdesi); CPU kazancı yok |
| Tüm işlem hattı (aşama profili) | Pencere başına TIDL 13,3 ms, CPU 13,0 ms (bütçe 85,3 ms) |
| Gerçek ICM-20948 | 3 s ham okuma 375,0 Hz, 0 kayıp; 25 s canlı izleme 234/234 pencere boşta, alarm 0 |
| Öz-test tepkisi | İvme 442,8 / 436,8 / 532,5 mg, jiroskop 111,2 / 130,8 / 150,7 dps; gürültünün yüzlerce katı |
| Demo provası (TIDL + öz-test) | Cihaz anomalisi 8 Hz'de 0,92 s, 3 Hz'de 0,60 s; 50 ms darbe yakalanmadı (6 pencere kuralı); dinlenmede yanlış bölüm 0 |
| Servis + MAVLink (60 s) | 679 pencere, yeniden başlama 0; 1195 MAVLink v2 çerçevesi, gönderim hatası 0 |
| 15 dk dayanıklılık (TIDL) | 372,0 Hz etkin; çıkarım dakika başına 1,73–1,75 ms; RSS 59,8 MB; yanlış anomali alarmı 0; **pencerelerin %2,4'ü `timestamp_gap` ile geçersiz** (yoklamalı okuma, FIFO yok) |

Oturumda bulunan ve düzeltilen hata: oturum betiğinin resmî betik çıktısını takım klasörünün içine yazması ilk
denemede `olcum_hatasi` verdi; `scripts/board_day.sh` düzeltildi (`055f130`) ve düzeltilmiş betik aynı oturumda
`basarili` verdi.

