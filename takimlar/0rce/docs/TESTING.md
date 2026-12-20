# Testler

Son güncelleme: 2026-12-16. İlgili: [`ARCHITECTURE.md`](ARCHITECTURE.md), [`SECURITY.md`](SECURITY.md),
[`INFRASTRUCTURE.md`](INFRASTRUCTURE.md).

## 1. Çalıştırma

Takım klasöründen, geliştirme sanal ortamıyla (Python 3.10 + numpy, onnxruntime, torch, scipy, scikit-learn):

```bash
python -m pytest tests -q                       # tümü
python -m pytest tests/test_core.py -q -k evaluate_end_to_end
```

`tests/conftest.py`, `src/` ve takım kökünü `sys.path`'e ekler; kurulum gerekmez. `torch`/`onnxruntime`
yoksa ONNX gerektiren testler, `scipy` yoksa `test_data_pipeline.py` atlanır (`pytest.importorskip`).

2026-12-18 çıktısı (geliştirme iş istasyonunda, `python -m pytest -q tests`: 998 passed, ADR-0034 KALDI sonrası varsayılanın `poll`'a geri alınmasından sonra da (test sayısı değişmedi; varsayılanı denetleyen testler `poll` bekler); ondan önce 998, ADR-0035 analiz testlerinden sonra; ondan önce 973 (ADR-0034 FIFO varsayılan okuma kipi ve inceleme düzeltmeleri), ondan önce 953, önceki 2026-12-17: 914; dosya başına sayılar `--collect-only` ile; tek komutluk tüm denetimler: `bash scripts/quality_gate.sh`):

| Dosya | Sonuç |
|---|---|
| `tests/test_alarm_modes.py` | 31 passed |
| `tests/test_baseline.py` | 12 passed |
| `tests/test_baselines.py` | 14 passed |
| `tests/test_board_session.py` | 22 passed |
| `tests/test_calibration.py` | 9 passed |
| `tests/test_chain_v2.py` | 28 passed |
| `tests/test_cli_dryrun.py` | 47 passed |
| `tests/test_collect_results.py` | 1 passed |
| `tests/test_confidence_intervals.py` | 3 passed |
| `tests/test_consistency.py` | 16 passed |
| `tests/test_core.py` | 28 passed |
| `tests/test_dashboard.py` | 29 passed |
| `tests/test_data_pipeline.py` | 6 passed |
| `tests/test_demo_remote.py` | 41 passed |
| `tests/test_demo_kanit.py` | 17 passed |
| `tests/test_device_update.py` | 7 passed |
| `tests/test_event_eval.py` | 5 passed |
| `tests/test_evidence_map.py` | 13 passed |
| `tests/test_explain.py` | 10 passed |
| `tests/test_external_v2.py` | 17 passed |
| `tests/test_fifo_default.py` | 57 passed |
| `tests/test_fault_isolation.py` | 9 passed |
| `tests/test_fetch_dronepropa_inflate.py` | 3 passed |
| `tests/test_fifo_rate_fault.py` | 39 passed |
| `tests/test_fifo_selftest.py` | 17 passed |
| `tests/test_flight_augment.py` | 5 passed |
| `tests/test_health.py` | 12 passed |
| `tests/test_int8_calib_grid.py` | 17 passed |
| `tests/test_learn_monitor_lomo.py` | 6 passed |
| `tests/test_lomo_classical.py` | 8 passed |
| `tests/test_mavlink.py` | 26 passed |
| `tests/test_monitor.py` | 6 passed |
| `tests/test_no_board_hostname.py` | 6 passed |
| `tests/test_ood.py` | 7 passed |
| `tests/test_profiler.py` | 5 passed |
| `tests/test_provenance_env.py` | 3 passed |
| `tests/test_quality_gate.py` | 3 passed |
| `tests/test_remote_session.py` | 22 passed |
| `tests/test_rigour.py` | 9 passed |
| `tests/test_rt_load.py` | 86 passed |
| `tests/test_sensor_chain.py` | 37 passed |
| `tests/test_sensors.py` | 84 passed |
| `tests/test_sonuc_karsilastir.py` | 29 passed |
| `tests/test_service.py` | 28 passed |
| `tests/test_severity.py` | 6 passed |
| `tests/test_severity_lomo3.py` | 14 passed |
| `tests/test_spectrum.py` | 4 passed |
| `tests/test_stimulus.py` | 16 passed |
| `tests/test_stimulus_faults.py` | 17 passed |
| `tests/test_tidl_scaling.py` | 25 passed |
| `tests/test_wide_model.py` | 36 passed |
| **Toplam** (`pytest tests -q`) | **998 passed** |

## 2. Envanter

### `tests/test_core.py` — runtime çekirdeği ve değerlendirme

| Alan | Testler | Kapsam |
|---|---|---|
| CSV | `test_csv_roundtrip`, `test_csv_rejects_malformed`, `test_csv_nan_is_parsed_and_flagged`, `test_write_refuses_nonfinite` | Başlık/sütun/sayı denetimi, NaN'ın okunup doğrulayıcıda işaretlenmesi, sonlu olmayan değer yazmayı reddetme |
| Doğrulayıcı | `test_validator_clean_window_ok`, `test_validator_detects_issues`, `test_validator_jitter` | Temiz pencere, sert/yumuşak bulgular, zaman damgası titreşimi |
| Ön işleme | `test_tensor_layout_and_fixed_normalization`, `test_fit_window_and_sliding`, `test_resample_downsample_antialias`, `test_resample_handles_unsorted_and_duplicates`, `test_stream_windower` | NCHW düzeni, sabit normalizasyon, kırpma/doldurma, kenar örtüşmesi önleyici süzgeç, halka tampon ve boşlukta sıfırlama |
| Metrikler | `test_metrics_known_values`, `test_metrics_against_sklearn`, `test_latency_summary` | Elle hesaplanmış değerler ve scikit-learn ile karşılaştırma |
| Olaylar | `test_event_hysteresis`, `test_event_invalid_unknown_degraded`, `test_unknown_and_degraded_do_not_clear_alarm`, `test_jsonl_logger_strict_json` | Giriş/çıkış histerezisi, `SENSOR_INVALID`, `UNKNOWN`, `DEGRADED`; `UNKNOWN`/`DEGRADED` alarmı temizlemez; JSONL kayıtları katı JSON |
| Boşta kapısı | `test_idle_gate` | Durağan pencerede kural tabanlı `idle` kararı |
| Sözleşme | `test_manifest_validation` | `ModelManifest` alan doğrulaması |
| Backend | `test_backend_policy` | TIDL yokken `tidl` ve bayraksız `auto` hata verir; `auto + allow_cpu_fallback` CPU'ya geçer ve nedeni kaydeder; ONNX değişince SHA256 hatası |
| Uçtan uca | `test_evaluate_end_to_end` | Yer tutucu ONNX ile `sonuc.json` şeması (tüm alanlar sayı), `tahminler.csv`, `sonuc_meta.json`, `tidl_aktif=0`; değiştirilmiş örnekte checksum hatası |
| Güvenlik | `test_evaluate_rejects_path_traversal` | `etiketler.csv` içinde `../../etc/passwd` reddedilir |

### `tests/test_sensors.py` — sensör sağlayıcıları (donanımsız)

ICM-20948, yazmaç düzeyinde sahte bir çip (`FakeIcm20948`) ve sahte saatle (`FakeClock`) değiştirilir.

| Alan | Kapsam |
|---|---|
| spidev ABI | ioctl numaraları Linux başlıklarıyla, `spi_ioc_transfer` yapı düzeni, hatalı parametre reddi |
| Başlatma | Başlatma sırası, FS/DLPF bitleri, bayat banka kurtarma, `WHO_AM_I` hatasında taşıyıcının kapatılması, yapılandırma doğrulama ve ODR |
| Veri | Büyük-endian ayrıştırma (negatif değerler dahil), birim dönüşümü, ivme/jiroskop duyarlılıkları, doyma ve ölü veri yolu işaretleri |
| Zamanlama | Mutlak son tarihli zamanlama (sapma birikmez), gecikme sayaçları, okuma hataları ve ardışık hata sınırında `SensorError` |
| Yaşam döngüsü | `stop`/`close`, sahip olunan taşıyıcının kapatılması, soyut sınıf, `stop()`'un beklemeyi kesmesi, yeniden açmada durum sıfırlama |
| CSV oynatma | Sıra/değerler, gerçek zamanlı hız, artmayan zaman damgalarının atlanması, hatalı dosya |
| Sentetik | Determinizm, `is_live=False`, rest/vibration/impact/freeze/saturation/dropout/bias modları, durdurma, gerçek zamanlı tempo |
| CLI | `test_cli_record_with_fake_bus`: `record` alt komutu sahte veri yoluyla CSV + JSON yazar |

### `tests/test_data_pipeline.py` — veri hazırlama

`test_impact_injection_deterministic_and_bounded`, `test_biquad_dc_gain_and_attenuation`,
`test_contiguous_segments`, `test_committed_test_set_has_no_train_flights` (repodaki `test-seti/` grupları
yalnızca test uçuşlarıdır ve örnek sayısı ≤ 500).

### `tests/test_baselines.py` — klasik öznitelikler

Öznitelik şekli ve sonluluk, hatalı şekil reddi, sinüs için RMS/tepe-tepe/tepe faktörü, Gauss için basıklık,
bant enerjisinin doğru bantta olması, büyüklük kanalları, eşik kuralının üç seviyeyi ayırması.

### `tests/test_dashboard.py` — isteğe bağlı pano

Durum ve sayfa sunumu, sınırlı pencere belleği, yol geçişi ve izin verilmeyen HTTP yöntemleri, kayıt
dosyasının kesilmesi, eksik dosya ve bozuk satırlar, sağlık/açıklama/bilinmeyen örüntü kayıtlarının sunulması
(`test_health_records`), spektrogram kayıtları (`test_spectrogram_records`), şiddet ve cihaz tabanı kayıtları
(`test_severity_and_device_records`), şiddetin son pencereden alınması, son pencerede şiddet yoksa temizlenmesi
(`test_severity_latest_window_and_clear`); tutarlılık olaylarının olay tablosunda kendi türüyle gösterilmesi
(ADR-0030).

### `tests/test_explain.py` — alarm açıklaması

Çıktı anahtarları ve JSON uyumluluğu, eksen paylarının toplamı 1, hedef sınıf seçimi, determinizm ve girdinin
değiştirilmemesi, Türkçe özet cümlesi, 104 Hz sinüste spektrum bandı, düşük frekans bandı ve kenarlar, çıkarım
bütçesi (sahte modelde tam 1 + 6 + 2 + 5 + 13 = 27 çağrı), olasılık düşüşü yokken özet, gerçek modelle bütçe ve
determinizm.

### `tests/test_health.py` — sağlık skoru ve sağlık uyarısı

Kararlı normal akışta yüksek skor ve uyarı yok; **yapay** kademeli rampada uyarının ortalama P(normal) 0,5'in
altına inmeden gelmesi (yalnızca birim simülasyonu; gerçek veriden türetilmiş sentetik vekilde uyarı ilk alarmdan
sonra geldi, [`EXPERIMENTS.md`](EXPERIMENTS.md)); seviye kuralının tek başına çalışması; tek anomali penceresinin
uyarı vermemesi; geçersiz pencerelerin sensör sağlığını düşürüp sağlık skorunu etkilememesi; boşta pencerelerin
skoru koruması; jiroskop sapması yokken bayrak olmaması, basamak sapma ve doğrusal kaymanın %5 içinde ölçülmesi;
10⁵ güncellemede sınırlı bellek; pencere hızından bağımsız zaman tabanlı EWMA; histerezisli temizleme.

### `tests/test_monitor.py` — `Monitor` tümleşik akışı

Bilinmeyen örüntü 4 pencere doğrulaması (debounce), alarm girişinde açıklama ve sağlık kaydı, durağan pencerenin
`idle` olarak etiketlenmesi, şiddetin yalnızca titreşim sırasında raporlanması
(`test_severity_only_reported_during_vibration`), `test-seti/` `grup` sütunundan şiddet etiketi
(`test_evaluate_severity_labels`), `learn` komutu ve cihaz tabanı katmanı (`test_learn_cli_and_device_layer`).

### `tests/test_baseline.py` — öğren ve izle (cihaz tabanı)

Ledoit-Wolf kestiriminin scikit-learn ile aynı sonucu vermesi (üç boyut), eşik kuralı (yüzdelik × çarpan),
JSON gidiş-dönüş, `bands` öznitelik fonksiyonu, embedding tabanının öznitelik fonksiyonu istemesi, 4 pencere
debounce'u, öğrenicinin süreyi biriktirip boşta/geçersiz pencereleri atlaması, sabit özniteliklerde çökmeme,
ham pencerelerle izleme.

### `tests/test_severity.py` — hasar şiddeti başlığı

Uçuş kimliğinden etiket eşlemesi, darbe pencerelerinin şiddetten çıkarılması, gövde ve sınıflandırma başlığının
dondurulması, çok çıkışlı ONNX dışa aktarımı ve `logits` özdeşlik denetimi (farkı yakalaması dahil), aday
paketin üç çıkışı ve manifesti.

### `tests/test_spectrum.py` — pano spektrumu

Sinüsün doğru bantta tepe vermesi, JSON uyumluluğu ve DC çıkarımı, sentetik titreşimde baskın frekans,
hesaplamanın ucuz olması (pencere başına < 2 ms sınırı).

### `tests/test_device_update.py` — kart günü araçları
- `device_update`: yalnızca başlık eğitilir; şiddet/gömme çıkışı dağıtılan modelle aynı; aday manifestte TIDL
  ve sıcaklık temizlenir, yan dosyalar yeni ONNX'e bağlanır; `model/` üzerine yazma ve geçersiz ağırlık reddedilir.
- `scripts/live_summary.py`: canlı olmayan kaynak veya dinlenmede yüksek alarm oranı → çıkış kodu 3.
- `board_day.sh`, `demo.sh` sözdizimi.

### `tests/test_stimulus.py` — uzaktan demo uyarımı (ADR-0013)
- Kontrol dosyası sözdizimi, kare dalga/darbe zamanlaması, 120 s güvenlik kapanışı, geçersiz komutun yok sayılması.
- Öz-test bitleri doğru yazmaçlara yazılır, diğer bitler korunur, kapanışta temizlenir; kaynak kimliği `+selftest`.
- Yazılım enjeksiyonu sinyal ekler ve `injected` olarak işaretlenir; `run_stream` komutları (her geçişi değil) kaydeder.
- Pano uyarım bandı verisi; simüle edilmiş kartla uçtan uca: uyarımda cihaz anomalisi, dinlenmede sessiz, bölüm kapanır.

### `tests/test_remote_session.py` — uzaktan oturum araçları
- `rehearsal_summary.py`, simüle kartla gerçek bir prova kaydında: kare dalgada cihaz anomalisi < 1 s, uyarım
  kapanınca bölüm biter, dinlenmede yanlış bölüm yok; elle kurulmuş kayıtta yanlış bölüm yakalanır.
- `unpack_results.sh`: geçerli paket açılır; `..`, mutlak yol, beklenmeyen klasör ve bozuk kopya (sha256) reddedilir.

### `tests/test_ood.py` — bilinmeyen örüntü dedektörü

Öznitelik şekli ve sonluluk, yerçekimi/eğimden bağımsız ivme bantları, sınıf ortalamasına yakın pencerede düşük
uzak pencerede yüksek skor, JSON gidiş-dönüş, ONNX SHA256 bağı, repodaki `model/ood.json`'un repodaki modele bağlı
olması, numpy AUROC hesabı.

### Diğer test dosyaları (2026-12-11 ve sonrasında eklenenler)

| Dosya | Kapsam |
|---|---|
| `tests/test_cli_dryrun.py` | Simüle çiple (`TINY_AERO_DRY_RUN=1`) CLI demo/ürün yolları: `live --stimulus selftest`, `serve --max-seconds`, öz-test kararı, kimlik kaydı, sensör sayaçları, çökmede özet, ortak pencere geçerlilik kuralı, argüman doğrulama, sahte TIDL artefakt denetimi. Resmî test setini okumaz |
| `tests/test_external_v2.py` | ADR-0019: eşlenmiş sensör zinciri, bölüm/çalışma noktası mantığı, `bands_native` öznitelikleri, girdi yeniden standartlaştırma, gerçek veri olmadan sentetik uçtan uca deneme |
| `tests/test_rigour.py` | ADR-0020 yardımcıları: kesin aralıklar (Poisson, Wilson, Clopper-Pearson), macro F1 anlamı ve 2 sınıf görünümü, blok bootstrap, alarm dedektörleri, stres üreteçleri |
| `tests/test_fetch_dronepropa_inflate.py` | DronePropA indiricisinde sınırlı ZIP açma (ağ yok) |
| `tests/test_quality_gate.py` | `scripts/quality_gate.sh` gizlilik taramasının hedef yolu ve desenleri |
| `tests/test_collect_results.py` | `training.collect_results` koşu başına kod sürümünü özete taşır |
| `tests/test_evidence_map.py` | (2026-12-15) README "Değerlendirme ölçütlerine göre kanıt" tablosu: her sayı aynı satırın "Kaynak" sütunundaki dosyada geçer (`Sınır` sütunundaki bağlantılar kaynak sayılmaz, `O1`/`p99` gibi tanımlayıcı rakamları sayı değildir, `.gz` açılarak okunur); alıntılar organizatör sayfasının arşiv kopyasında geçer |
| `tests/test_no_board_hostname.py` | (2026-12-15) İzlenen dosyalarda (`.gz` açılarak) uzaktan erişim kartının ana makine adı yok; arşivlenen resmî koşu özetlerinde `ortam.makine` = `<kaldirildi>` |
| `tests/test_sensor_chain.py` | (2026-12-15, ADR-0023) Yazılım sensör zinciri: biquad katsayıları `scipy.signal.butter` ile aynı, blok blok süzme = tüm akışta `lfilter`, kararlı hâlde başlangıç, analitik basamak tepkisi; FIFO sıfırlaması / zaman boşluğu / geçersiz örnekte süzgeç ve seyreltme fazının yeniden başlaması, kayıpsız yeniden çapalamanın boşluk sayılmaması; simüle çipte 1125 Hz FIFO'da taşma yok ve 375 Hz çıkış; öykünmenin yazılım aşaması = çalışma zamanı zinciri; CLI `--sensor-chain`; kart denetimi kararının ön kayıtlı kuralı uygulaması |
| `tests/test_alarm_modes.py` | (2026-12-15, ADR-0024) EWMA / CUSUM alarm kipleri: z tanımı ve kırpma; çalışma zamanı bayrakları tüm ızgarada çevrimdışı `alarm_oof` işleviyle aynı; varsayılan ardışık kuralın durum dizisi ADR-0024 öncesi donmuş başvuruyla aynı; boşta / geçersiz / `unknown` pencere kuralları; ortam değişkeni ve servis yapılandırması; öğren-izle CUSUM paritesi; kural geçmeden tek seferlik test geçişinin reddedilmesi |
| `tests/test_tidl_scaling.py` | (2026-12-15, ADR-0025) TIDL ölçekleme sondaları: ön kayıtlı 12 sondalı ızgara ve MAC'ler, kalibrasyon tensörleri (batch 1 eski davranışla aynı), derleme kaynağı SHA256'ları, batch içi konum denetimi, paketin tekrarlanabilirliği, kesişim kuralı (kesişim yok / ölçüm yok durumları dahil; O1 TIDL ölçümü olmadan iddia yazılmaz), oturum betiğinin kuru çalıştırması ve değiştirilmiş paketi reddetmesi |
| `tests/test_wide_model.py` | (2026-12-15, ADR-0026) Geniş model: adaylar E08yfw tarifinden yalnızca genişlikte farklı, MAC sırası, referans eşikleri ve kural A (eksik sağlamlıkta kalır, eşiğe eşit ortalama geçer), kural C, seçim (A ve C birlikte, az MAC önce), `val_emul_258` seçimi, kart paketinin belirlenimciliği, kural D uyum ölçüleri ve kararı (bilgi amaçlı etiket), TIDL sağlayıcısı yokken açık durum, kart betiğinin kuru çalıştırması / değiştirilmiş paketi reddetmesi / root ve Edge AI ortamı istemesi; repodaki sonucun olumsuz olduğu ve isteğe bağlı model klasörü eklenmediği, kuru çalıştırma kaydının ham betik çıktısı olduğu. Eğitim, TIDL, kart ya da ağ gerektirmez; test bölmesini okumaz |
| `tests/test_int8_calib_grid.py` | (2026-12-15, ADR-0028) Geniş model INT8 kalibrasyon ızgarası: sabit 6 hücre ve iki aday, G0 = ADR-0026 ayarı, G1–G5'in ortak kalibrasyonu, karma 16 bit adlarının TIDL katman çıktıları olması; S2'nin S1 ile ayrık, sınıf dengeli ve belirlenimci olması; macro F1; seçim kuralı (en az 16 bit katman, sonra uyum, sonra ızgara sırası; tam devretme şartı; aday sırası ve olumsuz sonuç), n=258'de eşik sınırı; derleme/emülasyon devretme denetimi (boş ve kısmi durumlar dahil); `select` / `confirm` CLI'ı; `run_on_host.sh`'ın emülasyon argümanlarını geçirmesi, varsayılanlarının değişmemesi ve koşu zamanlarını yazması; yerel ADR-0026 verisi varsa kalibrasyon tarifinin ADR-0026 dosyasını bayt bayt yeniden üretmesi (yoksa atlanır). TIDL, kart ya da ağ gerektirmez; test bölmesini okumaz |
| `tests/test_learn_monitor_lomo.py` | (2026-12-18, ADR-0035) Öğren ve izle LOMO analizinin yardımcıları: kat uçuşları (eşli sağlam, arızalı, kontrol; test uçuşu yok), 3 sınıflı karışıklık matrisinden dengeli tespit (darbe tahmini "normal dışı" sayılır, darbe satırı dışarıda), eşikte tespit / yanlış alarm (katı büyüktür), ön kayıtlı karar kuralı ve uçuş kimliği niteleyicisi. Veri gerektirmez |
| `tests/test_chain_v2.py` | (2026-12-15, ADR-0027) Sensör zinciri v2: simülatörde v2 (kaynaşık yol + hızlı boşaltma) = v1 (dinlenme 3 tohum, ana makine gecikmesi ve duraklamalar, okuma hatası / yarım çerçeve / hiza kayması, doyan ve ölü çerçeveler, yavaş yonga, öz-test kare dalgası, boşaltma aralığı ve olay günlüğü); `push_burst` = `push` döngüsü; boşaltma başına 2 `ioctl` ve saniyede bir sıcaklık; spidev çoklu aktarım iletisi; varsayılanlar (`dlpf`, v1) ve `dlpf` yollarının değişmemesi; CLI ayarları; ön koşu seçim kuralı, eksik ızgaranın kaydı, ADR-0023 kural 2'yi kullanan karar; kart betiğinin kullanım denetimi; profil betiğinin commit ve `src/` özetini yazması. Kart ölçümü değildir |
| `tests/test_provenance_env.py` | (2026-12-15) `.git` olmayan eğitim konteynerinde commit kökeni: `TINY_AERO_GIT_COMMIT` yalnızca git yokken ve yalnızca hash biçimindeyse kullanılır; git varsa git kazanır |
| `tests/test_stimulus_faults.py` | (2026-12-15, ADR-0029) Canlı sensör arızası enjeksiyonu, simüle ICM-20948 + gerçek sürücü (`SimClock`): arıza komutları yalnızca `inject-*` koşusunda; CLI ve kontrol betiği arıza türlerini kabul eder; enjekte her örnek simülasyon olarak etiketli; donma son gerçek örneği tekrarlar, kesinti önce tamponu sıfırlar sonra `timestamp_gap` üretir, doyma ivme z'yi tam ölçek koduna kırpar, jiroskop sapması x ekseninde rampa; `on <arıza>` türü geçersiz kılar; enjeksiyonsuz varsayılan canlı kayıtlar değişmez; kısaltılmış çizelgede kapı geçer, eksik arıza / etiket / dinlenme alarmında kalır; ön kayıtlı çizelge ve parametreler; kesinti için gerçek etkinleşme anının kaydı (bilgi amaçlı); kart betiği ortam denetimi geçmezse canlı koşuyu başlatmaz. Kart ölçümü değildir |
| `tests/test_consistency.py` | (2026-12-15, ADR-0030) Dinlenme tutarlılık izleyicisi, yalnızca sentetik pencereler: temiz dinlenmede bayrak yok ve taban öğrenilir; ölçek / jiroskop basamağı / takılı kanal enjeksiyonları 3 pencere içinde; dönüşsüz eğim `ivme_tutarsiz`, gerçek dönüş değil; dinlenme dışı pencereler yok sayılır ve aralığı sıfırlar; bayrağın kapanması; bias ↔ sıcaklık etiketleri; ön kayıtlı yapılandırma; `Monitor` varsayılanında izleyici yok; `run_stream` kalıp sıcaklığını geçirir, son geçerli sıcaklığı korur; değerlendirme hattı sentetik parçalarda; kart betiğinin sözdizimi ve zaman sınırı. Kayıtlı veri okumaz |
| `tests/test_rt_load.py` | (2026-12-16, ADR-0031) Yük altında gerçek zamanlılık: çekirdek listesi ayrıştırma; `live` bayraklarının varsayılanda kapalı olması ve yalnızca `live`'a eklenmesi; `sched_*` desteklenmiyorsa, izin yoksa ya da çekirdek geçersizse koşunun durmadan nedenini kaydetmesi; başarıda uygulanan ayarların kaydı ve o anda çalışan iş parçacıklarına uygulanması (çağıran hariç; ana iş parçacığında hata olursa diğerlerine dokunulmaması); öncelik > 50 uyarısı; kaynak örnekleyici alanları; **bayrak yokken özet anahtarlarının değişmemesi** (`RuntimeStats` ve `run_stream`), yeni anahtarların yalnızca izleme açıkken eklenmesi; tüm e2e değerleri negatifken (örnek zaman damgaları saatin ilerisinde, O1 2026-12-16 `yuk_cpu_varsayilan`) `e2e_max_ms`'in başlangıç değeri 0,00 değil ölçülen en büyük değer olması ve negatiflerin `e2e_negative` olarak sayılması (`RuntimeStats` ve `run_stream`); simüle IMU ile `live` kuru çalıştırması (`rt_settings` kaydı; varsayılanda RT kaydı yok); `cpu_load.py` başlatma / SIGTERM ile durma / süre dolunca durma / hatalı argüman; puanlayıcı (`rt_load_score.py`) sentetik günlüklerle GEÇTİ, R1–R4 kalma durumları, büyük p99'da göreli R4 payı, `yuk_*_varsayilan`'ın yalnızca bilgi olması, geçersiz ya da eksik hücrede EKSİK, ayarın her iş parçacığına ulaşması şartı, eksik sayıların KALDI değil EKSİK sayılması, simülasyonun asla kart sonucu sayılmaması, kısaltılmış provanın geçerli karar vermemesi, `.gz` okuma; betiklerin sözdizimi ve `--help`'i, yeniden başlatma / paket kurma / sistem ayarı değiştirme içermemesi, kartta root istemesi; `board_pending.sh` (taklit adımlarla: hepsini çalıştırma, kalan adıma rağmen devam, bitiş işareti, `chain_v2` (ADR-0027) adımının varsayılan olarak atlanması ve kart koşusunda `--include-chain-v2`'nin reddedilmesi (yalnızca `--dry-run` ile kabul), varsayılan üç adımın bayraksız başlaması, durdurma sinyalinin çalışan adıma hemen iletilmesi, ikinci koşuyu reddetme) ve `wait_board_done.sh` (taklit ssh ile: başarı / kalma, zaman aşımı, işaretsiz kaybolan süreç, hedef şartı). Kart, root ya da ağ gerektirmez; test kümesini okumaz; kart ölçümü değildir |
| `tests/test_sonuc_karsilastir.py` | (2026-12-16, ADR-0032) Sonuç karşılaştırıcı, yalnız commit'li dosyaların geçici kopyalarıyla: 2026-12-11 resmî ve r2 koşusu → AYNI; ARM64 CPU çıktısı → BEKLENEN SAPMA (CPU yedeği) ve TIDL'e karşı tam 8 sınır dosyası; değiştirilmiş satır + aynı `sonuc.json` → FARKLI (K2 tutarsız); tutarlı değişiklik sınır dışı dosyada → FARKLI; sınır dosyası CPU cevabına çevrilmiş ya da yalnız güven değişmiş → BEKLENEN SAPMA (TIDL, küçük); değişmiş `gercek` → FARKLI (test seti); 1 baytı değişmiş TIDL dosyası → FARKLI (artefakt, tabloda adıyla), CPU koşusunda ise karara girmemesi; değişmiş ONNX'in CPU koşusunda da FARKLI vermesi; eksik `sonuc_meta.json`, değişmiş referans özeti, bozuk başlık, eksik satır, tanınmayan arka uç, sonlu olmayan güven (`nan`, `inf`) → EKSİK; beklenmeyen bir hata (ör. okunamayan model dosyası) iz dökümü ve çıkış 1 yerine EKSİK, çıkış 3; `$CIKTI_DIZINI` ve en yeni `sonuclar/*/0rce/cikti` seçimi, en yeni koşuda çıktı yoksa eskisine geçilmemesi; JSON'da mutlak yol / ev dizini olmaması; sabitlerin manifest, `FROZEN_ONNX_SHA` ve ADR ile aynılığı; F1'in `metrics.py` ile aynılığı; yalnız standart kütüphane içe aktarımı; alt süreç olarak çıkış kodu. Test kümesini okumaz, çıkarım yapmaz |
| `tests/test_severity_lomo3.py` | (2026-12-16, ADR-0033) Şiddet LOMO: kontrol noktası yolu tohuma göre çözülür (tohum 1 → `lomo_runs`, tohum 2–3 → `lomo_runs_adr0022`; eski hata tohum 2–3'ü tohum 1 klasöründe arayıp sessizce atlıyordu); eksik kontrol noktası tüm eksikleri listeleyen hata verir ve veri yüklenmeden önce durur; tohum 1 paritesi BİREBİR / TOLERANS_ICINDE / TUTMADI (F1 farkı, `k` farkı, `n` farkı, eksik kat); üç tohum özeti (kat ortalaması ± SS, aralık, şansa yakınlık, tohum ortancaları, birincil M) ve K1 / K2 / K3 sınırları; commit'li referansın yalnızca tohum 1 içerdiği. Sahte klasörlerle; model ya da test verisi yüklemez |
| `tests/test_fifo_default.py` | (2026-12-18, ADR-0034) FIFO varsayılan okuma kipi; kart kabul protokolü KALDI olduğu için (2026-12-18) varsayılan geri alındı: CLI / servis varsayılanı `poll`, öncelik bayrak > `TINY_AERO_IMU_READ_MODE` > `poll`, `fifo` seçilebilir; yazılım zincirleri her zaman FIFO; `evaluate`'in okuma kipi seçeneği yok (jüri yolu); kuru çalıştırma `live` günlüğünün `identity` kaydında `imu_read_mode` / `sensor_chain`; `scripts/fifo_default_score.py` A (ADR-0029 kararı, FIFO geçerliliği) ve B (D1 hata, D2 geçersiz ≤ %0,5 sınırı dahil, D3 anomali / cihaz anomalisi) kuralları, EKSİK durumları (poll, taban yok, özet yok, kısa süre, simüle kaynak), KALDI'nın EKSİK'e üstünlüğü, `--allow-sim` / `--rest-s` ve çıkış kodları; ön kayıt sabitlerinin ADR metniyle eşleşmesi; kart betiğinin `--plan` süre tahmini, kuru olmayan koşuda `--rest-s` / `--skip-sensor-fault` reddi ve okuma kipini zorlamaması; `board_sensor_fault_check.sh`'ın okuma kipini kaydetmesi. İnceleme düzeltmeleri (2026-12-18): kesik gzip günlüğü ve nesne olmayan satır / `karar.json` çökme değil EKSİK ya da okunamaz satır; puanlayıcının her çökmesi çıkış 2 (asla 1 = KALDI); kart betiğinin `verdict` adımı 0/1/3 kodunu yalnızca aynı kararı taşıyan `karar.json` ile kabul etmesi; gerçek sensörlü ama A'sı eksik koşunun "SİMÜLASYON" diye etiketlenmemesi; D1'de hata türü ve `SensorError` raporu, öğrenme adımı `SensorError` raporu |

## 3. Ek doğrulamalar (pytest dışı)

| Doğrulama | Komut / dosya | Ne kanıtlar | Ne kanıtlamaz |
|---|---|---|---|
| Uzun süreli akış | `python -m tiny_aero synth --mode <mod> --seconds 1200 --backend cpu` (ARM64 konteyner) → `benchmarks/dogrulama_2026-12-09/uzun_sureli_akis_arm64.json` | 450.000 örnekte sabit bellek, kuyruk taşması / sıra dışı örnek / pencere sıfırlaması yok | Kart üstü davranış, sıcaklık |
| ARM64 konteyner | `scripts/arm64/run_arm64_validation.sh <cikti> -- python3 scripts/arm64/smoke_test.py /models/model.onnx --json /out/sonuc.json` | Ubuntu 22.04 + Python 3.10 + apt numpy 1.21.5 + onnxruntime 1.15.1 (aarch64) ile içe aktarma ve çıkarım; TIDL yokken `tidl` ve bayraksız `auto`'nun hata vermesi; `auto + fallback`'in CPU'ya geçişi | O1 hızı, C7x, TIDL; gecikme değerleri kart sonucu değildir |
| Ağsız mod | Aynı betik `--cap-sys-admin` ile `unshare --net ...` | `degerlendir.sh`'ın ağ olmadan çalışabilmesi | — |
| TIDL derleme | `training/tidl/run_on_host.sh` → `compile_report.json` | Alt graf sayısı, devredilen düğümler | Kart üstü doğruluk ve hız |
| TIDL emülasyonu | `training/tidl/emulate_compare.py` → `emulate_report.json` | INT8/16 nicemleme farkı, argmax uyumu (x86 emülasyon) | C7x gecikmesi |
| Şablon uyumu | `python3 olcum/kontrol.py --takim 0rce` | Klasör yapısı, lisans, gizli bilgi taraması | Çalışma zamanı |
| **Gerçek O1 oturumu** (2026-12-11, uzaktan erişim kartı) | `scripts/remote_session.sh` / `scripts/board_day.sh` → [`benchmarks/o1_2026-12-11/`](../benchmarks/o1_2026-12-11/README.md) | Resmî `calistir.py` TIDL ile `basarili`; gerçek `TIDLExecutionProvider` oturumu (14/14 düğüm); ICM-20948 375,0 Hz; öz-test tepkisi; demo provası; servis + MAVLink 60 s; 15 dk TIDL dayanıklılık (RSS sabit, yanlış alarm 0, %2,4 zaman boşluğu) | Fiziksel titreşim/darbe, gerçek İHA, 15 dakikadan uzun sıcaklık davranışı |
| **İkinci gerçek O1 oturumu** (2026-12-14, uzaktan erişim kartı) | `main`'in temiz klonu → [`benchmarks/o1_2026-12-14/`](../benchmarks/o1_2026-12-14/OZET.md) | Resmî `calistir.py` `basarili`, `commit_disi_degisiklik: false`; FIFO kipi 240 s TIDL testinde geçersiz pencere 0; demo videosu çekimi (çekim günlüğü) | 15 dakikalık FIFO testi, fiziksel titreşim/darbe |

## 4. Test edilmeyenler

- **Gerçek donanımda kısmen:** pytest O1 üzerinde çalıştırılmadı; kart doğrulaması yukarıdaki O1 oturumu
  ölçümleriyle yapıldı. Kartta doğrulanmayanlar: DLPF'nin titreşim altındaki etkisi (kart hareketsizdi), eksen
  yönünün hareketle doğrulanması, donanım FIFO'lu okumanın 15 dakikalık testi (FIFO kipi 2026-12-14'te yalnız
  240 s denendi: geçersiz pencere 0; yoklamalı okuma 15 dakikada pencerelerin %2,4'ünü geçersiz kıldı,
  [`LIMITATIONS.md`](LIMITATIONS.md) md. 28). Yazılım sensör zinciri (ADR-0023) ve TIDL ölçekleme sondaları
  (ADR-0025) birim testlerde simüle çip, öykünme ve x86 TIDL imajında sınandı; kart denetimleri
  (`scripts/board_chain_check.sh`, `scripts/tidl_scaling_session.sh`) 2026-12-15'te O1'de birer kez çalıştı
  (`benchmarks/o1_2026-12-15/`; zincir kural 2'yi geçmedi, ölçekleme 12/12 sonda ölçüldü). EWMA / CUSUM kipleri
  (ADR-0024) kartta çalıştırılmadı. Geniş model kart betiği (ADR-0026, `scripts/board_wide_model_check.sh`) ve
  ARM64 konteynerde kuru çalıştırıldı, kartta çalıştırılmadı. Sensör zinciri v2 kart denetimi (ADR-0027,
  `scripts/board_chain_v2_check.sh`) 2026-12-16'da O1'de bir kez çalıştı (geçmedi; `benchmarks/o1_2026-12-16/`).
  Sensör arızası enjeksiyonu (ADR-0029, `scripts/board_sensor_fault_check.sh`)
  ve tutarlılık izleyicisi (ADR-0030, `scripts/board_consistency_check.sh`) de yalnızca kart dışında koşuldu
  (benzetici ve ARM64 kuru çalıştırma; ADR-0029'un ARM64 kuru çalıştırması ön kayıtlı kapıdan kaldı; 2026-12-16 kart
  oturumunda süre nedeniyle atlandı). Yük altında gerçek zamanlılık matrisi (ADR-0031,
  `scripts/board_rt_load_check.sh`) 2026-12-16'da O1'de bir kez koşuldu (karar EKSİK); daha önce ARM64 Ubuntu 22.04
  konteynerinde (simüle IMU, O1 değil) kuru çalıştırmada sabitleme ve `SCHED_FIFO` Linux'ta uygulandı ve CPU
  hücreleri geçerliydi, TIDL hücreleri kart dışında koşamadığı için kuru karar beklendiği gibi EKSİK'ti (SİMÜLASYON;
  gecikme sayıları kart sonucu değildir). Bekleyen kart denetimlerini sırayla çalıştıran `scripts/board_pending.sh`
  2026-12-16'da kartta bir kez çalıştı (iki adım atlandı); bilgisayar tarafı `scripts/wait_board_done.sh` yalnızca
  taklit ssh ile sınandı.
- Birim testlerinde gerçek `TIDLExecutionProvider` yoktur (yalnızca sağlayıcının yokluğu ve sahte artefaktlar
  denenir); gerçek oturum yalnızca O1 oturumunda çalıştı.
- 15 dakikadan uzun canlı çalışmada bellek ve sıcaklık davranışı (15 dakikada RSS sabit 59,8 MB, çıkarım süresinde kayma yok).
- Masadaki gerçek titreşim/darbe kaynaklarına model tepkisi ([`DEMO_GUIDE.md`](DEMO_GUIDE.md) §4). Sentetik
  vekillerde seçilen model durağan kartı titreşim sayar (NORMAL boşta kapısından gelir) ve 30 Hz / 2 m/s² sinüsü
  darbe sayar ([`LIMITATIONS.md`](LIMITATIONS.md) md. 3).
- `learn` + `live --baseline` akışının gerçek bir fanda davranışı (öğrenmenin boşta kapısını geçmesi, bantlı
  kanatta `DEVICE_ANOMALY`); yalnızca sentetik masa senaryosu ve UAV-FD uçuşlarıyla doğrulandı
  ([`EXPERIMENTS.md`](EXPERIMENTS.md)).
