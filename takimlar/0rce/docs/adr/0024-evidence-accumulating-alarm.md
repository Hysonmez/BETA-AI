# ADR-0024: Kanıt biriktiren alarm (EWMA / CUSUM), 3 tohumlu OOF seçimi (ön kayıt)

- Durum: Kabul, **hiçbir analiz çalıştırılmadan önce yazıldı** (2026-12-15). "Karar" bölümü sonuçlar görüldükten
  sonra değiştirilmez; sapma olursa "Sonuç" bölümünde gerekçesiyle yazılır. Bu dosyanın ilk commit'i ön kayıt
  commit'idir; sonuç JSON'ları bu commit'in özetini (`adr_preregistration_commit`) taşır.
- İlgili: [ADR-0015](0015-event-level-evaluation.md) (olay düzeyi ölçüler), [ADR-0016](0016-alarm-persistence.md)
  (ardışık kural, varsayılan (6, 3)), [ADR-0017](0017-alarm-voting.md) (oylama), [ADR-0020](0020-in-domain-statistical-rigour.md)
  (c) OOF alarm seçimi ve (c2) öğren-izle eşiği, [ADR-0022](0022-lomo-classical-baseline.md) (B) LOMO tohum 2 ve 3.
- Sonuç dosyaları: `benchmarks/dogrulama_2026-12-16/` (her JSON `git_commit`, `adr_preregistration_commit` ve
  `test_flights_used` alanlarını taşır). Mevcut klasörlerdeki dosyalar değiştirilmez.

## Bağlam

ADR-0020 (c), katlar-dışı (OOF) akışlarda varsayılan ardışık kuralın (6, 3) görmediği uçuşlarda çok yanlış alarm
verdiğini gösterdi (tek tohum: 3,44 dk sağlam akışta 29 bölüm). Aynı akışlarda P(normal)'den kanıt biriktiren EWMA
daha az yanlış alarmla benzer gecikme verdi (ör. λ = 0,1, c = −1: 3 bölüm, 10/10 tespit, ortanca 0,54 s), ama
bütçe (10 dakikada en fazla 1 bölüm) içinde aday yoktu. O çalışma tek tohumla yapıldı ve EWMA / CUSUM yalnızca
analiz betiğinde vardı; çalışma zamanında yoktu.

ADR-0022 (B) LOMO tohum 2 ve 3'ü eğitti (`~/code/tiny-aero-data/lomo_runs_adr0022/`). Böylece ADR-0020 (c)'nin
ön kaydettiği **3 tohumlu** OOF seçimi yeniden eğitim gerekmeden yapılabilir.

**Seçim yanlılığı uyarısı:** ADR-0020 (c)'nin tohum 1 sonuçları görüldü. Bu yüzden ızgara, bütçe, kısıtlar ve amaç
ADR-0020 (c)'den **hiç değiştirilmeden** alınır; tohum 1'e bakılarak yeni aday ya da gevşetilmiş kural eklenmez.
Yeni bilgi tohum 2 ve 3'tür. Aynı uçuşlar üç tohumda tekrar kullanıldığı için havuzlanmış dakika bağımsız veri
değildir; bu, sonuçta sınırlama olarak yazılır.

## Genel kurallar

- **Test kullanımı (OOF ve öğren-izle analizleri): yok.** Test uçuşları (NO_FAULT5, NO_FAULT6, FAULT_M4_5,
  FAULT_M4_10) ve `test-seti/` yüklenmez (`rigour_common.assert_no_test`).
- **Olay düzeyi test geçişi en fazla bir kez** ve yalnızca aşağıdaki kural geçerse yapılır (md. 4). Geçmezse test
  çalıştırılmaz (ADR-0017'deki gibi). Her iki durum da `docs/EXPERIMENTS.md` erişim kaydına yazılır.
- **Jüri modeli değişmez.** `model/`, `test-seti/`, `degerlendir.sh` değiştirilmez; jüri değerlendirmesi pencere
  düzeyindedir ve alarm kuralından etkilenmez.
- **Yalnızca sınıflandırıcı alarmının varsayılanı değişebilir.** Öğren-izle CUSUM'u sonuç ne olursa olsun isteğe
  bağlı kalır (yayımlanan demo videosu öğren-izle eşik kuralıyla çekildi; kod videoyla tutarlı kalmalı).

## Karar (protokol, değiştirilmez)

### 1. Çalışma zamanı kuralı (`src/tiny_aero/events.py`)

- `EventConfig.alarm_mode` ∈ {`consecutive` (varsayılan), `ewma`, `cusum`}; parametreler `ewma_lambda`, `ewma_c`,
  `cusum_k`, `cusum_h`. `vote_window > 0` yalnızca `consecutive` ile birlikte kullanılabilir.
- **İstatistik:** z_t = logit(1 − P(normal)), P(normal) [1e−9, 1 − 1e−9] aralığına, z [−6, 6] aralığına kırpılır;
  `training.alarm_oof.zscore` ile aynı tanım. Çalışma zamanı ile analiz betiği **aynı işlevi** kullanır.
  - CUSUM: S_t = min(2h, max(0, S_{t−1} + z_t − κ)); S_t ≥ h olunca ANOMALY, S_t ≤ 0 olunca çıkış.
  - EWMA: E_t = λ z_t + (1 − λ) E_{t−1}, E_0 = z_0; E_t ≥ c olunca ANOMALY, E_t < c − 2 olunca çıkış.
- **Pencere türlerine göre kurallar:**
  - geçerli, boşta olmayan pencere (`unknown` dahil): istatistik z_t ile güncellenir. `unknown` (düşük güven)
    pencere de P(normal) taşır; dışarıda bırakılmaz. Böylece OOF'ta değerlendirilen kural ile çalışma zamanı kuralı
    `unknown` eşiği dışında aynıdır;
  - `idle` (kural tabanlı boşta kapısı): z = −6 (en güçlü normal kanıtı). Ardışık kipte boşta penceresi normal
    sayılır; bu, aynı kuralın karşılığıdır;
  - geçersiz pencere: istatistik güncellenmez (dondurulur). `invalid_count` geçersiz pencereyle SENSOR_INVALID'e
    girilince istatistik ve alarm sıfırlanır (model çıktısına güvenilmeyen bir aradan sonra yeniden başlanır).
- **Durumlar:** istatistik etkinse ANOMALY. Etkin değilse: anomali sınıfı pencere → SUSPECTED_ANOMALY;
  normal / `idle` → NORMAL; `unknown` → SUSPECTED_ANOMALY'deyse beklet, değilse UNKNOWN. DEGRADED ve
  SENSOR_INVALID kuralları değişmez.
- P(normal) yoksa (olasılıksız sınama girdisi) z, anomali sınıfı için +6, diğerleri için −6 alınır.
- **Seçim:** `TINY_AERO_ALARM_MODE` ortam değişkeni (`ewma`, `cusum`, `ewma:λ,c`, `cusum:κ,h`) ya da servis
  yapılandırmasında `alarm_mode` anahtarı. `cli.py` değiştirilmez (o dosya ADR-0023'ün işidir).

### 2. Öğren-izle CUSUM'u (`src/tiny_aero/baseline.py`), isteğe bağlı

- `DeviceAnomalyMonitor(rule="cusum")`: z = ln(skor / q99,5), S = max(0, S + z − κ); S ≥ h olunca bölüm başlar,
  S = 0 olunca biter. Yok sayılan pencere (geçersiz / boşta) istatistiği değiştirmez. Varsayılan κ = 0,5, h = 2
  (ADR-0020 (c2) seçimi). Varsayılan kural ×1,5 eşik ve k = 4 olarak **kalır**.
- Seçim: `TINY_AERO_DEVICE_ALARM` (`threshold` / `cusum` / `cusum:κ,h`) ya da servis yapılandırmasında
  `device_alarm`.
- Parite: çalışma zamanı bölüm başlangıçları ve etkin bayrakları, `training.baseline_threshold.cusum` ile aynı
  skor akışında birebir aynı olmalıdır (birim testi).

### 3. OOF seçimi, 3 tohum (ADR-0020 (c) protokolü, değiştirilmeden)

- **Akışlar:** her kat (M1, M2, M3, M5, M6) ve tohum (1, 2, 3) için o katın son dönem LOMO modeliyle pencere
  olasılıkları: dışarıdaki sağlam akış, dışarıdaki iki arızalı akış ve iki eklenmiş başlangıç akışı (ADR-0015
  kurgusu). Tohum 1: `lomo_runs/`, tohum 2–3: `lomo_runs_adr0022/` (`rigour_common.lomo_run_dir`).
- **Pencere kararı:** argmax; `unknown` eşiği ve boşta kapısı uygulanmaz (ADR-0020 ile aynı basitleştirme).
- **Izgara:** ADR-0020 (c) ile aynı 58 aday: ardışık 12, oylama 8, EWMA 20 (λ ∈ {0,05, 0,1, 0,2, 0,3, 0,5} ×
  c ∈ {−1, 0, 1, 2}), CUSUM 18 (κ ∈ {0, 1, 2} × h ∈ {2, 4, 8, 12, 16, 24}).
- **Bütçe:** 10 dakikada en fazla 1 bölüm; izin verilen bölüm = ⌊üç tohumun havuzlanmış sağlam dakikası / 10⌋.
- **Kısıtlar:** bütçe; havuzlanmış tüm eklenmiş başlangıçlar 10 s içinde tespit; arızalı ANOMALY oranı
  ortalaması ≥ 0,85.
- **Amaç:** kısıtları sağlayanlardan ortanca gecikmesi en küçük olan; eşitlikte en kötü gecikme, sonra aile
  sırası (ardışık < oylama < EWMA < CUSUM), sonra ızgara sırası.
- **Raporlanacaklar:** her aday için havuzlanmış ve tohum başına yanlış alarm bölümü, saatte bölüm ve Garwood
  (Poisson kesin) %95 aralığı, ortanca / en kötü gecikme, tespit oranı, arızalı ANOMALY oranı; tohumlar arası
  yayılım (en küçük / en büyük); yanlış alarm × ortanca gecikme Pareto cephesi. Tohum 1 sonucunun ADR-0020'deki
  commit edilmiş dosyayla aynı çıktığı denetlenir ve yazılır.
- **Eşleştirilmiş karşılaştırma (yalnızca rapor):** her aile için, havuzlanmış en çok başlangıcı tespit eden,
  sonra en az yanlış alarm veren, sonra ortanca gecikmesi en küçük, sonra ızgarada önce gelen aday. Bu sıralama,
  `ewma` ve `cusum` kiplerinin isteğe bağlı varsayılan parametrelerini de belirler (md. 5).

### 4. Varsayılanı değiştirme kuralı ve tek seferlik test geçişi

- **Kural geçer** ⇔ md. 3'te uygun aday vardır **ve** seçilen aday mevcut ardışık (6, 3) değildir.
- Kural geçmezse: varsayılan değişmez, **test çalıştırılmaz**; Pareto cephesi ve eşleştirilmiş karşılaştırma
  raporlanır.
- Kural geçerse: seçilen kural, dondurulmuş jüri modeli ve tam çalışma zamanı `Monitor` ile (CPU, `unknown` eşiği
  ve boşta kapısı açık) ADR-0015 protokolüyle test uçuşlarında **bir kez** çalıştırılır
  (`python -m training.alarm_persistence evidence-test`; sonuç dosyası varsa ya da kural geçmemişse reddeder).
  Bu, ADR-0015 ve ADR-0016'dan sonraki olay düzeyi test bakışıdır.
  - **Doğrulama ölçütü (önceden sabit):** test sağlam uçuşlarında yanlış alarm bölümü ≤ 3 (ADR-0016'nın (6, 3)
    test değeri) **ve** eklenmiş başlangıçlar 4/4, her biri 10 s içinde.
  - Ölçüt sağlanırsa seçilen kural `EventConfig` varsayılanı olur. Sağlanmazsa varsayılan (6, 3) kalır, yeni kural
    isteğe bağlı kalır. Sonuç her durumda raporlanır; test sonucuna bakılarak başka aday denenmez.

### 5. İsteğe bağlı parametre varsayılanları

- `ewma` / `cusum` kipleri parametresiz seçilirse: md. 4'te seçilen aday o ailedense onun parametreleri; değilse
  md. 3'teki eşleştirilmiş karşılaştırmanın o aile için verdiği parametreler. Bu değerler çalıştırmadan sonra koda
  yazılır ve "Sonuç" bölümünde belirtilir.

### 6. Öğren-izle CUSUM'u, çok oturumlu öğrenme (yalnızca rapor)

- ADR-0020 (c2) çok oturum kurgusu, değiştirilmeden: NO_FAULT1–4'ten sırasız çiftler (6), iki uçuşun ilk 20'şer
  s'si birlikte öğrenilir; kalan iki sağlam uçuşta yanlış alarm, test dışı 10 arızalı uçuşta alarm süresi oranı.
- Karşılaştırılan kurallar: eşik ×1,5 (mevcut), ×2,0 ve CUSUM κ = 0,5, h = 2 (ADR-0020 (c2) seçimi). Bilgi için
  ADR-0020 (c2) CUSUM ızgarasının tamamı (κ ∈ {0,5, 1, 1,5} × h ∈ {2, 5, 10, 20}) da aynı kurguda yazılır.
- Bütçe: ⌊havuzlanmış sağlam dakika / 10⌋. Sonuç ne olursa olsun çalışma zamanı varsayılanı değişmez.

### 7. Kabul

- Çalışma zamanı EWMA / CUSUM bayrakları, aynı olasılık akışlarında `alarm_oof.flags_ewma` / `flags_cusum` ile
  birebir aynıdır (birim testi; ayrıca gerçek bir OOF akışında denetlenir ve JSON'a yazılır).
- Varsayılan kipin davranışı, md. 4'teki kural aksini söylemedikçe değişmez (mevcut testler geçer).
- Tam test takımı, pano ve MAVLink testleri geçer; `scripts/quality_gate.sh` ve `olcum/kontrol.py` hatasızdır.

## Sonuç

(Çalıştırmadan sonra doldurulacak.)
