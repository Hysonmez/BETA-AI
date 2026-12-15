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

## Sonuç (2026-12-15): kural geçmedi, varsayılan değişmedi, test çalıştırılmadı

Kaynaklar: `benchmarks/dogrulama_2026-12-16/alarm_kanit_oof.json` (md. 3–5) ve `ogren_izle_cusum.json` (md. 6).
İkisinde de `test_flights_used: false` ve `adr_preregistration_commit: ed22045…` var. Test uçuşlarına ve
`test-seti/`'ne erişilmedi.

### Denetimler (md. 7)

- **Çalışma zamanı paritesi:** 38 EWMA / CUSUM adayı × 75 akış (5 kat × 3 tohum × 5 akış) = 2850 akış koşusu,
  2.091.558 pencere. Çalışma zamanı `EventStateMachine` bayrakları `flags_ewma` / `flags_cusum` ile **birebir
  aynı** (uyuşmayan akış 0). Öğren-izle CUSUM'u: 72 akış koşusunda çalışma zamanı `DeviceAnomalyMonitor` ile
  `baseline_threshold.cusum` birebir aynı.
- **Tohum 1 yeniden üretimi:** 58 adayın tohum 1 değerleri ADR-0020'nin commit edilmiş `alarm_oof_secim.json`
  dosyasıyla birebir aynı.

### OOF seçimi, 3 tohum (md. 3–4)

- Havuzlanmış sağlam akış 10,31 dk (tohum başına 3,44 dk; aynı uçuşlar üç tohumda tekrar kullanıldı). Bütçe
  ⌊10,31 / 10⌋ = **1 bölüm**.
- **58 adaydan hiçbiri üç kısıtı birlikte sağlamadı.** Bütçeye yalnızca CUSUM κ = 2, h ∈ {16, 24} uydu (1 bölüm),
  ama bunlar 30 başlangıçtan yalnızca 21'ini tespit etti. 30/30 tespit eden 6 adayın en azı 18 bölüm verdi. Arızalı
  ANOMALY oranı ≥ 0,85 şartını yalnızca c = −1'li beş EWMA adayı sağladı.
- Ön kayıt gereği: **kural geçmedi, varsayılan (6, 3) kaldı, olay düzeyi test çalıştırılmadı.**

**"Tespit" sütununu okurken:** ADR-0015 tanımında, eklenme anından hemen önceki pencerede alarm zaten etkinse (yani
eklenmiş akışın sağlam bölümünde bir yanlış alarm sürüyorsa) başlangıç **0 s gecikmeyle tespit edilmiş** sayılır;
o yanlış alarm, yanlış alarm sayısına da girmez. Ön kayıtlı seçim bu tanımla yapıldı ve değişmedi. İnceleme sonrası
rapora iki sütun eklendi (Plandan sapmalar, md. a): "önceden etkin" (bu şekilde sayılan başlangıçlar) ve "yeni
alarm" (eklenmeden sonra 10 s içinde **yeni** bir alarmın başladığı başlangıçlar), ayrıca yalnızca yeni alarmların
ortanca gecikmesi. Aşağıdaki tablodaki 30/30'ların neredeyse yarısı (14) önceden etkin alarmdır.

| Kural (havuzlanmış, 3 tohum) | Yanlış alarm (bölüm, %95) | Saatte (%95) | Tohum başına | Tespit (ADR-0015) | Önceden etkin / yeni alarm | Ortanca / en kötü gecikme | Ortanca gecikme, yalnız yeni alarm | Arızalı oran |
|---|---|---|---|---|---|---|---|---|
| Ardışık (6, 3), mevcut | 75 [58,99–94,01] | 436,5 [343,3–547,1] | 29 / 28 / 18 | 29/30 | 12 / 17 | 0,709 / 5,829 s | 0,779 s | 0,7048 |
| Ardışık (2, 6), ailede en iyi eşleşme | 71 [55,45–89,56] | 413,2 [322,7–521,2] | 27 / 24 / 20 | 30/30 | 14 / 16 | 0,368 / 5,573 s | 0,455 s | 0,808 |
| EWMA λ = 0,2, c = −1, ailede en iyi eşleşme | 18 [10,67–28,45] | 104,7 [62,1–165,6] | 5 / 7 / 6 | 30/30 | 14 / 16 | 0,368 / 5,659 s | 0,523 s | 0,8773 |
| EWMA λ = 0,1, c = −1 | 11 [5,49–19,68] | 64,0 [32,0–114,5] | 3 / 5 / 3 | 29/30 | 14 / 15 | 0,539 / 5,915 s | 0,693 s | 0,8763 |
| CUSUM κ = 0, h = 16, ailede en iyi eşleşme | 9 [4,12–17,08] | 52,4 [23,9–99,4] | 4 / 2 / 3 | 29/30 | 12 / 17 | 0,693 / 6,085 s | 0,797 s | 0,7899 |
| CUSUM κ = 2, h = 16 | 1 [0,03–5,57] | 5,8 [0,1–32,4] | 0 / 0 / 1 | 21/30 | 0 / 21 | 2,512 / 8,219 s | 2,512 s | 0,5519 |

- **Eşleştirilmiş karşılaştırma (yalnızca rapor):** ADR-0015 tanımıyla 30/30 tespit eden en iyi EWMA (λ = 0,2,
  c = −1), aynı tespitte ardışık ailenin en iyisinden (2, 6) yaklaşık 4 kat daha az yanlış alarm verdi (18 ↔ 71;
  aralıklar örtüşmüyor). Bu fark üç tohumda da görüldü (5–7 ↔ 20–27). **Ancak 30/30'un 14'ü önceden etkin
  alarmdır;** yeni alarmla tespit iki kuralda da 16/30'dur (tohum başına 6 / 4 / 6, ikisinde aynı), yani önceden etkin
  olmayan 16 başlangıcın hepsinde 10 s içinde yeni alarm başladı. Karşılaştırma bu ölçüyle de aynı tespitte kalır;
  ama "her arıza başlangıcında alarm verdi" diye okunmamalıdır. Yalnız yeni alarmların ortanca gecikmesi EWMA'da
  0,523 s, (2, 6)'da 0,455 s. Mevcut (6, 3) ile: 18 ↔ 75 yanlış alarm; ADR-0015 tespiti 30/30 ↔ 29/30, yeni alarmla
  16/30 ↔ 17/30.
- **Yine de bütçenin çok üstünde:** en iyi EWMA saatte ~105 yanlış alarm bölümü veriyor. Sınıflandırıcı alarmı,
  görmediği bir motorda/uçuşta tek başına güvenilir bir alarm değildir. Bunun büyük olasılıkla kuraldan çok
  sınıflandırıcının motorlar arası genellemesinden kaynaklandığını düşünüyoruz (ADR-0020 (a), ADR-0022); bu çalışma
  iki etkeni ayrıca sınamadı.
- **Tohum yayılımı:** (6, 3) için tohum başına yanlış alarm 18–29, tespit 9–10/10. EWMA λ = 0,2, c = −1 için 5–7 ve
  10/10 (önceden etkin 4–6). Tohumlar arası fark, kural aileleri arasındaki farktan küçük.
- **Gecikme uyarısı:** önceden etkin başlangıçlar 0 s sayıldığı için ADR-0015 ortanca gecikmesi iyimserdir. Bu
  yalnızca yüksek yanlış alarmlı kurallarda değil, **en iyi olarak raporlanan EWMA λ = 0,2, c = −1'de de** geçerlidir
  (tohum 2'de 10 başlangıcın 6'sı önceden etkin, ortanca 0 s; yalnız yeni alarmlarda 0,651 s). Ardışık ve oylama
  adaylarının hepsinde ve 58 adayın 44'ünde 30 başlangıcın 12–14'ü önceden etkindir; daha seyrek alarm veren 14
  adayda (EWMA λ = 0,05 c ∈ {1, 2}, λ ∈ {0,1, 0,2} c = 2; CUSUM κ = 1 h ≥ 8, κ = 2 tüm h) 0–10'dur. Karşılaştırmalar
  için tablodaki "yalnız yeni alarm" sütunları daha doğrudur.

### İsteğe bağlı parametre varsayılanları (md. 5)

Kural geçmediği için eşleştirilmiş karşılaştırmanın verdiği değerler koda yazıldı: `ewma` → λ = 0,2, c = −1;
`cusum` → κ = 0, h = 16 (`src/tiny_aero/events.py` → `DEFAULT_EWMA`, `DEFAULT_CUSUM`). Varsayılan kip
`consecutive` (6, 3) olarak kaldı. Bu sıralama ("en çok başlangıç tespit eden") ön kayıtlı ADR-0015 tespitini
kullanır; o sayım önceden etkin alarmları da içerir (yukarıda). Seçim kuralı değiştirilmedi; parametreler yalnızca
isteğe bağlı kipin hazır değerleridir, bir doğrulama iddiası taşımaz.

### Öğren-izle CUSUM'u, çok oturumlu öğrenme (md. 6)

Havuzlanmış sağlam akış 8,28 dk, bütçe 0 bölüm (6 çift).

| Kural | Yanlış alarm (bölüm) | Arızalı uçuşta alarm süresi oranı (ortalama) |
|---|---|---|
| Eşik ×1,5 (mevcut) | 0 | 0,0852 |
| Eşik ×2,0 | 0 | 0,0027 |
| CUSUM κ = 0,5, h = 2 (ADR-0020 (c2) seçimi) | 0 | 0,0235 |

- Eşik ×1,5 ve ×2,0 değerleri ADR-0020 (c2) çok oturum sonuçlarıyla birebir aynı.
- Çok oturumlu öğrenmede ×1,5 eşiği zaten bütçe içinde ve **CUSUM'dan daha duyarlı** (0,0852 ↔ 0,0235). ADR-0020
  (c2)'de tek oturumlu (bir-uçuş-dışarıda) kurguda görülen CUSUM üstünlüğü (0,2739 ↔ ×2,0'ın 0,0529'u) çok oturumlu
  kurguya **taşınmadı**. CUSUM ızgarasının geri kalanı da (κ ≥ 1'de oran 0) bunu değiştirmiyor.
- Öğren-izle CUSUM'u isteğe bağlı kaldı (`TINY_AERO_DEVICE_ALARM=cusum`); varsayılan ×1,5 ve k = 4.

### Ön kaydın zaman sırası

Bu çalışmanın komut kaydı (saatler git commit saatleriyle aynı dilimde, +03:00): ADR commit'i `ed22045` 13:29:38;
kod değişikliklerinin hepsi bundan sonra, 13:30–13:34 arasında yazıldı; kod commit'i `d8097f4` 13:35:02. İlk
`alarm_oof --protocol adr0024` çalıştırması 13:35:04'te, ilk `baseline_threshold --study adr0024` çalıştırması
13:36:00'da başladı. `ed22045`'ten önce bu iki analizin hiçbir çalıştırması (keşif amaçlı olanı da) yapılmadı; ön
kayıttan önce okunan tek sonuç, zaten görüldüğü yukarıda yazılan ADR-0020'nin commit edilmiş tohum 1 dosyasıdır.
Git geçmişi bunu tek başına kanıtlayamaz; burada komut kaydına dayanılarak yazılmıştır.

### Plandan sapmalar

Seçim protokolü (md. 3–4: ızgara, bütçe, kısıtlar, amaç, karar kuralı) değişmedi. Sonuçlar görüldükten sonra,
bağımsız bir incelemenin ardından (2026-12-15) şunlar eklendi ya da değişti:

- **(a) Raporlama ölçüleri eklendi:** `onset_already_active`, `onset_detected_new_alarm`,
  `onset_delay_median_new_alarm_s` (havuzlanmış, tohum başına, tohum yayılımı) ve `onset_note`. Bunun için
  `alarm_kanit_oof.json` commit `e08b3e8` ile yeniden üretildi: önceki tüm alanlar birebir aynı çıktı (yalnızca
  `git_commit` ve `seconds` değişti; süre 34,2 s); seçim, `rule_passed: false`, parite ve tohum 1 yeniden üretimi
  aynı. Test kullanılmadı.
- **(b) Tek seferlik test koruması sıkılaştırıldı:** `evidence-test` artık `--force` kabul etmez (önceki kodda
  `--force` sonuç dosyası varken ikinci çalıştırmaya izin veriyordu; md. 4 istisna tanımaz). Test hiç
  çalıştırılmadığı için bunun bir sonuca etkisi yok.
- **(c) Ortam değişkeninin kapsamı (md. 1–2'nin uygulanışı):** `TINY_AERO_ALARM_MODE` / `TINY_AERO_DEVICE_ALARM`
  artık yalnızca canlı giriş yollarında okunur (`runtime.run_stream`, yani `live` / `replay` / `synth` komutları, ve
  servis). Doğrudan `Monitor` kuran analiz betikleri (ör. `training/validate_monitor.py`) kabukta dışa aktarılmış bir
  değişkenden etkilenmez. Servis, yapılandırmada boş bırakılan anahtarı başlangıçta ortam değişkeninden alır ve
  doğrular; hatalı değer servis başlamadan reddedilir (önceden çalışma döngüsü içinde hata verip sürekli yeniden
  başlıyordu). `cusum:κ,h` ayrıştırması artık sonlu κ ve h > 0 şartını da denetler.
- **(d) Etiket düzeltmesi:** EWMA / CUSUM kipinde bir bölüm bitince olay etiketi sıfırlanır; düşük güvenli
  pencerelerle başlayan sonraki bir bölüm önceki bölümün sınıf etiketini taşımaz. Bayraklar (ANOMALY durumu) ve
  parite bundan etkilenmez.
- **(e) Varsayılan kural testi:** varsayılan ardışık kuralın durum dizisi, ADR-0024 öncesi koddan (`c687313`)
  üretilmiş donmuş bir başvuruyla karşılaştırılır (`tests/test_alarm_modes.py`).

### Sınırlamalar

- Analizler Mac'te çalıştı (ilk çalıştırma: OOF 39,8 s, öğren-izle 5,2 s; (a)'daki yeniden üretim 34,2 s);
  eğitim gerekmedi.
- Üç tohum aynı uçuşları kullanır: havuzlanmış 10,31 dk bağımsız 10 dakika değildir; Poisson aralıkları bu yüzden
  iyimserdir (dar).
- OOF olasılıkları LOMO modellerinden gelir, jüri modelinden değil; `unknown` eşiği ve boşta kapısı OOF'ta
  uygulanmaz (ADR-0020 ile aynı basitleştirme).
- Kartta ölçülmedi. İsteğe bağlı kart denetimi: `scripts/board_alarm_check.sh` (hareketsiz kartta üç kip; ayrıntı
  `benchmarks/dogrulama_2026-12-16/README.md`). Kart hareketsizken boşta kapısı pencereleri `idle` yapar ve
  istatistik her birinde z = −6 alır; bu denetim bu yüzden yalnızca bir tesisat / gecikme duman testidir, EWMA /
  CUSUM davranışı hakkında kanıt değildir.
