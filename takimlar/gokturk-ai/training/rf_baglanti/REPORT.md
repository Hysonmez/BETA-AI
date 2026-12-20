# Gemstone — Sanal RF kanalı ve bağlantı sağlığı modeli (ilk uçtan uca sürüm)

## Çalıştırma

```bash
pip install numpy pandas scikit-learn matplotlib joblib skl2onnx onnxruntime
python run_all.py                     # her şeyi baştan üretir (~35 s)
# ya da adım adım:
python step1_simulate.py              # senaryo -> referans + alıcı kaydı -> dataset
python step2_train_eval.py            # eşik / RF / MLP, seçim, test metrikleri, grafik
python step3_export.py                # o1_export/ paketini üretir
cd o1_export && python infer_example.py
```

Tüm parametreler `rfsim/config.py` içinde. Ortam: Python 3, scikit-learn 1.9.1, numpy 2.5.3.

---

## Dosya yapısı

| Dosya | İş |
|---|---|
| `rfsim/config.py` | Simülasyon, öznitelik ve etiket parametreleri |
| `rfsim/channel_sim.py` | Paket seviyesinde kanal, 6 senaryo, referans ve alıcı kaydı |
| `rfsim/features.py` | Akışkan öznitelik çıkarıcı (eğitimde ve O1'de aynı kod) |
| `rfsim/dataset.py` | Karar anı başına öznitelik + referanstan etiket |
| `rfsim/threshold.py` | Sabit eşik yöntemi + doğrulamada ızgara araması |
| `rfsim/evaluation.py` | Karışıklık matrisi, olay bazlı metrikler |
| `data/` | `reference_log`, `receiver_log`, `runs_meta`, `dataset` |
| `results/` | Metrik tabloları, ayrım, zaman ekseni grafiği |
| `o1_export/` | O1 teslim paketi |

---

## Varsayımlar (GEÇİCİ, yapılandırılabilir)

- Telemetri 10 Hz (paket periyodu 0.1 s), koşu 60 s.
- Karar periyodu 0.5 s. Paket gelmese de karar verilir. İlk karar 5. saniyede.
- Pencere 5 s, kısa pencere 1 s.
- **Saat:** Her paket gönderici saatinde üretim zaman damgası `tx_ts` taşır. Alıcı ve verici GNSS/PTP ile birkaç ms içinde senkron varsayıldı. Simülasyonda her koşuya N(0, 2 ms) ofset eklendi.
- **Görev güncelliği:** taze = gecikme ≤ 0.2 s, kullanılabilir = gecikme ≤ 0.5 s, etiket ufku H = 1 s.

---

## Senaryolar (her biri 40 bağımsız koşu, farklı tohum ve parametre)

| Senaryo | Parametreler (her koşuda rastgele) |
|---|---|
| normal | taban gecikme 20–80 ms, üstel jitter ort. 3–15 ms, kayıp %0–1 |
| gecikme_artisi | 10–25 s'de başlayan, 15–30 s süren +0.15–0.6 s rampa |
| tekil_kayip | bağımsız kayıp %3–25 |
| ardisik_kayip | Gilbert-Elliott: p(iyi→kötü) 0.01–0.04, p(kötü→iyi) 0.10–0.35, kötüde kayıp %70–100 |
| tam_kesinti | 15–40 s'de başlar, koşu sonuna kadar sürer |
| kesinti_toparlanma | 10–35 s'de başlar, 3–15 s sürer; sonrasında üstel sönen ek gecikme (0.05–0.3 s) ve ek kayıp (%5–30), τ = 1–4 s |

Toplam: 240 koşu, 144 000 paket (22 292 kayıp), 26 640 karar örneği.

---

## Veri şeması

- **reference_log:** `run_id, scenario, seq, tx_time_s, delivered, rx_time_s, true_latency_s, in_outage`. Kayıp paketler de bu kayıtta görünür.
- **receiver_log:** `run_id, seq, tx_ts_s, rx_time_s`. Yalnızca alınan paketler. `rx_time_s` alıcı saatindedir.
- **runs_meta:** `run_id, scenario, seed, clock_offset_s, outage_start_s, outage_end_s, params`
- **dataset:** `run_id, t_decision_s`, 9 öznitelik, `label`. `_` ile başlayan sütunlar yalnızca değerlendirme içindir ve modele girmez.

---

## Öznitelikler (sıra = model girdisi sırası)

| # | Ad | Birim | Dayandığı alıcı bilgisi | Senkron? |
|---|---|---|---|---|
| 0 | aoi_s | s | t_now − max(tx_ts) — son geçerli paketin yaşı | **Evet** |
| 1 | since_last_rx_s | s | t_now − son rx_time | Hayır |
| 2 | loss_rate_w | oran | 1 − (5 s'de alınan paket) / (5 s / periyot) | Hayır (nominal periyot bilinir) |
| 3 | loss_rate_short | oran | aynısı, 1 s | Hayır |
| 4 | lat_mean_w_s | s | ort(rx_time − tx_ts), 5 s; paket yoksa 2.0 | **Evet** |
| 5 | lat_p95_w_s | s | %95 yüzdelik, 5 s; paket yoksa 2.0 | **Evet** |
| 6 | lat_mean_short_s | s | ortalama gecikme, 1 s; paket yoksa 2.0 | **Evet** |
| 7 | jitter_w_s | s | ardışık gecikme farkı mutlak ort.; <2 paket ise 0.5 | Hayır (fark ofseti götürür) |
| 8 | max_seq_gap_w | paket | penceredeki en büyük seq boşluğu; <2 paket ise beklenen sayı | Hayır |

AoI ve son-alım süresi 30 s'de kırpılır. Tam kesintide AoI karar periyodunda büyümeye devam eder (grafikteki alt panel).

---

## Etiket tanımı (referans kaydından, eşik yönteminden bağımsız)

(t − 1 s, t] aralığında **üretilen** paketlerin nihai akıbetine bakılır. Bu, alıcının göremediği kayıp paketleri ve henüz gelmemiş paketleri de kapsar.

- **kullanilamaz (2):** gerçek kesinti aktif, ya da kullanılabilir (≤0.5 s) teslim oranı < %50
- **saglikli (0):** taze (≤0.2 s) teslim oranı ≥ %90
- **bozulmus (1):** diğer durumlar

Model girdisine şunlar girmez: senaryo, kesinti zamanları, saat ofseti, gerçek gecikme, gelecek örnekler.

---

## Eğitim düzeni

- **Ayrım:** koşu bazlı, senaryoya göre tabakalı 60/20/20. Sonuç: 144 / 48 / 48 koşu. Kodda bir koşunun tek kümede kaldığı assert ile doğrulanıyor.
- **Sabit eşik:** AoI, kayıp oranı ve gecikmeden kurulu kural. 6 eşik doğrulama kümesinde ızgara aramayla seçildi (macro-F1). Seçilen eşikler: AoI > 0.2 s → bozulmuş, AoI > 0.5 s → kullanılamaz; kayıp > %15 → bozulmuş, kısa pencere kaybı > %60 → kullanılamaz; p95 gecikme > 0.3 s → bozulmuş, kısa pencere ort. gecikme > 0.5 s → kullanılamaz.
- **Random Forest:** 300 ağaç. Derinlik, yaprak ve sınıf ağırlığı doğrulamada seçildi (seçilen: sınırsız derinlik, leaf=1).
- **MLP:** StandardScaler + MLP. Scaler pipeline içinde, yalnızca eğitim verisine uydu. Seçilen: (64, 32), alpha = 1e-3, early stopping.
- **Model seçimi (yalnızca doğrulama):** sözlük sırasıyla kaçırılan kesinti → yanlış alarm oranı → medyan algılama süresi → macro-F1. Test kümesi yalnızca son raporda kullanıldı.

---

## Metrik tanımları

- **Olay:** referans kaydındaki her gerçek kesinti aralığı.
- **Algılama:** [başlangıç, bitiş + 0.5 s] içindeki ilk "kullanılamaz" kararı.
- **Algılama süresi:** gerçek kesinti başlangıcından o karara kadar geçen süre.
- **Kaçırılan kesinti:** bu aralıkta hiç "kullanılamaz" kararı olmaması.
- **Yanlış alarm oranı:** (gerçek = sağlıklı iken "kullanılamaz" kararı) / (gerçek = sağlıklı olan karar sayısı). Ayrıca saat başına yanlış alarm ve sağlıklıyken herhangi bir alarm (bozulmuş veya kullanılamaz) oranı verildi.

---

## Sonuçlar — TEST (48 koşu, 16 kesinti olayı)

| Model | macro-F1 | Kaçırılan | Medyan algılama | p95 / maks algılama | Yanlış alarm (sağlıklı→kullanılamaz) | Sağlıklıyken herhangi alarm |
|---|---|---|---|---|---|---|
| Sabit eşik | 0.883 | 0 / 16 | 0.86 s | 0.95 / 0.98 s | 0 / 3722 | %7.1 |
| **Random Forest** | **0.971** | 0 / 16 | **0.65 s** | 0.95 / 0.98 s | 0 / 3722 | **%0.9** |
| MLP | 0.964 | 0 / 16 | 0.89 s | 1.03 / 1.09 s | 0 / 3722 | %1.6 |

Doğrulamada da sıralama aynıydı: hepsinde 0 kaçırma ve 0 yanlış alarm. RF medyan algılama süresinde önde (0.67 s; eşik 0.77 s, MLP 0.81 s).

**Test karışıklık matrisleri** (satır = gerçek, sütun = tahmin; sağlıklı / bozulmuş / kullanılamaz):

```
Sabit eşik            Random Forest         MLP
[3457  265    0]      [3687   35    0]      [3661   61    0]
[ 211  686    4]      [  39  851   11]      [  43  850    8]
[   7   16  682]      [   5   15  685]      [   5   18  682]
```

**Senaryo bazlı test doğruluğu:**

| Senaryo | Eşik | RF | MLP |
|---|---|---|---|
| ardisik_kayip | 0.818 | 0.963 | 0.971 |
| tekil_kayip | 0.733 | 0.953 | 0.953 |
| gecikme_artisi | 0.953 | 0.986 | 0.974 |
| kesinti_toparlanma | 0.939 | 0.986 | 0.961 |
| tam_kesinti | 0.991 | 0.993 | 0.990 |
| normal | 1.000 | 1.000 | 1.000 |

Zaman ekseni grafiği: `results/timeline_outage_recovery.png` (test koşusu `kesinti_toparlanma_014`).

---

## Seçim gerekçesi: Random Forest

1. Üç yöntem de kesinti kaçırmıyor ve sağlıklı bağlantıda "kullanılamaz" alarmı vermiyor. Bu iki ölçüt bu veri setinde ayırt edici değil.
2. **Algılama süresi:** RF'nin medyanı eşikten ~0.2 s, MLP'den ~0.24 s daha kısa. 0.5 s karar periyodu ve paketin normal yaşı yüzünden alt sınır pratikte ~0.5 s. RF bu sınıra en yakın olan.
3. **Bozulmuş sınıfı:** Eşik yöntemi sağlıklı kararların %7.1'inde gereksiz "bozulmuş" uyarısı veriyor ve tekil/ardışık kayıpta zayıf kalıyor. RF'de bu oran %0.9.
4. MLP'ye yakın sonuç veriyor, ancak ölçekleyici gerektirmiyor ve algılaması daha hızlı.
5. Eşik yöntemi `threshold_fallback.json` olarak yedek / açıklanabilir referans olarak teslim edildi.

---

## Sınırlamalar ve dikkat edilecekler

- **Simülasyon yanlılığı:** Kanal basit. Gecikme taban + rampa + üstel jitter, kayıp ise iid veya Gilbert-Elliott. Gerçek RF'de (çok yollu sönümleme, yeniden iletim, kuyruk birikmesi, paket çoğalması) sonuçlar daha kötü olacaktır. Bu skorlar bir üst sınır gibi okunmalı.
- **Az olay:** Testte 16 kesinti var. "0 kaçırma" sonucu istatistiksel olarak zayıf. Bir sonraki adımda koşu sayısını artırmak gerekiyor.
- **Ufuk etkisi:** H = 1 s olduğundan gerçek etiket, kesinti bitişinden ~1 s sonra da "kullanılamaz" kalabiliyor. Bu bilinçli bir tercih: son 1 s'nin telemetrisi gerçekten eksik. İstenirse H küçültülebilir.
- **Model boyutu:** RF (300 ağaç, sınırsız derinlik) joblib olarak 3.7 MB, ONNX olarak 9.9 MB. O1 belleği kısıtlıysa `n_estimators` / `max_depth` düşürülüp yeniden değerlendirilmeli.
- **Saat senkronu yoksa:** aoi_s ve gecikme öznitelikleri bozulur. Bu durumda since_last_rx_s + kayıp + jitter + seq boşluğu ile ayrı bir model eğitmek gerekir (config'te ayrıca eklenebilir).

---

## O1'e teslim (`o1_export/`)

| Dosya | İçerik |
|---|---|
| `model.onnx` | Seçilen RF. Giriş `features: float32 [N,9]`, çıkış `label int64 [N]` + `probabilities float32 [N,3]` |
| `model.joblib` | Aynı model, Python / scikit-learn referansı |
| `threshold_fallback.json` | Sabit eşik yöntemi ve parametreleri |
| `features.py` | Akışkan öznitelik çıkarıcı (eğitimde kullanılan kodun aynısı) |
| `feature_spec.json` | Öznitelik adı/sırası/birimi/tanımı, pencere, karar periyodu, doldurma değerleri, sınıf eşlemesi, saat varsayımı |
| `sample_inputs.csv` / `sample_expected.csv` | Her sınıftan 5 test vektörü, beklenen sınıf ve olasılıklar |
| `sample_packet_stream.csv` / `sample_stream_expected.csv` | Bir test koşusunun ham paket akışı, beklenen öznitelikler ve kararlar |
| `infer_example.py` | Modeli yeniden yükler, örneklerde çalıştırır, beklenenle karşılaştırır |

Doğrulama çıktısı:
- joblib 15/15
- ONNX 15/15 (olasılık farkı en fazla 1.2e-6)
- Ham akıştan öznitelik farkı en fazla 5e-8
- Akış kararları 111/111

### O1 uyumluluğu için gereken bilgiler

1. O1'in işletim sistemi ve CPU mimarisi. Python mı yoksa C/C++ mı çalışacak?
2. Desteklenen model formatı: ONNX Runtime var mı (hangi opset)? Yoksa TFLite, RKNN ya da başka bir NPU araç zinciri mi kullanılacak? Bellek ve gecikme bütçesi ne?
3. Gerçek telemetri paket formatı: seq kaç bit, wrap-around davranışı, zaman damgası çözünürlüğü, gerçek paket periyodu.
4. Alıcı ve vericide saat kaynağı (GNSS/PTP/NTP) ve beklenen ofset.
5. Görevin gerçek güncellik sınırları: taze / kullanılabilir gecikme ve ufuk. Bunlar geçici değerlerin yerine konulmalı ve model yeniden eğitilmeli.
6. Kararın kime, hangi arayüzle ve hangi periyotla iletileceği.
