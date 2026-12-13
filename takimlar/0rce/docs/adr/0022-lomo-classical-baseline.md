# ADR-0022: Klasik taban LOMO'da, CNN tohum 2–3 ve test tahminlerinin uçuş dökümü (ön kayıt)

- Durum: Kabul, **hiçbir eğitim ya da değerlendirme çalıştırılmadan önce yazıldı** (2026-12-13). "Karar" bölümü
  sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç" bölümünde gerekçesiyle yazılır.
- İlgili: [ADR-0020](0020-in-domain-statistical-rigour.md) (LOMO protokolü, CNN tabanı, 3 tohum ön kaydı),
  [ADR-0021](0021-generalisation-lomo.md) (aynı protokolle genelleme müdahaleleri), E01 klasik yöntemler
  (`training/baselines.py`, `training/hypotheses.py`, `benchmarks/dogrulama_2026-12-09/hipotezler_h2_h5.json`).
- Sonuç dosyaları: `benchmarks/dogrulama_2026-12-14/` (her JSON `git_commit` alanı taşır). Mevcut klasörlerdeki
  dosyalar (ör. `lomo_cv.json`) değiştirilmez.

## Bağlam

E01'de en iyi klasik model, 6 eksenden çıkarılan 84 elle tasarlanmış öznitelik üzerinde RandomForest'tı (orijinal
doğrulama bölmesinde 3 sınıf macro F1 0,8475; `hipotezler_h2_h5.json` → `H2.val.all6_axes`). CNN'in (E08yfw) klasik
yönteme üstünlüğü yalnızca bu **tek** doğrulama bölmesinde gösterildi. ADR-0020 aynı CNN'in bir-motor-dışarıda (LOMO)
başarımının belirgin biçimde düştüğünü gösterdi (gerçek veri F1, 2 sınıf görünümü, ortanca 0,7399). Açık soru:
**motorlar arası genellemede CNN klasik tabandan daha mı iyi?** Ayrıca ADR-0020 üç tohum ön kaydetmişti, bütçe
kuralı yüzünden yalnızca tohum 1 koştu; bu ADR tohum 2 ve 3'ü tamamlamayı da önceden sabitler.

## Genel kurallar

- **Test kullanımı (A ve B): yok.** Test uçuşları (NO_FAULT5, NO_FAULT6, FAULT_M4_5, FAULT_M4_10) ve `test-seti/`
  yüklenmez (`rigour_common.assert_no_test`).
- **(C) yeni çıkarım yapmaz:** yalnızca resmî çalıştırmaların daha önce üretilmiş tahmin dosyalarını okur.
- **Jüri modeli değişmez.** `model/`, çalışma zamanı ve varsayılanlar bu çalışmada değiştirilmez. Sonuç ne olursa
  olsun (CNN önde, RF önde ya da fark yok) raporlanır.

## Karar (protokol, değiştirilmez)

### (A) Klasik taban: RandomForest, aynı 5 LOMO katı

- **Model (E01'in en iyisi, değiştirilmeden):** `training/baselines.make_rf`: 300 ağaç, `min_samples_leaf=2`,
  `class_weight="balanced"`. Öznitelikler: `training/baselines.extract_features` ile 375 Hz pencerelerden, yalnızca
  6 eksen (ax, ay, az, gx, gy, gz) × 14 istatistik = **84 öznitelik** (`feature_columns(names, CHANNELS[:6])`).
  Hiperparametre ayarı yapılmaz. Bilgi için 112 öznitelikli (büyüklükler dahil) sürüm ikincil olarak yazılır;
  karara girmez.
- **Veri:** ADR-0020 kat verisi `~/code/tiny-aero-data/lomo_375hz/<kat>/` (`train.npz`, `val.npz`); kat başına
  `train`/`val` SHA256 (`array_hash`) `lomo_cv.json` → `runs.<kat>_s1.dataset_sha256` ile eşleşmezse çalıştırma durur.
- **Eğitim darbeleri:** CNN ile birebir aynı yapı (`training/train.py`): tohum s için `default_rng(s + 1000)`,
  oran 0,3333, `inject_impact` (`baselines.build_train_with_impacts`). Dışarıdaki küme, kat `val.npz`'deki gerçek
  pencereler + tohum 101 ile eklenmiş darbelerdir (CNN ile aynı dosya).
- **Tohum politikası:** birincil tohum **1** (darbe havuzu tohumu 1 ve `random_state=1`), CNN tabanıyla
  (ADR-0020 tohum 1) eşleşik. RF ucuz olduğu için tohum 2 ve 3 de koşulur (aynı kural: darbe havuzu s,
  `random_state=s`); bunlar tohum değişkenliği bilgisidir.
- **Ölçüler (ADR-0020 ile aynı, `rigour_common`):** gerçek veri macro F1 **resmî** tanım, **2 sınıf görünümü**,
  3 sınıf macro F1, darbe duyarlılığı, gerçek pencerelerde "darbe" çağrısı sayısı, uçuş başına doğruluk (Wilson
  %95), 3×3 karışıklık matrisi; kat başına ve havuzlanmış katlar dışı (OOF) uçuş bloğu bootstrap (5 s blok, 2000
  tekrar, tohum 20261212).
- **Yeniden üretim denetimi:** M3 katı orijinal bölmeyle aynıdır; `random_state=0`, darbe tohumu 1 ile RF'nin
  3 sınıf F1'i E01 değeri 0,8475'i vermelidir (yalnızca bilgi; tutmazsa fark yazılır).
- **CNN karşılaştırma değeri:** commit edilmiş `lomo_cv.json` (tohum 1, son dönem). CNN yeniden eğitilmez (B hariç).

### Karşılaştırma kuralı (önceden sabit)

- **Birincil:** 5 kat üzerindeki **2 sınıf görünümü ortancası**, RF tohum 1 ile CNN tohum 1 (0,7399).
  - RF ≥ CNN + 0,05 → "**RF daha iyi**" (LOMO'da CNN üstünlüğü desteklenmez);
  - CNN ≥ RF + 0,05 → "**CNN daha iyi**";
  - aksi hâlde "**fark yok sayılır**" (5 katla 0,05'ten küçük farklar ayırt edilemez).
- **İkincil (karara girmez):** resmî tanım ve 3 sınıf ortancaları; kat başına kazanan sayısı; havuzlanmış OOF
  2 sınıf görünümünde **eşleştirilmiş** uçuş bloğu bootstrap farkı (CNN − RF, aynı bloklar aynı yeniden
  örneklemede, 2000 tekrar, tohum 20261212; CNN tahminleri `lomo_runs/<kat>_s1/heldout_proba_last.npz`, satır
  sırası `val.npz` ile aynı olduğu denetlenir). (B) tamamlanırsa tohum ortalamalı CNN ile RF tohum ortalaması da
  yan yana verilir.

### (B) CNN LOMO tohum 2 ve 3 (ADR-0020 ön kaydının tamamlanması)

- `training/cv_lomo.py` tarifi değişmeden (`train --seeds 2,3`): E08yfw, 60 dönem, `patience=1000`, son dönem
  birincil. Ağır hesap olduğu için **Apollon sunucusunda** Docker içinde (`tiny-aero-train:py310-torch251`,
  6 CPU) koşulur; kod ve kat verisi kopyalanır, kontrol noktaları geri getirilir ve değerlendirme aynı tanımlarla
  yapılır. Sonuç yeni dosyaya yazılır (`lomo_cnn_tohum_1_3.json`); `lomo_cv.json` değiştirilmez.
- Raporlanan: tohum başına kat değerleri, kat başına tohum ortalaması, ortalamaların ortancası, tohumlar arası
  aralık. ADR-0020'deki tek tohumlu sonuç bu sonuçla değiştirilmez, yanına konur. Tohum 1 yeniden eğitilmez
  (commit edilmiş değerler kullanılır).
- Zaman biterse (son teslim 2026-12-20) "koşulamadı" yazılır; kısmi tohumlarla sonuç çıkarılmaz.

### (C) Test tahminlerinin uçuş ve taban pencere dökümü (yalnızca var olan tahmin dosyaları)

- Girdi: resmî `degerlendir.sh` / `olcum/calistir.py` çalıştırmalarının ürettiği `tahminler.csv` dosyaları
  (dondurulmuş final test, ARM64 CPU, 2026-12-10; gerçek O1, TIDL, 2026-12-11) ve `test-seti/etiketler.csv`
  (`grup` sütunu) ile `test-seti/kaynak_bilgisi.json` (uçuş, IMU, `t0`; taban pencere kimliği). Model çalıştırılmaz.
- Önce dosyadan hesaplanan macro F1'in commit edilmiş resmî değeri (`metrik_degeri`) **6 basamakta birebir**
  verdiği denetlenir; tutmazsa döküm yazılmaz.
- Raporlanan: uçuş başına doğruluk (Wilson %95) ve karışıklık; darbe sınıfı için taban pencere başına örnek sayısı
  dağılımı, tabanı sette gerçek örnek olarak da bulunan darbe örnekleri ve bunların doğruluğu. Bu tanımlayıcı bir
  analizdir; hiçbir seçimde kullanılmaz.
