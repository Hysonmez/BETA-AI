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

## Sonuç (2026-12-13): RF ile CNN arasında ön kayıtlı kurala göre fark yok; LOMO'da CNN üstünlüğü görülmedi

Kaynak: `benchmarks/dogrulama_2026-12-14/` (`lomo_klasik_rf.json`, `lomo_cnn_tohum_1_3.json`,
`ucus_dokumu_test.json`). (A) ve (B)'de test uçuşları ve `test-seti/` yüklenmedi (`test_flights_used: false`).
Protokolden sapma yok.

**Uygulama notları**
- (A) bu Mac'te `nice` ile koştu (RF eğitimi + tahmini kat ve tohum başına ~18–30 s). Kod commit'i `443226c`.
  Kat verisi hash'leri ADR-0020 ile eşleşti; CNN'in kayıtlı dışarıdaki tahminleri `lomo_cv.json` değerlerini birebir
  verdi (eşleştirilmiş karşılaştırmanın ön koşulu). Yeniden üretim denetimi tuttu: M3 katında `random_state=0` ile
  3 sınıf F1 0,8475 = E01 değeri 0,8475.
- (B) eğitimleri Apollon sunucusunda Docker içinde (python 3.10, torch 2.5.1+cpu, 6 CPU, 2 eşzamanlı eğitim × 3 iş
  parçacığı) `training/cv_lomo.py train --seeds 2,3` ile, değişmemiş tarifle koştu (eğitim başına 234–248 s). Kontrol
  noktaları geri getirildi, değerlendirme bu Mac'te aynı tanımlarla yapıldı (kod commit'i `d455894`). Tohum 1
  (ADR-0020) Apple Silicon'da, tohum 2–3 x86'da eğitildi; bu donanım farkı küçük sayısal farklar doğurabilir.

**(A) RF ↔ CNN (gerçek veri F1, 2 sınıf görünümü, tohum 1)**

| Kat | CNN (ADR-0020) | RF | Kazanan |
|---|---|---|---|
| M1 | 0,4807 | 0,6499 | RF |
| M2 | 0,5613 | 0,8081 | RF |
| M3 | 0,8437 | 0,7734 | CNN |
| M5 | 0,7440 | 0,8835 | RF |
| M6 | 0,7399 | 0,6859 | CNN |
| **Ortanca** | **0,7399** | **0,7734** | fark +0,0335 |

- **Birincil sonuç: "fark yok sayılır"** (fark +0,0335 < 0,05). Kural sonradan değiştirilmez.
- İkincil göstergelerin hepsi RF yönünde: RF 5 katın 3'ünde önde; en kötü katı CNN'de 0,4807, RF'de 0,6499. Resmî
  tanımla ortanca CNN 0,5624, RF 0,6499; 3 sınıf ortanca CNN 0,8263, RF 0,8488. Havuzlanmış OOF 2 sınıf görünümü
  RF 0,7969 [0,7800–0,8135], CNN 0,6877; eşleştirilmiş uçuş bloğu farkı (CNN − RF) −0,1092 [−0,1263; −0,0922].
  Bu aralık blokları uçuş içinde yeniden örnekler; uçuştan uçuşa değişkenliği içermediği için dardır ve karar
  için kullanılmaz.
- RF tohum değişkenliği küçük: 2 sınıf ortancası tohum 1/2/3 için 0,7734 / 0,7736 / 0,7691. 112 öznitelikli
  sürüm (ikincil) 0,7687.
- Hata türleri farklı: CNN, arızalı uçuşları "normal" sayıyor (ör. FAULT_M2_5 doğruluğu 0,0543), RF ise sağlam
  uçuşları "titreşim" sayıyor (NO_FAULT1 M1 katında 0,2340, M6 katında 0,3177; CNN'de 0,4525 / 0,4468). NO_FAULT1
  iki modelde de en zor sağlam uçuş; sorun modele değil uçuşa özgü görünüyor.
- **Yorum:** CNN'in E01'deki tek doğrulama bölmesindeki üstünlüğü (E08yfw 0,919 ↔ RF 0,847) motorlar arası
  genellemeye taşınmıyor; LOMO'da küçük CNN, elle tasarlanmış özniteliklerle RF'den daha iyi değildir (ikincil
  göstergeler RF'nin daha iyi olabileceğini düşündürür). CNN'in seçilme nedenleri başkaydı: montaj yönüne dayanıklılık
  (ADR-0007; RF'nin eksen bazlı öznitelikleri bu çalışmada yön değişimine karşı sınanmadı) ve TIDL üzerinde tek grafik
  olarak çalışması. Bu ADR jüri modelini değiştirmez.

**(B) CNN LOMO, 3 tohum (ADR-0020 ön kaydı tamamlandı)**

| Kat | Tohum 1 | Tohum 2 | Tohum 3 | Ortalama | Aralık |
|---|---|---|---|---|---|
| M1 | 0,4807 | 0,5234 | 0,5135 | 0,5059 | 0,0427 |
| M2 | 0,5613 | 0,6509 | 0,6862 | 0,6328 | 0,1249 |
| M3 | 0,8437 | 0,8979 | 0,8526 | 0,8647 | 0,0542 |
| M5 | 0,7440 | 0,7450 | 0,7447 | 0,7446 | 0,0010 |
| M6 | 0,7399 | 0,6846 | 0,7737 | 0,7327 | 0,0891 |

(gerçek veri F1, 2 sınıf görünümü, son dönem.) Tohum başına ortanca 0,7399 / 0,6846 / 0,7447; tohum ortalamalarının
ortancası **0,7327** (0,5059–0,8647); resmî tanımla 0,5765 (0,5059–0,7446); 3 sınıf 0,8215. Tohumlar arası fark
katlar arasında en çok 0,1249 (M2). ADR-0020'nin tek tohumlu sonucu (0,7399) tohum değişkenliği içinde kalıyor ve
**test değeri 0,9249, hiçbir tohumda ve hiçbir katta aşılmıyor** (en yüksek kat değeri 0,8979); "test motoru elverişli,
başlık sayısı iyimser" yorumu üç tohumla da geçerli. İkincil karşılaştırma (tohum ortalamaları): CNN 0,7327, RF 0,7720,
fark +0,0393 → bilgi amaçlı kural yine "fark yok sayılır".

**(C) Test tahminlerinin uçuş dökümü (yeni çıkarım yok)**

Resmî çalıştırmaların daha önce üretilmiş `tahminler.csv` dosyaları (ARM64 CPU 2026-12-10; O1 TIDL 2026-12-11) git
dışındaki çıktı klasörlerinden alınıp değiştirilmeden yeni klasöre kopyalandı (`tahminler_*.csv`; SHA256 JSON'da).
Dosyalardan hesaplanan macro F1 commit edilmiş değerleri 6 basamakta birebir verdi: 0,949951 (CPU) ve 0,949904 (O1);
gerçek veri F1 0,924927 ve 0,924856.

| Test uçuşu | Gerçek pencere doğruluğu, CPU [Wilson %95] | O1 TIDL | Darbe |
|---|---|---|---|
| NO_FAULT5 (normal) | 69/72 = 0,9583 [0,8845–0,9857] | 70/72 | 37/37 |
| NO_FAULT6 (normal) | 84/88 = 0,9545 [0,8889–0,9822] | 85/88 | 38/38 |
| FAULT_M4_5 (%5 hasar) | 60/76 = 0,7895 [0,6850–0,8660] | 58/76 | 38/38 |
| FAULT_M4_10 (%10 hasar) | 83/84 = 0,9881 [0,9356–0,9979] | 83/84 | 47/47 |

- CPU'daki 24 hatanın 16'sı hafif hasarlı FAULT_M4_5 uçuşundadır (titreşim → normal). Hafif hasar en zor durumdur.
- Darbe sınıfı: 160 darbe örneğinin her biri ayrı bir taban penceresinden gelir (taban başına 1 örnek); 66'sının
  tabanı sette gerçek örnek olarak da vardır; 480 örnek 414 ayrı taban penceresinden gelir. Darbe doğruluğu iki
  grupta da 1,0 (66/66, 94/94); tekrar eden tabanın darbe sonucunu şişirdiğine dair bir işaret yok, ama darbe
  sınıfının yarı sentetik olması nedeniyle 1,0 yine üst sınırdır.
- CPU ve O1 TIDL tahminleri 480 örneğin 8'inde farklı (O1'deki TIDL ↔ CPU uyumu 0,9833 ile tutarlı); 4'ü FAULT_M4_5'te.
