# ADR-0033: Şiddet başlığının LOMO analizi üç tohumla (ADR-0020 (e) 4. madde; sessiz atlama hatasının düzeltilmesi, ön kayıt)

- Durum: Tamamlandı (K1, tek tohum yorumu korunur; tohum 1 paritesi BİREBİR). Bu belge, hata düzeltmesi ve analiz
  koşusundan **önce** commit edildi (`be944ca`; düzeltme `8e379b6`). "Karar" bölümündeki ölçüler, parite koşulu
  ve yorum kuralı sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç" bölümündeki "Plandan sapmalar"a gerekçesiyle yazılır.
- İlgili: [ADR-0020](0020-in-domain-statistical-rigour.md) (e) 4 (LOMO şiddet, ön kayıt 3 tohum istiyordu),
  [ADR-0022](0022-lomo-classical-baseline.md) (B) (LOMO tohum 2 ve 3 gövdeleri), [ADR-0008](0008-damage-severity-head.md)
  (şiddet başlığı), [LIMITATIONS md. 17 ve 31](../LIMITATIONS.md).
- Kod: `training/severity_controls.py` (`lomo` ve yeni `lomo3` komutu), `training/rigour_common.py` (`lomo_run_dir`).
- Sonuç dosyaları: `benchmarks/dogrulama_2026-12-16/siddet_lomo_3tohum/`.

## Bağlam

ADR-0020 (e) 4, şiddet başlığının motorlar arası genellemesini LOMO katlarında ölçer: her kat × tohum için katın son
dönem gövdesinden sabit gömme alınır, üstüne jüri başlığıyla aynı mimaride (mlp32) bir başlık katın eğitim
uçuşlarıyla 30 dönem eğitilir (son dönem, seçim yok, tohum = gövde tohumu) ve dışarıdaki üç uçuşta (sağlam, %5, %10)
şiddet macro F1'i hesaplanır. Ön kayıt 3 tohum istiyordu; ADR-0020 kapsamında bütçe kuralı gereği yalnızca tohum 1
gövdeleri eğitilmişti. Tohum 2 ve 3 gövdeleri sonradan ADR-0022 (B) ile eğitildi
(`~/code/tiny-aero-data/lomo_runs_adr0022/<kat>_s{2,3}/`), ama şiddet analizi bunlarla hiç koşulmadı.
LIMITATIONS md. 31 ve PROJECT_STATE "Bekleyenler" bunu açık iş olarak listeler.

**Bulunan hata.** `training/severity_controls.py` `cmd_lomo` içinde kontrol noktası yolu her tohum için
`LOMO_RUNS / f"{fold}_s{seed}" / "last.pt"` olarak sabit yazılmıştır. `LOMO_RUNS` yalnızca tohum 1 klasörlerini
(`*_s1`) içerir; tohum 2 ve 3 için dosya bulunamaz ve döngü `continue` ile **sessizce** atlar. Varsayılan
`--seeds 1,2,3` ile koşulan komut bu yüzden hata vermeden yalnızca tohum 1 sonuçlarını yazdı. Aynı depoda
`training/rigour_common.py` `lomo_run_dir(fold, seed)` doğru klasörü (tohum 1 → `lomo_runs`, tohum 2–3 →
`lomo_runs_adr0022`) zaten çözüyor. Hata commit'li `siddet_kontrolleri.json` dosyasındaki sayıları değiştirmez
(onlar gerçekten tohum 1'dir ve ADR-0020 bunları tek tohum olarak raporlar); yalnızca eksik tohumların fark
edilmeden kalmasına yol açar.

**Bu ADR yazılmadan önce bilinenler (dürüstlük notu).** Tohum 1 sonuçları commit'lidir (macro F1 M1 0,3317, M2
0,4883, M3 0,8272, M5 0,6626, M6 0,5724; ortanca 0,5724). Tohum 2 ve 3 için şiddet başlığı **hiç** eğitilmedi ve
değerlendirilmedi; bu ADR yazılırken o sayılar bilinmiyor. Tohum 2–3 gövdelerinin sınıflandırma LOMO sonuçları
(ADR-0022 (B)) biliniyor; sınıflandırmada tohumlar arası fark kat başına en çok 0,1249 (2 sınıf) / 0,312 (resmî
tanım), ikisi de M2'de.

## Hipotez

H0 (tek tohum yorumu): şiddet başlığının motorlar arası genellemesi zayıftır ve test değeri 0,802 (M4) beklenen
genellemeyi iyimser gösterir. Üç tohumla bu yorumun korunup korunmadığı sınanır.

## Genel kurallar

- **Yeni gövde eğitimi yok.** Yalnızca var olan son dönem kontrol noktaları (`last.pt`) CPU'da çıkarım için
  yüklenir. Analizin tanımı gereği sabit gömmeler üzerinde küçük mlp32 başlığı (30 dönem, saniyeler) eğitilir; bu
  ADR-0020 (e) 4'ün değişmeyen parçasıdır. Mac'i yormamak için `nice -n 10`, `--threads 2`.
- **Test kümesine dokunulmaz.** Test uçuşları (NO_FAULT5/6, FAULT_M4_5/10) ve `test-seti/` yüklenmez;
  `assert_no_test` her kat verisinde çağrılır. Jüri yolu, `model/` ve varsayılanlar değişmez.
- **Commit'li dosya değişmez.** `benchmarks/dogrulama_2026-12-12/siddet_kontrolleri.json` (SHA256
  `b3ff3f3cb6154c58aec76fcfe3776a44bc79da4c8f527da18770d76fcbd5e408`) yeniden yazılmaz; yeni sonuçlar yeni klasöre
  yazılır. ADR-0020'deki tek tohum sonucu değiştirilmez, yanına konur.
- **Olumsuz sonuç da yazılır.** Kural hangi sonucu verirse o yazılır; kural sonradan değiştirilmez.

## Karar (protokol, değiştirilmez)

### Düzeltme

1. `cmd_lomo` kontrol noktası yolunu `lomo_run_dir(fold, seed) / "last.pt"` ile çözer.
2. İstenen kat × tohumlardan herhangi birinin `last.pt` dosyası yoksa **hesaplamaya başlamadan önce** tüm eksik
   yolları listeleyen bir hata verilir (`FileNotFoundError`); sessiz `continue` kaldırılır.
3. Testler: yol çözümü (tohum 1 → `lomo_runs`, tohum 2–3 → `lomo_runs_adr0022`), eksik kontrol noktasında hata,
   özet ve parite işlevleri (veri gerektirmeyen birim testleri).

### Komut

```
nice -n 10 python -m training.severity_controls lomo3 --threads 2
```

Önce tohum 1 (5 kat) hesaplanır ve parite denetlenir; parite tutarsa tohum 2 ve 3 hesaplanır. Çıktı:
`benchmarks/dogrulama_2026-12-16/siddet_lomo_3tohum/siddet_lomo_3tohum.json` (+ README). Her kontrol noktasının
SHA256'sı, kat verisi özetleri, kod commit'i ve `test_flights_used: false` kaydedilir.

### Parite koşulu (tohum 1, yeniden üretim)

Yeni koşunun tohum 1 satırları commit'li `siddet_kontrolleri.json` → `e4_lomo_severity.runs` ile karşılaştırılır:

- **BİREBİR:** her katta `severity_macro_f1` (4 basamak) aynı ve her dışarıdaki uçuşta doğru pencere sayısı `k` ve
  `n` aynı.
- **TOLERANS İÇİNDE:** birebir değil, ama her katta |Δ macro F1| ≤ 0,002 ve her uçuşta |Δk| ≤ 0,005 × n (aynı `n`).
  Gerekçe: aynı makine ve aynı torch sürümü (2.5.1) beklenir; iş parçacığı sayısı farkı ancak çok küçük kayan nokta
  farkları doğurabilir.
- **TUTMADI:** yukarıdakilerin dışında bir fark ya da `n` farkı. Bu durumda **tohum 2 ve 3 koşulmaz**, sonuç dosyasına
  yalnızca parite ayrıntısı yazılır, komut sıfır olmayan kodla çıkar ve bu ADR'de "durduruldu" olarak raporlanır.

### Ölçüler (ADR-0020 (e) 4 ile aynı tanım, şimdi üç tohum)

- Kat × tohum başına: dışarıdaki uçuşlarda şiddet macro F1 (`severity_macro_f1`, `macro_f1` ile, 3 sınıf yok /
  hafif / ağır) ve uçuş başına doğruluk (Wilson %95). Bunlar `siddet_kontrolleri.json` → `e4_lomo_severity` ile aynı
  alanlardır.
- Tohum başına: 5 katın ortancası, en küçüğü, en büyüğü (ADR-0020'deki özetin tohum başına karşılığı).
- Kat başına: 3 tohumun ortalaması ± standart sapması (örneklem SS, ddof = 1) ve aralığı (en büyük − en küçük).
- **Birincil özet M:** kat başına tohum ortalamalarının ortancası (ADR-0022 (B) ile aynı özet biçimi).
- İkincil: tohum başına ortancaların ortalaması ± SS (3 değer); 15 koşunun ortalaması ± SS; uçuş başına doğruluğun
  tohum ortalaması ± SS; tohum ortalaması test 0,802'ye eşit ya da üstünde olan kat sayısı.
- Şans düzeyi bilgi için: 3 sınıfta macro F1 ≈ 0,33; tohum ortalaması ≤ 0,40 olan katlar "şansa yakın" diye
  işaretlenir.

### Yorum kuralı (birincil, M üzerinden)

- **K1 — tek tohum yorumu korunur:** M ≤ 0,65. Şiddet başlığının motorlar arası genellemesi zayıftır; test 0,802
  beklenen genellemeyi iyimser gösterir. Şiddet iddiası (MODEL_CARD, README) tutucu kalır.
- **K2 — tek tohum yorumu fazla kötümserdi:** M ≥ 0,75. Üç tohumla beklenen genelleme test düzeyine yakındır; tek
  tohum ortancası 0,5724 tohum 1'e özgü bir düşüklüktü.
- **K3 — ara:** 0,65 < M < 0,75. Genelleme test düzeyinin altında ama tek tohumun gösterdiğinden belirgin biçimde
  iyidir; iddia tutucu kalır, belgelerdeki sayı üç tohumlu değerle değiştirilir.
- **Tohum değişkenliği (ikincil):** herhangi bir katın tohumlar arası aralığı > 0,15 ise "kat düzeyinde tohum
  değişkenliği büyük; tek tohum kat değerleri tek başına yorumlanmaz" notu eklenir.

**Bu analizin söyleyemeyeceği.** Hangi sonuç çıkarsa çıksın, ADR-0020 (e) 1'deki karıştırıcı (gömme uçuş kimliğini
kodluyor, negatif kontrol 0,7219) ortadan kalkmaz: her motor için yine tek bir %5 ve tek bir %10 uçuşu vardır.
K2 bile şiddet başlığının hasar düzeyini uçuş koşullarından ayırdığını göstermez; LIMITATIONS md. 17 korunur.
Ayrıca başlık sabit gömmelerle, artırımsız ve son dönemle eğitilir (ADR-0020 sapma 6); jüri başlığının tarifi
değildir.

## Sonuç (2026-12-16): K1 — tek tohum yorumu korunur; M = 0,5524

Kaynak: `benchmarks/dogrulama_2026-12-16/siddet_lomo_3tohum/siddet_lomo_3tohum.json` (kod commit'i `8e379b6`, ön kayıt
`be944ca`). Bu Mac'te CPU, `nice -n 10`, 2 iş parçacığı, 106 s. Test uçuşları ve `test-seti/` yüklenmedi
(`test_flights_used: false`). Yeni gövde eğitilmedi; 15 kontrol noktasının SHA256'sı dosyadadır.

**Parite (tohum 1): BİREBİR.** Beş katın hepsinde macro F1 (4 basamak) ve dışarıdaki her uçuşta `k` / `n`
commit'li `siddet_kontrolleri.json` ile aynı (|Δ| = 0). Bu yüzden tohum 2 ve 3 koşuldu.

| Kat (dışarıdaki uçuşlar) | Tohum 1 | Tohum 2 | Tohum 3 | Ortalama ± SS | Aralık |
|---|---|---|---|---|---|
| M1 (NO_FAULT1, M1_5, M1_10) | 0,3317 | 0,3367 | 0,3241 | 0,3308 ± 0,0063 | 0,0126 |
| M2 (NO_FAULT2, M2_5, M2_10) | 0,4883 | 0,5140 | 0,4926 | 0,4983 ± 0,0138 | 0,0257 |
| M3 (NO_FAULT4, M3_5, M3_10) | 0,8272 | 0,8461 | 0,8515 | 0,8416 ± 0,0128 | 0,0243 |
| M5 (NO_FAULT3, M5_5, M5_10) | 0,6626 | 0,5779 | 0,6984 | 0,6463 ± 0,0619 | 0,1205 |
| M6 (NO_FAULT1, M6_5, M6_10) | 0,5724 | 0,4743 | 0,6106 | 0,5524 ± 0,0703 | 0,1363 |
| **Tohum ortancası** | 0,5724 | 0,5140 | 0,6106 | 0,5657 ± 0,0487 | |

- **Birincil M (tohum ortalamalarının ortancası) = 0,5524 → K1** (M ≤ 0,65). Tek tohum yorumu korunur: şiddet
  başlığının motorlar arası genellemesi zayıftır, test 0,802 (M4) beklenen genellemeyi iyimser gösterir. Tek tohum
  ortancası 0,5724 tohum 1'e özgü bir düşüklük değildi; üç tohumla değer biraz daha düşük.
- İkincil: 15 koşu ortalaması 0,5739 ± 0,1782 (0,3241–0,8515). Tohum ortalaması 0,802'ye eşit ya da üstünde olan tek
  kat M3'tür (0,8416). M1 şansa yakındır (0,3308 ≤ 0,40): FAULT_M1_10 pencerelerinin yalnızca %10'u (tohum ort.
  0,1024 ± 0,0229) ve NO_FAULT1'in %26'sı doğru.
- Tohum değişkenliği: en büyük kat aralığı 0,1363 (M6), 0,15 eşiğinin altında; not gerekmiyor. Değişkenlik katlar
  arası farktan çok küçüktür (kat ortalamaları 0,33–0,84). En değişken uçuşlar FAULT_M5_10 (0,5409 ± 0,1799) ve
  FAULT_M6_10 (0,6527 ± 0,1405); sağlam uçuşlarda tohum SS ≤ 0,0171 (M6'daki NO_FAULT1 hariç: 0,2133 ± 0,068), ama NO_FAULT1 iki katta da
  düşük (M1 0,2615, M6 0,2133). Zayıf uçuşlar tohum 1'dekilerle aynı: FAULT_M1_10 (0,1024) ve FAULT_M2_5 (0,084)
  üç tohumda da çok düşük (yanlış sınıfların dökümü dosyada yok; yalnızca doğruluk raporlanır).

**Plandan sapmalar.** Yok. Yorum kuralı ve parite toleransı değiştirilmedi. Uygulama notları: (1) tohum 1 gövdeleri
Apple Silicon'da, tohum 2–3 gövdeleri x86 Docker'da eğitildi (ADR-0022 (B)); başlık eğitimi ve çıkarımın hepsi bu
Mac'te yapıldı. (2) `lomo` komutunun satırlarına ek alan olarak `checkpoint` (göreli yol) ve `checkpoint_sha256`
eklendi; ADR-0020 tanımındaki ölçüler değişmedi. (3) Aynı kalıp (`LOMO_RUNS / f"{kat}_s{tohum}"`)
`training/cv_lomo.py` içinde de var, ama orada eksik klasör `run.json` okunurken hata verir (sessiz atlama yok);
bu ADR kapsamında değiştirilmedi.

**Sınırlar.** Bu sonuç karıştırıcıyı (ADR-0020 (e) 1, negatif kontrol 0,7219) çözmez; LIMITATIONS md. 17 korunur.
Başlık sabit gömmelerle, artırımsız, son dönemle eğitildi; jüri başlığının tarifi değildir. Her motor için tek bir
%5 ve tek bir %10 uçuşu olduğu için kat değerleri uçuş çiftine özgüdür; 5 kat × 3 tohum yalnızca tohum (başlatma)
değişkenliğini ölçer, yeni uçuş örneklemez.
