# ADR-0033: Şiddet başlığının LOMO analizi üç tohumla (ADR-0020 (e) 4. madde; sessiz atlama hatasının düzeltilmesi, ön kayıt)

- Durum: Önerildi (ön kayıt). Bu belge, hata düzeltmesi ve analiz koşusundan **önce** commit edilir. "Karar"
  bölümündeki ölçüler, parite koşulu ve yorum kuralı sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç"
  bölümündeki "Plandan sapmalar"a gerekçesiyle yazılır.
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

## Sonuç

(Koşudan sonra doldurulacak.)
