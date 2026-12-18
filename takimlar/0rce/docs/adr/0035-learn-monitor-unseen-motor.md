# ADR-0035: "Öğren ve izle" katmanı, sınıflandırıcının zayıf genellediği görülmemiş motorda yardımcı olur mu? (LOMO, ön kayıt)

- Durum: Tamamlandı, **DESTEKLENMEDİ** (2026-12-18). Bu belge, analiz betiğinin commit'inden (`236ed45`) ve
  kayıtlı tek koşudan önce tek başına commit edildi (`7689e9d`). `7689e9d` öncesinde sonuç üretilmedi; tek koşu JSON'da
  kayıtlı olandır (`git_commit` `236ed45`, temiz çalışma ağacı). Git yalnızca commit sırasını gösterir. "Karar" bölümündeki ölçüler, eşikler ve yorum kuralı sonuçlar görüldükten sonra değiştirilmez; sapma
  olursa "Sonuç" bölümündeki "Plandan sapmalar"a gerekçesiyle yazılır.
- İlgili: [ADR-0009](0009-device-baseline-learning.md) (öğren ve izle, cihaz tabanı), [ADR-0020](0020-in-domain-statistical-rigour.md)
  (a) LOMO katları ve (c2) oturumlar arası eşik, [ADR-0022](0022-lomo-classical-baseline.md) (B) (CNN tohum 2–3),
  [ADR-0033](0033-siddet-lomo-3-tohum.md) (şiddet LOMO), [LIMITATIONS md. 26 ve 27](../LIMITATIONS.md).
- Kod: `training/learn_monitor_lomo.py` (yeni). `src/tiny_aero/baseline.py` ve jüri yolu değişmez.
- Sonuç dosyaları: `benchmarks/dogrulama_2026-12-18/ogren_izle_lomo/`.

## Bağlam

Sınıflandırıcı görülmemiş motorda zayıf genelliyor: LOMO (bir motor dışarıda) gerçek veri F1'i resmî tanımla
0,5765 (tohum ortalamalarının ortancası; ADR-0022 (B)), test 0,925. Şiddet başlığı LOMO'da 0,55 (ADR-0033).
"Öğren ve izle" katmanı (ADR-0009) etiket kullanmaz: makinenin kendi sağlıklı çalışmasını kısa süre öğrenir ve
ondan sapmayı izler. İlke olarak hiçbir arızalı motoru "görmez"; bu yüzden sınıflandırıcının motorlar arası
genelleme sorununu taşımayabilir. Bu ADR bunun UAV-FD verisinde (yalnızca eğitim + doğrulama uçuşları) ölçülüp
ölçülemediğini sınar. Başka bir platformda (DronePropA, LIMITATIONS md. 26) katman zayıftı (AUROC 0,58–0,59;
zinciri eşlenmiş tekrarda SP2 0,74–0,90, SP1 0,58–0,66; sabit eşikte arıza yakalama ≤ %29).

**Bu ADR yazılmadan önce bilinenler (dürüstlük notu).** Aşağıdakiler commit'li dosyalarda vardır ve yazar
tarafından görülmüştür; kural bunlara göre ayarlanmadı ama sonuç kısmen öngörülebilir:

1. ADR-0009 doğrulama sonucu, bu analizin **M3 katıyla aynı kurgudur** (NO_FAULT4'ün ilk 20 s'si öğrenilir,
   kalanı ↔ FAULT_M3_5 / FAULT_M3_10): pencere AUROC 0,992, alarm süresi %22,7 / %99,6. M3 katının sonucu bu
   yüzden yeni değildir; yalnızca yeniden üretimdir.
2. ADR-0009 eğitim seçimi NO_FAULT1'in ilk 20 s'sinden öğrenip diğer eğitim uçuşlarını skorladı (AUROC 0,688,
   negatifler başka sağlam uçuşlar). Aynı JSON'da M1 / M6 / M2 / M5 arızalı uçuşlarının NO_FAULT1 tabanına göre
   alarm süresi oranları vardır; bu ADR yazılırken bunlara ayrıntılı bakılmadı.
3. ADR-0020 (c2): oturumlar arası kullanımda mevcut eşik (×1,5) bütçenin çok üstünde yanlış alarm verir
   (12 sağlam çift, 8,29 dk'da 22 bölüm); öğrenilen uçuşa göre eşikten bağımsız AUROC 0,7333–0,9443 (10 arızalı
   uçuşa karşı).
4. Sınıflandırıcının kat başına karışıklık matrisleri commit'lidir (`lomo_cv.json`, `lomo_cnn_tohum_1_3.json`);
   yazar M1 tohum 1 matrisini gördü (sağlam doğru 319/705, arızalı "normal dışı" 1870/3180).

Bu yüzden asıl yeni bilgi, (i) beş katın aynı tanımla bir arada raporlanması, (ii) sınıflandırıcıyla doğrudan
karşılaştırma ve (iii) uçuş kimliği kontrolüdür (aşağıda K-kontrol).

## Hipotez

H: Sınıflandırıcının eğitiminde görmediği bir motorun arızasında, o makinenin kendi sağlıklı uçuşunun başından
öğrenilen cihaz tabanı, arızalı pencereleri sağlam pencerelerden sınıflandırıcıdan daha iyi ayırır.

## Genel kurallar

- **Test kümesine dokunulmaz.** NO_FAULT5/6, FAULT_M4_5/10 ve `test-seti/` yüklenmez; her uçuş listesinde
  `assert_no_test` çağrılır. Seçim ya da ayar için test kullanılmaz.
- **Yeni eğitim yok, ayar yok.** ADR-0009 md. 3'ün sabit hiperparametreleri kullanılır: öznitelik `bands`
  (32 boyut; çalışma zamanının varsayılanı), öğrenme 20 s, yüzdelik 99,5, çarpan 1,5, k = 4, adım 32, pencere 128,
  375 Hz. Hiçbir değer taranmaz. `embedding` türü kullanılmaz: jüri modelinin gömmesi dışarıdaki motorun arızalı
  uçuşlarıyla eğitildiği için LOMO'da sızıntı olurdu.
- **Küçük CPU işi:** yerelde (Mac) koşulur; sınıflandırıcı için yalnızca var olan LOMO kontrol noktaları
  (`last.pt`, tohum 1–3) çıkarım için yüklenir (ikincil ölçü).
- **Olumsuz sonuç da aynen yazılır.** Kural hangi sonucu verirse o raporlanır; kural sonradan değiştirilmez.

## Karar (protokol, değiştirilmez)

### Veri ve katlar

ADR-0020 (a) katları aynen: kat f ∈ {M1, M2, M3, M5, M6}, eşli sağlam uçuş P(f) = {M1: NO_FAULT1, M2: NO_FAULT2,
M3: NO_FAULT4, M5: NO_FAULT3, M6: NO_FAULT1}; arızalı uçuşlar FAULT_f_5 ve FAULT_f_10. M1 ve M6 aynı sağlam uçuşu
(NO_FAULT1) paylaşır; bu iki katın tabanı ve sağlam pencereleri aynıdır (bağımsız değildir).

Akış: ADR-0009 değerlendirmesiyle aynı (`training/validate_baseline.py`): IMU 0, en uzun kesintisiz havada
bölüm, 375 Hz'e düzgün yeniden örnekleme, 128 örneklik pencereler, adım 32; her pencere çalışma zamanı
doğrulayıcısından ve boşta kapısından geçer (geçersiz / boşta pencere skorlanmaz).

### Öğrenme ("en erken kısım" tanımı)

Kat f için taban, P(f) uçuşunun **zaman sırasındaki ilk geçerli ve boşta olmayan pencerelerinden, toplam 20 s
öğrenme süresi dolana kadar** çalışma zamanı `BaselineLearner` ile öğrenilir (ADR-0009 md. 4 ile aynı; eşik
öğrenme skorlarının 99,5. yüzdeliği × 1,5). Son öğrenilen pencerenin bitiş zamanı t_L'dir.

### Değerlendirme kümeleri (kat f)

- **Dışarıdaki sağlam (negatif):** P(f) uçuşunda başlangıcı t_L'den sonra olan (öğrenilen örneklerle örtüşmeyen)
  skorlanan pencereler.
- **Arızalı (pozitif):** FAULT_f_5 ∪ FAULT_f_10'un tüm skorlanan pencereleri.
- **Kontrol (başka sağlam uçuş):** test dışı diğer sağlam uçuşlar {NO_FAULT1, NO_FAULT2, NO_FAULT3, NO_FAULT4} \ {P(f)}
  uçuşlarının tüm skorlanan pencereleri.

### Ölçüler (kat başına)

- **AUROC_f (birincil):** Mahalanobis skorunun pencere düzeyinde AUROC'u, dışarıdaki sağlam ↔ arızalı
  (Mann-Whitney, eşitlikler ½).
- **Tespit oranı DR_f:** arızalı pencerelerden skoru tabanın kendi eşiğini aşanların oranı (pencere düzeyi,
  k = 4 ardışıklık uygulanmadan; sınıflandırıcıyla aynı düzeyde karşılaştırma için). Uçuş başına da (%5, %10)
  verilir, Wilson %95.
- **Yanlış alarm oranı FAR_f:** dışarıdaki sağlam pencerelerden eşiği aşanların oranı (Wilson %95).
- **Dengeli tespit BAL_det_f = (DR_f + 1 − FAR_f) / 2.**
- **Sınıflandırıcının dengeli tespiti BAL_clf_f:** aynı katta o motor olmadan eğitilmiş CNN'in (ADR-0020 tohum 1
  `lomo_cv.json`, ADR-0022 (B) tohum 2–3 `lomo_cnn_tohum_1_3.json`; son dönem, commit'li 3 sınıflı karışıklık
  matrisleri) gerçek pencerelerde "normal dışı" (titreşim ya da darbe) tahmininden: TPR = arızalı pencerelerde
  normal dışı oranı, TNR = sağlam pencerelerde normal oranı, BAL = (TPR + TNR) / 2; **üç tohumun ortalaması.**
  Darbe (yarı sentetik) pencereleri dışarıda bırakılır.
- **İkincil (karara girmez):** bölüm düzeyi (k = 4) alarm süresi oranı ve bölüm/dk (ADR-0009 tanımı) her uçuşta;
  sınıflandırıcının pencere AUROC'u (1 − p(normal), tohum 1–3 kontrol noktalarıyla `val.npz` gerçek pencereleri
  üzerinde yeniden hesaplanır; tohum 1 için commit'li karışıklık matrisiyle birebir parite denetlenir, tutmazsa
  ikincil ölçü raporlanmaz ve bu yazılır).
- **K-kontrol ölçüleri:** AUROC_ctrl_f = dışarıdaki sağlam ↔ kontrol uçuşları (aynı skor), FAR_x_f = kontrol
  uçuşlarında eşiği aşan pencere oranı, BAL_x_f = (DR_f + 1 − FAR_x_f) / 2 (sağlam küme olarak tabanın hiç
  görmediği uçuşlar; sınıflandırıcının sağlam uçuşu da onun için görülmemiş bir uçuştur).

### Karşılaştırmanın sınırları (önceden yazılır)

Sınıflandırıcının pencereleri `lomo_375hz/<kat>/val.npz`'dir (adım 64, eşli sağlam uçuşun tamamı dahil, kendi
IMU kümesi); cihaz tabanının pencereleri yukarıdaki akıştır (IMU 0, adım 32, sağlam uçuşun ilk 20 s'si hariç).
Aynı uçuşlar, farklı pencere kümeleri. Tabanın sağlam negatifleri öğrenilen uçuşun **kalanıdır** (aynı oturum);
bu ona sınıflandırıcıya göre avantaj sağlar. K-kontrol bu avantajı ölçmek için vardır.

### Yorum kuralı

**Birincil karar:**

- **DESTEKLENDİ:** ortalama AUROC_f (5 kat) ≥ 0,70 **ve** en az 4/5 katta BAL_det_f > BAL_clf_f.
- **DESTEKLENMEDİ:** aksi hâlde.

**Uçuş kimliği niteleyicisi (yalnızca DESTEKLENDİ ise uygulanır):**

- **DESTEKLENDİ (arızaya özgü):** ortalama (AUROC_f − AUROC_ctrl_f) ≥ 0,10 **ve** en az 4/5 katta
  BAL_x_f > BAL_clf_f.
- **DESTEKLENDİ, uçuş kimliğiyle karışık:** niteleyicinin koşullarından biri tutmuyor. Bu durumda belgelerde
  "katman görülmemiş motorda sınıflandırıcıdan iyi ayırıyor" denmez; yalnızca "aynı uçuşun kalanına göre ayırıyor,
  ama başka bir sağlam uçuşu da benzer biçimde farklı görüyor" denir.

DESTEKLENMEDİ ise belgelere açıkça "öğren ve izle katmanı, sınıflandırıcının zayıf genellediği motorlarda
ölçülen bir iyileşme sağlamadı" yazılır.

**Bu analizin söyleyemeyeceği.** Her motor için tek bir %5 ve tek bir %10 uçuşu vardır; sağlam uçuşlar 4 tanedir
ve M1 / M6 aynı sağlam uçuşu paylaşır. Kat değerleri uçuş çiftine özgüdür. DESTEKLENDİ (arızaya özgü) bile kartta
ya da başka bir araçta aynı sonucu göstermez (LIMITATIONS md. 26). Katman sınıflandırıcının kararını değiştirmez;
bu analiz de değiştirmez.

### Komut

```
nice -n 10 python -m training.learn_monitor_lomo
```

Çıktı: `benchmarks/dogrulama_2026-12-18/ogren_izle_lomo/ogren_izle_lomo.json` (+ README). Ön kayıt commit'i,
kod commit'i, `test_flights_used: false`, kontrol noktası SHA256'ları ve kat verisi özetleri kaydedilir.

## Sonuç (2026-12-18): DESTEKLENMEDİ

Kaynak: [`ogren_izle_lomo.json`](../../benchmarks/dogrulama_2026-12-18/ogren_izle_lomo/ogren_izle_lomo.json) (ön kayıt
`7689e9d`, kod `236ed45`). Bu Mac'te CPU, `nice -n 10`, 33 s. Test uçuşları ve `test-seti/` yüklenmedi
(`test_flights_used: false`). Yeni eğitim yok; CNN tarafında 15 kontrol noktasının (5 kat × 3 tohum) SHA256'sı
dosyadadır ve yeniden hesaplanan karışıklık matrislerinin **15'i de** commit'li matrislerle birebir aynıdır (ikincil
CNN AUROC'u bu yüzden raporlanır).

| Kat | AUROC (kalan ↔ arızalı) | AUROC_ctrl | Tespit (eşikte) | Yanlış alarm (kalan) | BAL_det | Yanlış alarm (başka sağlam) | BAL_x | BAL_clf (CNN, 3 tohum) | CNN AUROC (3 tohum) |
|---|---|---|---|---|---|---|---|---|---|
| M1 | 0,9863 | 0,9457 | 0,1032 | 0 | 0,5516 | 0,0603 | 0,5215 | 0,5492 | 0,6043 |
| M2 | 0,9999 | 0,9604 | 0,7639 | 0 | **0,8819** | 0,1311 | 0,8164 | 0,7219 | 0,8479 |
| M3 | 0,9922 | 0,7170 | 0,6790 | 0 | 0,8395 | 0,0021 | 0,8384 | **0,8996** | 0,9668 |
| M5 | 0,9615 | 0,7194 | 0,0305 | 0 | 0,5153 | 0,0094 | 0,5106 | **0,8007** | 0,7714 |
| M6 | 0,9761 | 0,9457 | 0,1492 | 0 | 0,5746 | 0,0603 | 0,5445 | **0,7003** | 0,9210 |
| Ortalama | 0,9832 | 0,8576 | | | 0,6726 | | 0,6463 | 0,7343 | |

- **Birincil karar: DESTEKLENMEDİ.** Ortalama AUROC 0,9832 ≥ 0,70 (koşul 1 tuttu), ama BAL_det > BAL_clf yalnızca
  2/5 katta (M1: 0,5516 ↔ 0,5492, fark 0,0024; M2: 0,8819 ↔ 0,7219); 4/5 gerekiyordu. Uçuş kimliği niteleyicisi
  kurala göre uygulanmadı (bilgi için: ortalama AUROC − AUROC_ctrl = 0,1256; BAL_x > BAL_clf yalnızca M2'de).
- **Ne söylüyor.** Eşikten bağımsız AUROC yüksek; uçuş kimliğinin payı kata göre değişiyor. M1, M6 ve M2'de aynı
  taban başka sağlam uçuşları da öğrenilen uçuşun kalanından iyi ayırıyor (AUROC_ctrl 0,9457 / 0,9457 / 0,9604); bu
  katlarda skor büyük ölçüde "bu uçuş, öğrenilen uçuştan farklı" bilgisini yansıtıyor. M3 ve M5'te AUROC_ctrl daha
  düşük (0,7170 / 0,7194), başka sağlam uçuşlar ↔ arızalı AUROC'u ise 0,9706 / 0,8624; yani bu katlarda arızaya özgü
  bir bileşen var. Başka sağlam ↔ arızalı AUROC'u (bilgi, karara girmez) M1 0,6612, M6 0,6665, M2 0,9195. Ön kayıtlı
  fark koşulu (ortalama AUROC − AUROC_ctrl ≥ 0,10) bilgi olarak tuttu (0,1256; JSON `q1_gap_ge_0.10` = true), ama
  niteleyici yalnızca DESTEKLENDİ durumunda uygulandığı için karara girmedi. Tabanın kendi eşiğinde (×1,5) öğrenilen uçuşun kalanında yanlış alarm
  yok, ama hafif arızalarda yakalama çok düşük (pencere düzeyinde M5 %3, M1 %10, M6 %15; FAULT_M1_5 %2,9,
  FAULT_M5_5 %0,9). Sınıflandırıcının en zayıf olduğu katta (M1) iki yöntem de şansa yakındır.
- **Yeniden üretim:** M3 katı ADR-0009 doğrulamasıyla aynı sonucu verdi (AUROC 0,9922; bölüm düzeyi alarm süresi
  FAULT_M3_5 %22,7, FAULT_M3_10 %99,6).
- İkincil (bölüm düzeyi, k = 4) sayılar uçuş başına JSON'dadır; başka sağlam uçuşlarda bölüm/dk 0–14,9
  (NO_FAULT1, M2 tabanına göre), ADR-0020 (c2)'nin oturumlar arası yanlış alarm bulgusuyla tutarlı.

**Düzeltme notu (2026-12-18, sonuçlar ve kural değişmedi).** İlk yazımda "skorun büyük kısmı arızaya özgü
değildir" ifadesi bütün katlara genellenmişti; yalnızca M1/M6/M2 için geçerli olduğundan kat bazında yazıldı ve
bilgi amaçlı fark koşulunun (0,1256 ≥ 0,10) tuttuğu eklendi. Durum satırındaki sıralama ifadesi de git'in
gösterdiğiyle sınırlandı.

**Plandan sapmalar.** Yok. Kural, eşikler ve öznitelik türü değiştirilmedi. Uygulama notu: AUROC ve eşik
karşılaştırmaları, ADR-0009'daki gibi doğrulayıcıdan ve boşta kapısından geçen (skorlanan) pencerelerle yapıldı.

**Belgelere etkisi.** Öğren ve izle katmanı, sınıflandırıcının zayıf genellediği motorlarda ölçülen bir iyileşme
sağlamadı; README / LIMITATIONS bunu böyle yazar. Katman sınıflandırıcının kararını değiştirmez; varsayılanlar ve
jüri yolu değişmedi.
