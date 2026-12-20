## 4. Sonuçlar ve bilimsel bulgular

Gerçek T3 Gemstone O1 kartında ölçülen sayılar yalnızca 4.1'deki O1 sütununda, 4.8'de ve 4.11'deki uçuş dökümünün
O1 sütunundadır; bunlar
2026-12-11 ve 2026-12-14'te organizatörün uzaktan erişim kartında alınmıştır (`benchmarks/o1_2026-12-11/`,
`benchmarks/o1_2026-12-14/`). Diğer tüm sayılar O1 dışıdır. 4.1 model dondurulduktan sonra test verisinden, 4.2–4.3 doğrulama bölmesinden gelir; 4.4–4.6'da her
sayının hangi bölmeden geldiği ayrıca belirtilmiştir. 4.7, UAV-FD dışındaki bir veri setinde (DronePropA) yapılan
sıfır atış dış doğrulamadır; 4.9–4.11, test verisine dokunmadan yapılan alan içi istatistiksel sağlamlık
çalışmalarıdır (4.11'deki uçuş dökümü yalnızca mevcut test tahmin dosyalarını okur).

### 4.1 Final test sonuçları

Dondurulmuş model (`tmn-w-375hz-dcyf-sev-v2`, `model/manifest.json`) resmî `olcum/calistir.py` ile `test-seti/`
üzerindeki 480 pencerede değerlendirildi. Sınıflandırma yolu ilk final model v1 ile bit düzeyinde aynıdır
(`docs/BENCHMARKS.md`).

| Metrik | ARM64 sunucu, CPU FP32 | x86 TIDL INT8 emülasyonu | O1 (TIDL, C7x/MMA) |
|---|---|---|---|
| Gerçek veri macro F1 (320 örnek; normal ↔ titreşim) | 0,925 | 0,925 | 0,925 (0,924856) |
| 3 sınıf macro F1 (darbe yarı sentetik) | 0,950 (0,949951) | 0,950 (0,949904) | 0,950 (0,949904), `basarili` |
| F1 normal / titreşim / darbe | 0,927 / 0,923 / 1,000 | 0,928 / 0,922 / 1,000 | 0,928 / 0,922 / 1,000 |
| Şiddet macro F1 / doğruluk (320 gerçek örnek) | 0,802 / 0,834 | 0,789 / 0,825 | 0,789 / 0,825 |
| Yalnızca model çıkarımı: FPS | 7599,6 | 422,2 (emülasyon süresi; C7x hızı değildir) | 538,7 |
| Yalnızca model çıkarımı: ort. / p95 gecikme (ms) | 0,103 / 0,124 | 2,31 / 2,81 (emülasyon süresi; C7x hızı değildir) | 1,47 / 1,54 (hedef ≤ 10 ms) |
| `tidl_aktif`; TIDL ↔ CPU argmax uyumu | 0; — | 1; 0,983 | 1; 0,983 (aynı kartta) |

Kaynak: `benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json`,
`benchmarks/final_test_2026-12-10_v2/x86_tidl_emulasyon_sonuc.json`, O1:
`benchmarks/o1_2026-12-11/resmi_calistir/ozet.json` (internetsiz; kurulum 3,51 s, çalıştırma 8,81 s). Gecikme ve FPS önişlemeyi içermez; batch 1,
tek iş parçacığıdır. x86 emülasyon süresi C7x hızını göstermez (`docs/BENCHMARKS.md`).

**Belirsizlik.** Wilson %95 güven aralıkları: 3 sınıf doğruluk 456/480 = 0,950 (0,927–0,966); sınıf duyarlılıkları
normal 153/160 (0,912–0,979), titreşim 143/160 (0,836–0,933), darbe 160/160 (0,977–1,000)
(`benchmarks/guven_araliklari.json`, `python -m training.confidence_intervals`). Pencereler örtüşür (adım 32 / 128)
ve yalnızca 4 test uçuşundan gelir; bu aralıklar bağımsız örnek varsayar ve gerçek belirsizliği olduğundan dar
gösterir. Gerçekçi belirsizlik için bir-motor-dışarıda aralığına bakılmalıdır: gerçek veri F1 ortancası resmî
tanımla 0,5624 (0,3742–0,7440); test değeri bu aralığın üstündedir (Bölüm 4.9).

INT8 emülasyonu ile FP32 arasındaki macro F1 farkı yaklaşık 0,00005'tir; pencere bazında karar uyumu 0,983'tür
(`tidl_cpu_argmax_uyumu`, `x86_tidl_emulasyon_sonuc.json`). Bu, H3 hipotezini (INT8 kuantalama başarımı korur)
emülasyon düzeyinde ve gerçek O1'de destekler (kartta macro F1 0,949904, aynı kartta CPU ile karar uyumu 0,983). Şiddet başlığında INT8 kaybı daha büyüktür (1,3 puan,
`docs/BENCHMARKS.md`).

![Test karışıklık matrisi](rapor/karisiklik_matrisi.png)

*Şekil 4: Test seti karışıklık matrisi (ARM64 CPU FP32). Satırlar gerçek sınıf: normal 153/7/0, titreşim 17/143/0, darbe 0/0/160 (`docs/EXPERIMENTS.md`).*

Hataların tamamı normal ile titreşim arasındadır; baskın hata, titreşim penceresinin normal sayılmasıdır
(titreşim duyarlılığı 0,894, `recall_abnormal_vibration`).

**Darbe F1 değeri 1,000 neden bir üst sınırdır?** Darbe sınıfı yarı sentetiktir: gerçek uçuş penceresine modellenmiş
yarım sinüs şok (1,5–8 g, 3–25 ms) eklenerek üretilmiştir (`docs/DATASET_CARD.md` §4.4). Eğitim ve test darbeleri aynı
üreteçten gelir; bu nedenle model üretecin imzasını tanıyor olabilir. Ayrıca test setindeki 160 darbe örneğinin
66'sının taban penceresi sette gerçek örnek olarak da yer alır (`docs/DATASET_CARD.md`). Gerçek çarpışma kayıtlarına
genelleme kanıtlanmamıştır (`docs/LIMITATIONS.md` md. 2). Bu yüzden 3 sınıf macro F1 (0,950) iyimser bir değerdir;
gerçek verideki başarımı yalnızca 0,925 olan gerçek veri macro F1'i gösterir.

### 4.2 Hipotezler

**H1 (küçük CNN klasik yöntemleri geçer): yalnızca alan içi doğrulama bölmesinde destekleniyor; bir-motor-dışarıda
çapraz doğrulamada fark yok (4.11).** Doğrulamada en iyi klasik yöntem RandomForest (6 eksen,
84 öznitelik) 0,847 macro F1 verdi (`benchmarks/dogrulama_2026-12-09/hipotezler_h2_h5.json`; büyüklükler eklenmiş
112 öznitelikle 0,835); lojistik regresyon 0,812, eşik kuralları ≤ 0,652
(`benchmarks/dogrulama_2026-12-09/klasik_yontemler.json`). TinyMotionNet (E03) 0,982, montaja dayanıklı seçilen
E08yfw 0,919'dur (`deneyler_dogrulama_ozeti.json`, `docs/EXPERIMENTS.md`). Fark
esas olarak normal ↔ titreşim ayrımından gelir.

**H2 (çok eksen alt kümelerden iyidir): destekleniyor (RandomForest ile).** 6 eksen 0,847 > yalnız ivme 0,826 >
tek eksen 0,766 > yalnız jiroskop 0,728 ≈ büyüklükler 0,729 (`benchmarks/dogrulama_2026-12-09/hipotezler_h2_h5.json`).

**H5 (rastgele pencere bölmesi başarımı şişirir): destekleniyor.** Test dışı 14 uçuşta, ikili görevde, 5 katlı çapraz
doğrulama ile (katlar dışı tahminler birleştirilerek hesaplanan macro F1) RandomForest 0,946 → 0,641, küçük CNN
(8-16-32) 0,959 → 0,775 düştü (`hipotezler_h2_h5.json`). Bu bulgu, tüm
deneylerde uçuş bazlı bölme kullanılmasının gerekçesidir.

![Rastgele ve uçuş bazlı bölme](rapor/h5_bolme.png)

*Şekil 5: Rastgele pencere bölmesi ile uçuş bazlı bölmenin karşılaştırılması (H5; doğrulama, test dışı uçuşlar).*

*(Yöntem karşılaştırmasının figürü için bkz. Şekil 1.)*

### 4.3 Ablasyonlar

Tümü doğrulama macro F1, 3 tohum ortalaması ± standart sapma
(`benchmarks/dogrulama_2026-12-09/deneyler_dogrulama_ozeti.json`).

| Deney | Değişiklik | Val macro F1 |
|---|---|---|
| R100 | TinyMotionNet, 100 Hz | 0,686 ± 0,004 |
| E02 | 2 katmanlı hafif CNN | 0,946 ± 0,006 |
| E03 | TinyMotionNet 16-32-64, 375 Hz | 0,982 ± 0,004 |
| E03np | Havuzlamasız (tek tohum) | 0,975 |
| E04 | Dar ağ 8-16-32 (2.723 parametre) | 0,967 ± 0,007 |
| E05dc | İvmede pencere içi DC çıkarımı | 0,987 ± 0,002 |
| E06 | Artırımsız | 0,979 ± 0,003 |
| E07 | Tam SO(3) döndürme artırımı | 0,747 ± 0,028 |
| E07dc | DC çıkarımı + SO(3) | 0,855 ± 0,023 |
| E08yf | DC çıkarımı + yaw/ters artırımı | 0,892 ± 0,012 |
| E08yfw | E08yf, geniş ağ 24-48-96 (seçilen) | 0,919 ± 0,009 |

İki bulgu öne çıkar. Birincisi, örnekleme hızı belirleyicidir: rotorun 1× bileşeni ≈100–108 Hz'dedir ve 100 Hz'de
(Nyquist 50 Hz) kaybolur (`docs/EXPERIMENTS.md`). İkincisi, dar ağ (E04) E03 parametrelerinin yaklaşık dörtte biriyle (2.723 / 9.795, `deneyler_dogrulama_ozeti.json`)
E03'e 1,5 puan yakındır; kapasite darboğaz değildir. Montaj dayanıklılığı için yapılan artırımlar düz montaj
skorunu düşürür; E08yfw, ADR-0007 uygunluk şartı gereği (ters montaj ve yaw/ters altında macro F1 ≥ 0,90; 3 tohum
ortalaması) düz montajda daha yüksek olan E05dc yerine seçildi. E08yfw bu koşullarda 0,914 / 0,915, E05dc ise
0,626 / 0,721 verdi (`docs/adr/0007-mounting-constrained-robustness.md`, `docs/EXPERIMENTS.md`).

### 4.4 Hasar şiddeti başlığı (ADR-0008)

Dondurulmuş gövdenin 96 boyutlu çıkışı üzerine ayrı bir şiddet başlığı (yok / hafif / ağır) eğitildi. Doğrulamada
mlp32 0,813 ± 0,004, doğrusal başlık 0,812 ± 0,002, bant enerjisi + lojistik regresyon tabanı 0,583 verdi
(`benchmarks/dogrulama_2026-12-09/hasar_siddeti_secim.json`). Ön kayıtlı tek seferlik test (M4 + NO_FAULT5/6,
n = 682) sonucu macro F1 **0,801**, doğruluk 0,834'tür
(`benchmarks/dogrulama_2026-12-09/hasar_siddeti_test_tek_sefer.json`). Baskın hata, ağır hasarın hafif
sayılmasıdır (187 ağır örneğin 60'ı); FAULT_M4_10 uçuşunda doğruluk 0,679'a düşer (Wilson %95 GA 0,609–0,742;
FAULT_M4_5 0,804, 0,734–0,859; `benchmarks/guven_araliklari.json`). Şiddet etiketleri uçuş
kimliğinden türetildiği için başlık, hasar düzeyiyle birlikte uçuşa özgü koşulları da öğreniyor olabilir.

### 4.5 Olay düzeyinde değerlendirme ve alarm kalıcılığı (ADR-0015, ADR-0016)

Pencere düzeyindeki 0,950, sahadaki yanlış alarm sıklığını göstermez. Önceden yazılmış protokolle dondurulmuş
izleyici gerçek test uçuşlarında tek sefer çalıştırıldı. Arıza başlangıcı, aynı bölmeden sağlam ve arızalı iki
gerçek uçuşun 0,2 s çapraz geçişle eklenmesiyle oluşturuldu; geçiş yapaydır
(`benchmarks/dogrulama_2026-12-09/olay_duzeyi_test.json`).

| Ölçü (test uçuşları, O1 değil) | Eski ayar (giriş 2 pencere) | Yeni varsayılan (giriş 6 pencere) |
|---|---|---|
| Sağlam uçuşlarda yanlış alarm bölümü (117,2 s) | 8 (tam Poisson %95 GA 3,45–15,76) | 3 (0,62–8,77; saatte ≈19–269) |
| Sağlam uçuşta ANOMALY'de geçen süre | %3,3–3,6 | %1,1 |
| Arızalı uçuşlarda 2 s sonrası ANOMALY oranı | 0,896 / 0,996 | 0,803 / 0,990 |
| Eklenmiş başlangıç tespiti | 4/4, 0,32–0,52 s | 4/4; %10 hasar 0,66–0,77 s, %5 hasar 4,70–4,93 s |

Yeni ayar yalnızca eğitim ve doğrulama uçuşlarıyla, önceden yazılmış kuralla seçildi ve test çalıştırılmadan
önce varsayılan yapıldı (`alarm_kaliciligi_secim.json`; seçim verisinde ortanca gecikme 0,80 s). Testte
yanlış alarm yaklaşık %60 azaldı, ancak hafif hasarda tespit belirgin biçimde gecikti. Seçim verisindeki gecikme
teste tam taşınmadı (ortanca 2,74 s ↔ 0,80 s). Bu bir genelleme açığı olarak raporlanır
(`alarm_kaliciligi_test.json`).

Aralıklı kararları biriktirmek için önceden kaydedilen "n pencerenin k'sı" oylama kuralı (ADR-0017) eğitim ve
doğrulamada mevcut kuraldan iyi çıkmadı: hızlı adaylar yanlış alarm üretti, diğerleri eşit kaldı. Kural gereği
test çalıştırılmadı (`alarm_oylama_secim.json`). Hafif hasardaki gecikmeyi azaltmak, aralıklı karar üreten ek
veri gerektirir. Katlar dışında (modelin eğitimde görmediği uçuşlarda) aynı (6, 3) kuralı 3,44 dakikalık sağlam
akışta 29 yanlış alarm bölümü vermiştir; seçim verisindeki 0 bölüm iyimserdir (Bölüm 4.9).

### 4.6 Olumsuz ve eşik altı sonuçlar

- **Arızalı motorun konumu (ADR-0011): eşik altı.** Şiddetler arası iki katlı protokolde CNN ortalaması 0,561,
  lojistik regresyon 0,527'dir; ön kayıtlı eşik 0,6, şans düzeyi 0,20 (`benchmarks/dogrulama_2026-12-09/ariza_izolasyonu.json`).
  Kural gereği ürüne eklenmedi, sınırlama olarak raporlanır.
- **Erken uyarı öncü süre sağlamadı.** Sentetik kademeli bozulma vekilinde (bozulma 60 s'de başlar) bozulma
  başladıktan sonraki ilk ANOMALY 92,07 s'de, sağlık uyarısı 94,89 s'de geldi; yani uyarı alarmdan sonradır (`benchmarks/dogrulama_2026-12-09/izleme_gercek_ucus_akislari.json`).
  Veri setinde gerçek kademeli bozulma uçuşu yoktur.
- **Karışık hassasiyet anlamlı kazanç getirmedi.** x86 emülasyonunda, 172 gerçek doğrulama penceresinde CPU FP32
  ile şiddet argmax uyumu INT8 0,936, şiddet katmanları 16-bit 0,942, gövdenin son katmanlarıyla 16-bit 0,948'dir;
  fark en fazla 2 penceredir.
  INT8 korundu (`benchmarks/dogrulama_2026-12-09/tidl_karisik_hassasiyet.json`).
- **Masa ortamına aktarım.** Seçilen model sentetik "masada duran kart" vekilinin 400/400 penceresini titreşim
  olarak sınıflar; durağan durumda NORMAL kararı kural tabanlı boşta kapısından gelir
  (`benchmarks/dogrulama_2026-12-09/dayaniklilik.json`, `docs/LIMITATIONS.md` md. 3).
- **Oylamalı alarm fayda sağlamadı (ADR-0017).** Bkz. 4.5; test koşulmadı.
- **Başka bir drone'a sıfır atış aktarım başarısız (ADR-0018, ADR-0019).** Sınıflandırıcı şans düzeyinde (pencere AUROC
  0,475 / 0,481; sensör zinciri eşlendiğinde 0,449); ayrıntı 4.7'dedir.
- **Gerçek O1'de TIDL hız ya da CPU kazancı sağlamadı.** Ayrıntı 4.8'dedir.
- **Test başlığı LOMO aralığının üstünde; OOF'ta bütçeye uyan alarm kuralı yok (ADR-0020).** Ayrıntı 4.9'dadır.

### 4.7 Dış doğrulama: DronePropA (ADR-0018, sıfır atış)

Protokol veri indirilmeden önce yazıldı (`docs/adr/0018-external-validation-dronepropa.md`). Dondurulmuş model
ve izleme katmanları, hiçbir eğitim ya da ayar yapılmadan başka bir dört rotorlu araçta (Quanser QDrone 2;
kenar kesiği, çatlak ve yüzey kesiği arızaları, 3 şiddet) çalıştırıldı. Alt küme: drone 1, hız SP1, 5 yörünge,
60 dosya; CPU FP32. Veri: DronePropA, CC BY 4.0 (Kaynakça 6). Bu bir O1 ölçümü değildir ve UAV-FD test
uçuşlarını kullanmaz.

| Ölçü | IMU 1 | IMU 2 |
|---|---|---|
| Sınıflandırıcı, pencere AUROC (sağlam ↔ arızalı) | 0,475 | 0,481 |
| Sınıflandırıcı, dosya AUROC | 0,511 | 0,329 |
| Sağlam pencerelerde anomali kararı (pencere havuzlu) | 0,725 | 0,573 |
| Sağlam uçuşlarda ANOMALY bölümü (919 s) | 15 | 15 |
| Öğren ve izle, havuzlanmış AUROC (skor/eşik) | 0,591 | 0,579 |

Kaynak: `benchmarks/dis_dogrulama_dronepropa.json` (ilk çalıştırma ekrana yazdırma satırında çöktü, sonuç
görülmeden düzeltilip `--after-crash` ile yeniden çalıştırıldı; dosyada kayıtlıdır).

Sınıflandırıcı bu araçta şans düzeyindedir ve sağlam uçuşun büyük kısmını anomali sayar. Etiketsiz "öğren ve
izle" katmanı şansın biraz üstündedir ama zayıftır.

**Çekince ve sensör zinciri eşlenmiş tekrar (ADR-0019).** İlk deneyde DronePropA'nın 1 kHz IMU sinyali yalnızca
kenar örtüşmesi süzgeciyle 375 Hz'e indirilmişti; eğitim verisindeki uçuş kontrolcüsü süzgeci (ivme 20 Hz,
jiroskop 46 Hz) uygulanmamıştı. Bu yüzden sonuç platform farkını girdi zinciri farkından ayıramıyordu. Ayrı bir ön
kayıtla (SP2 verisi indirilmeden önce commit edildi) deney, eğitim zinciriyle eşlenmiş girdiyle, hiç dokunulmamış
SP2 onay setinde (60 dosya) ve ikincil olarak SP1'de tek sefer tekrarlandı
(`docs/adr/0019-external-validation-matched-chain.md`, `benchmarks/dis_dogrulama_dronepropa_v2.json`).

| Ölçü (pencere AUROC; CPU FP32, O1 değil) | SP2 IMU 1 | SP2 IMU 2 | SP1 IMU 1 |
|---|---|---|---|
| İvme AC RMS / UAV-FD sağlam: ham → eşlenmiş zincir | 8,41 × → 0,90 × | 15,22 × → 0,78 × | 7,29 × → 0,80 × |
| Sınıflandırıcı, eşlenmiş zincir (A2) | **0,449** | 0,409 | 0,433 |
| Sınıflandırıcı, AdaBN tarzı yeniden standartlaştırma (A3, ham) | 0,580 | 0,591 | 0,478 |
| Öğren ve izle, doğal hız + harmonik, çok tekrardan (B5) | 0,894 | 0,812 | 0,643 |
| Öğren ve izle, değiştirilmemiş ADR-0018 yöntemi (B1) | 0,846 | 0,777 | 0,591 |

Girdi genliği UAV-FD düzeyine indirildiğinde de sınıflandırıcı şans düzeyindedir ve sağlam pencerelerin 0,969'unu
anomali sayar. Önceden yazılan kurala göre **"platform sınırı" yargısı savunulabilir:** başarısızlık yalnızca
eşlenmemiş zincirden gelmez. "Öğren ve izle" SP2'de 0,74–0,90 AUROC verir ve ön kayıtlı S2 kuralını geçer, ama bu
etiketsiz uyarlamanın kanıtı sayılmaz: değiştirilmemiş yöntem de SP2'de 0,846 verir, aynı yöntem SP1'de kuralı
geçemez (0,643) ve SP2'de arızalı uçuşların sağlam tekrarlardan farklı oturumda kaydedilmiş olması dışlanamaz.
Sabit eşikte arıza yakalama düşüktür (≤ %29). Sonuç: model ve izleme katmanları başka bir platforma doğrudan
taşınamaz; yeni bir platformda o platformun verisiyle uyarlama gerekir (ADR-0012 araçları).

### 4.8 Gerçek O1 kartında ölçümler (2026-12-11, 2026-12-14)

Ölçümler organizatörün uzaktan erişim laboratuvarındaki bir T3 Gemstone O1 kartında (TI AM67A / J722S; Ubuntu
22.04.5, çekirdek 6.12.24-ti, `t3-gem-o1-edgeai` 11.0-3, ONNX Runtime 1.15.0) yapılmıştır. Edge AI paketi kartta
yoktu; oturumda `apt` ile kuruldu ve kart bir kez yeniden başlatıldı. Kart masada hareketsizdi; uzakta olduğu için
fiziksel uyarım verilemedi. Jüri modeli değiştirilmedi. Kaynak: `benchmarks/o1_2026-12-11/README.md`.

| Ölçüm | TIDL (C7x/MMA) | CPU (Cortex-A53, 1 iş parçacığı) | Kaynak |
|---|---|---|---|
| Model tek başına, ort. / p99 (2000 tekrar) | 1,37 / 1,77 ms | 1,06 / 1,29 ms | `oturum_olcumleri/benchmark_*.txt` |
| Tepe RSS (model tek başına) | 58,0 MB | 50,1 MB | aynı |
| Tüm işlem hattı, pencere başına (aşama profili) | 13,3 ms | 13,0 ms | `oturum_olcumleri/profile_*.json` |
| Süreç CPU kullanımı, 30 s canlı (tek çekirdeğin yüzdesi) | %44,1 | %40,9 | `cpu_kullanimi.json` |

**Dürüst bulgu: bu modelde hızlandırıcı kazanç sağlamaz.** ≈24 bin parametrelik (ONNX), tek pencerelik bir modelde
TIDL'e veri aktarma ve çağrı maliyeti hesaplamanın kendisinden büyüktür; TIDL, CPU'dan hızlı değildir ve CPU yükünü
de azaltmaz. Tüm hattın büyük kısmı modelden değil izleme katmanlarından gelir (TIDL profilinde yenilik denetimi
2,8 ms, spektrum 2,5 ms, doğrulama 1,9 ms, çıkarım 1,7 ms). Gecikme hedefi (≤ 10 ms) iki arka uçta da karşılanır;
tüm hat 85,3 ms'lik pencere bütçesinin ~%16'sını kullanır. TIDL, yarışmanın hızlandırıcı kullanımı koşulu için
kullanılır; hız, CPU ya da ölçeklenebilirlik kazancı iddia edilmez. Ön kayıtlı, eğitilmemiş ölçekleme sondaları
2026-12-15'te O1'de bunun nedenini gösterdi: TIDL çağrı başına ~1 ms'de neredeyse sabittir ve batch 1'de ancak
pencere başına ~1,6 MMAC'tan itibaren CPU'yu geçer; jüri modeli (~0,94 MMAC) bu noktanın altındadır (Bölüm 4.12).
Bu genişlikte eğitilen modeller ise ön kayıtlı INT8 uyum kuralını geçemedi (ADR-0026, Bölüm 4.12 (D)).

| Ölçüm (gerçek O1, TIDL) | Sonuç | Kaynak |
|---|---|---|
| Gerçek ICM-20948, 3 s ham okuma | 1125 örnek, 375,0 Hz, 0 kayıp, 0 okuma hatası; örnek aralığı medyan 2,67 ms, en çok 3,78 ms; `az` = −9,71 m/s² (eğitimle aynı işaret) | `imu_ilk_okuma.txt` |
| 25 s canlı izleme | 234/234 pencere "boşta", alarm 0, 374,8 Hz, uçtan uca p95 10,8 ms, RSS 58,4 MB | `oturum_olcumleri/live_rest_ozet.json` |
| Öz-test tepkisi (x / y / z) | İvme 442,8 / 436,8 / 532,5 mg (gürültü ~1,2 mg); jiroskop 111,2 / 130,8 / 150,7 dps (gürültü ~0,09 dps) | `oturum_olcumleri/selftest.json` |
| Demo provası (öz-test uyarımı) | Cihaz anomalisi 8 Hz kare dalgada 0,92 s, 3 Hz'de 0,60 s; kapanınca 0,63 / 0,88 s'de bitti; 50 ms darbe yakalanmadı (6 pencere kuralı); dinlenmede yanlış cihaz-anomalisi bölümü 0; sınıflandırıcı etiketi dinlenme pencerelerinin 105/530'unda `abnormal_vibration` | `oturum_olcumleri/rehearsal_ozet.json` |
| Servis + MAVLink, 60 s | 679 pencere, yeniden başlama 0, sağlık 100; yerel UDP alıcısı 1195 MAVLink v2 çerçevesi (HEARTBEAT 58), gönderim hatası 0 | `servis_mavlink/` |
| 15 dk dayanıklılık | 10.546 pencere; etkin 372,0 Hz; çıkarım dakika başına 1,73–1,75 ms; RSS sabit 59,8 MB; yanlış anomali alarmı 0; **255 pencere (%2,4) `timestamp_gap`** | `dayaniklilik_15dk/ozet.json` |

Öz-test tepkisi kart dışı simülasyonun varsayılan değerinin (100 mg) yaklaşık 4–5 katıdır; demo, yazılım enjeksiyonu
yerine sensörün kendi öz-testiyle yapılabilir. 15 dakikalık testte geçersiz pencerelerin tamamı zaman damgası
boşluğundandır: sürücü sensörü donanım FIFO'su olmadan zamanlayıcıyla yoklar, Linux süreci kısa süre beklettiğinde
örnekler kaçar. Doğrulayıcı bu pencereleri doğru biçimde geçersiz sayar ve sistem alarm yerine SENSOR_INVALID'e
geçer; ancak bu kayıp, sentetik kaynakla yapılan kart dışı uzun süreli testlerde görülemezdi. Düzeltme olarak
isteğe bağlı donanım FIFO okuma kipi eklendi; 2026-12-14'te kartta 240 s'lik testte geçersiz pencere 0 (2812 pencere,
376,6 Hz; `benchmarks/o1_2026-12-14/OZET.md`). O gün varsayılan `poll` kaldı; FIFO ile 15 dakikalık test yapılmadı.
2026-12-17'de yoklama kipi 45,9 dk dinlenmede pencerelerin %4,0'ını geçersiz kıldı
(`benchmarks/o1_2026-12-17/OZET.md`); bunun üzerine 2026-12-18'de varsayılan `fifo` yapıldı (ADR-0034), ama ön kayıtlı
kart kabul protokolü aynı gün KALDI: ADR-0029 kapısının FIFO ile yeni koşusunda "sonra" dinlenme fazında 1 FIFO tampon
sıfırlaması oldu (geçersiz pencere 0; K3 sıfırlamayı alarm sayar), 30 dakikalık FIFO dinlenme öğren-izle koşusu ise
geçti (21.093 pencerede geçersiz 0, anomali 0, 375,60 Hz, 4 FIFO sıfırlaması; `benchmarks/o1_2026-12-18/OZET.md`).
Ön kayıt gereği varsayılan `poll`'a geri alındı, FIFO isteğe bağlıdır. Kayıtlı kanıtla `poll` aynı protokolü daha
geniş farkla geçemez; 30 dakikalık FIFO koşusu kartta şimdiye kadarki en güçlü dinlenme kanıtıdır. Aynı oturumda
teslim demo videosu (v2, https://youtu.be/hIH9HSZU5as) FIFO açıkça seçilerek çekildi: kanıt paneli `denetim: TAMAM`,
562 pencerede geçersiz 0, ortalama çıkarım 1,75 ms, cihaz anomalisi 8 Hz öz-test uyarımı açıldıktan 0,28 s sonra,
uyarım kapanınca bitti (`benchmarks/o1_2026-12-18/demo_cekim/`).
Oturumda ayrıca oturum betiğinin resmî betik çıktısını takım klasörünün içine yazdığı bir hata
bulundu ve düzeltildi; düzeltilmiş betik aynı oturumda `basarili` verdi.

**2026-12-14 oturumu** (aynı tür uzaktan erişim kartı; `benchmarks/o1_2026-12-14/OZET.md`):

| Ölçüm (gerçek O1) | Sonuç | Kaynak |
|---|---|---|
| `main`'in temiz klonundan resmî `kontrol.py` + `calistir.py` (TIDL) | `basarili`, macro F1 0,9499 (0,949904), gerçek veri macro F1 0,9249, `tidl_aktif=1`, `commit_disi_degisiklik: false`; FPS 533,8, ort. / p95 1,48 / 1,57 ms, tepe RSS 60,9 MB | `resmi_calistir_temiz/ozet.json` |
| FIFO okuma kipi, 240 s hareketsiz | 2812 pencere, geçersiz 0, etkin 376,6 Hz, yanlış alarm 0, çıkarım ort. / p99 1,83 / 2,99 ms, RSS 59,4 MB | `dayaniklilik_fifo/` |
| Model tek başına, p50 / p99, boşta (`tidl_perf.py`) | TIDL 1,20 / 3,23 ms; CPU 0,89 / 1,15 ms | `tidl_perf/tidl_perf.json` |
| Aynısı, 3 yük süreciyle çekirdekler meşgul | TIDL 1,27 / 1,56 ms; CPU 1,05 / 6,24 ms; süreç CPU'su / çağrı 0,73 ↔ 1,11 ms (bu oturum; ertesi gün tekrarlandı, aşağıda; kazanç iddiası değildir) | aynı |
| Önceki demo videosunun çekimi, FIFO + öz-test (`take_193452`, 64 s; teslim videosu 2026-12-18 çekimidir, aşağıda) | Geçersiz pencere 0 / 609; cihaz anomalisi 8 Hz'de 0,29 s, 3 Hz'de 0,28 s sonra; dinlenmede cihaz alarmı yok | `demo_cekim/` |

Yük altındaki yalıtılmış üstünlük (p99 ve çağrı başına süreç CPU'su) ertesi gün ADR-0025 oturumunun jüri modeli
satırında da görüldü (p99 1,54 ↔ 5,60 ms; süreç CPU'su / pencere 0,74 ↔ 1,03 ms;
`benchmarks/o1_2026-12-15/tidl_olcekleme/OZET.md`). Canlı hatta (2026-12-17, ADR-0031, yük altında varsayılan hücre)
ise çıkarım p99 TIDL 3,61 ↔ CPU 2,44 ms ve toplam süreç CPU payı %29,5 ↔ %29,6 ölçüldü
(`benchmarks/o1_2026-12-17/rt_yuk/OZET.md`); yani C7x canlı hatta ne gecikme ne CPU payı kazancı göstermedi.

### 4.9 Alan içi istatistiksel sağlamlık (ADR-0020; test verisine dokunulmadı)

Protokol sonuçlardan önce yazıldı (`docs/adr/0020-in-domain-statistical-rigour.md`); test uçuşları ve `test-seti/`
hiçbir analizde yüklenmedi, çalışma zamanı varsayılanları değişmedi. Bütçe kuralı gereği bu bölümdeki analizler
yalnızca tohum 1 ile koştu. LOMO sınıflandırma için tohum 2 ve 3 sonradan koşuldu (Bölüm 4.11, ADR-0022 (B));
OOF alarm ve LOMO şiddet analizleri tek tohumdur. Kaynak: `benchmarks/dogrulama_2026-12-12/`.

**(a) Bir-motor-dışarıda çapraz doğrulama (LOMO).** Her katta bir motorun iki arızalı uçuşu ve bir sağlam uçuş
dışarıda bırakıldı (`lomo_cv.json`).

| Dışarıdaki kat | Gerçek veri F1, resmî | Gerçek veri F1, 2 sınıf [uçuş bloğu %95] | 3 sınıf F1 |
|---|---|---|---|
| M1 + NO_FAULT1 | 0,4807 | 0,4807 [0,4288–0,5272] | 0,6530 |
| M2 + NO_FAULT2 | 0,3742 | 0,5613 [0,5164–0,6097] | 0,7055 |
| M3 + NO_FAULT4 | 0,5624 | 0,8437 [0,7983–0,8831] | 0,8944 |
| M5 + NO_FAULT3 | 0,7440 | 0,7440 [0,7222–0,7629] | 0,8279 |
| M6 + NO_FAULT1 | 0,7399 | 0,7399 [0,6712–0,7969] | 0,8263 |

Resmî tanımla ortanca 0,5624 (0,3742–0,7440), 2 sınıf görünümüyle ortanca 0,7399 (0,4807–0,8437). Resmî tanımda tek
bir gerçek pencere "darbe" denirse ortalamaya 0 değerli bir darbe F1'i girer; bu yüzden 2 sınıf görünümü de verilir.
**Test değeri 0,9249 iki görünümde de aralığın üstündedir:** test motoru M4 elverişli görünür ve başlık sayısı
beklenen genellemeyi iyimser gösterir. Uçuştan uçuşa değişkenlik de büyüktür: NO_FAULT1, dışarıda bırakıldığı iki
katta da yalnızca ~%45 doğru sınıflanmıştır.

**(b–g) Diğer analizler.**

- **Kesin aralıklar** (`guven_araliklari.json`, yeniden çalıştırma yok): testte (6, 3) kuralıyla 3 yanlış alarm
  bölümü, saatte 92,2 [19,0–269,3]; pencere bootstrap gerçek veri F1 0,9249 [0,8937–0,9529], bağımlı pencereler
  bağımsız sayıldığı için iyimser (dar).
- **Katlar dışı alarm kuralı** (`alarm_oof_secim.json`): 3,44 dk sağlam akışta mevcut (6, 3) kuralı 29 yanlış alarm
  bölümü verir (saatte 506,3); seçim verisinde 0'dı. Fark, ADR-0016 seçim yanlılığının doğrudan ölçüsüdür. 58 adayın
  hiçbiri sıfır bölüm bütçesini sağlamadı; varsayılan değişmedi. Kanıt biriktiren EWMA (λ 0,1) 3 bölüm ve 0,54 s
  ortanca gecikmeyle daha iyi bir takas gösterir, ama yalnızca 3,44 dakikaya dayanır. Üç tohumlu tekrar (ADR-0024)
  bu üstünlüğün bütçeye yetmediğini gösterdi (Bölüm 4.12).
- **Öğren-izle eşiği** (`ogren_izle_esik.json`): mevcut ×1,5 eşiği oturumlar arasında 8,29 dakikada 22 yanlış alarm
  verir; bütçeye uyan ×2,0 arızalı alarm oranını 0,3866'dan 0,0529'a düşürür. CUSUM aynı bütçede 0,2739 verir
  (öneri; çalışma zamanı değişmedi).
- **Darbe stres testi** (`darbe_stres.json`, doğrulama pencereleri): eğitimde olmayan kısa biçimlerde tespit
  0,9675–1,0; uzun tümsekte (40–100 ms) 0,88; jiroskop tepkisi genlikle ölçeklenince %50 tespit 0,683 g. Gerçek
  pencerelerde yanlış "darbe" normal 0/954, titreşim 2/2932.
- **Şiddet karıştırıcıları** (`siddet_kontrolleri.json`): üç sağlam uçuş gömmeden dengeli doğruluk 0,7219 ile ayrılır
  (şans 0,333); şiddet başlığı uçuş kimliğinden ayrıştırılamadı. LOMO şiddet ortancası 0,5724 (tohum 1); üç tohumla
  (ADR-0033, `benchmarks/dogrulama_2026-12-16/siddet_lomo_3tohum/`) tohum ortalamalarının ortancası 0,5524, kat
  ortalamaları 0,3308–0,8416, tohumlar arası en büyük kat aralığı 0,1363; test 0,802 üst uçta (yalnızca M3 katı aşıyor).
- **DLPF öykünmesi** (`dlpf_taramasi.json`, kart ölçümü değil): eğitim süzgeci yerine mevcut DLPF ayarı konunca gerçek
  veri F1 0,8938 → 0,7900; daha dar ayarlar (DLPFCFG 4–6) 0,46–0,62. Kartta titreşim altında karşılaştırılmalıdır.
  Eğitim süzgecini yazılımda kopyalayan zincir için Bölüm 4.12'ye bakınız (ADR-0023, v2: ADR-0027).
- **Boşta kapısı marjı** (`bosta_kapisi_marj.json`, sentetik): sınıflandırıcı tek başına tüm hücrelerde %100 titreşim
  der; boşta kapısı 25–35 Hz'de 0,15–0,2 m/s² genlikte bozulur. Gerçek O1'nin masasında bozulmadı (Bölüm 4.8).

### 4.10 Genelleme iyileştirme denemesi (ADR-0021; ön kayıtlı, test verisine dokunulmadı)

Aynı beş LOMO katında üç aday önceden kaydedildi: (A) uçuş başına etiketsiz BatchNorm uyarlaması (AdaBN), (B) uçuş
düzeyi artırım (kazanç, zaman ölçekleme, bant sınırlı gürültü), (C) mixup. Karar kuralı: gerçek veri F1 (2 sınıf)
ortancasında en az +0,05, hiçbir katta 0,05'ten fazla düşüş yok, alan içi 3 sınıf F1'de en çok 0,01 düşüş.

| Kat | Taban | (A) AdaBN | (B) artırım | (C) mixup |
|---|---|---|---|---|
| M1 | 0,4807 | 0,3189 | 0,6531 | 0,4940 |
| M2 | 0,5613 | 0,2815 | 0,6170 | 0,5165 |
| M3 | 0,8437 | 0,4245 | 0,8342 | 0,8294 |
| M5 | 0,7440 | 0,2960 | 0,7342 | 0,7631 |
| M6 | 0,7399 | 0,3507 | 0,7707 | 0,7329 |
| **Ortanca** | **0,7399** | 0,3189 | 0,7342 | 0,7329 |

Üç aday da kuralı geçemedi; jüri modeli değişmedi. (B) en kötü iki katı belirgin iyileştirdi ama ortancayı
yükseltmedi. AdaBN her katta zarar verdi; keşif amaçlı bir kontrol, BatchNorm istatistikleri eğitim uçuşlarından
yeniden kestirildiğinde de aynı düşüşü gösterdi. Tek tohum (`benchmarks/dogrulama_2026-12-13/genelleme_lomo.json`).

### 4.11 Klasik taban ve tohum değişkenliği LOMO'da; test hatalarının uçuş dökümü (ADR-0022; ön kayıtlı)

**Soru:** CNN'in klasik yönteme üstünlüğü (4.2, H1) tek bir doğrulama bölmesinde gösterilmişti. Aynı beş LOMO katında
E01'in en iyi klasik modeli (RandomForest, 84 elle tasarlanmış öznitelik, hiperparametre ayarı yok) yeniden eğitildi;
ölçüler ve veri ADR-0020 ile aynı, test uçuşları kullanılmadı. Önceden yazılan kural: 2 sınıf ortancasında 0,05'ten
küçük fark "fark yok" sayılır.

| Kat | CNN tohum 1 | CNN tohum 1–3 ortalaması | RF tohum 1 |
|---|---|---|---|
| M1 | 0,4807 | 0,5059 | 0,6499 |
| M2 | 0,5613 | 0,6328 | 0,8081 |
| M3 | 0,8437 | 0,8647 | 0,7734 |
| M5 | 0,7440 | 0,7446 | 0,8835 |
| M6 | 0,7399 | 0,7327 | 0,6859 |
| **Ortanca** | **0,7399** | **0,7327** | **0,7734** |

*Gerçek veri F1, 2 sınıf görünümü, son dönem (`benchmarks/dogrulama_2026-12-14/lomo_klasik_rf.json`,
`lomo_cnn_tohum_1_3.json`).*

- **Sonuç: kurala göre fark yok** (RF − CNN = +0,0335). İkincil göstergelerin hepsi RF yönündedir: RF 5 katın 3'ünde
  önde, en kötü katta 0,6499'a karşı 0,4807; havuzlanmış katlar dışı tahminde RF 0,7969, CNN 0,6877. **Motorlar arası
  genellemede küçük CNN klasik tabandan daha iyi değildir**; H1 yalnızca alan içi doğrulama bölmesi için geçerlidir.
  CNN montaj yönüne dayanıklılık (ADR-0007) ve TIDL üzerinde tek grafik olarak çalışması için seçildi; RF'nin yön
  değişimine dayanıklılığı sınanmadı. Jüri modeli değişmedi.
- Hata türleri farklıdır: CNN arızalı uçuşları "normal" sayar (FAULT_M2_5 doğruluğu 0,0543), RF sağlam uçuşları
  "titreşim" sayar (NO_FAULT1 0,2340 ve 0,3177). NO_FAULT1 iki modelde de en zor uçuştur.
- **Tohum değişkenliği (ADR-0020 ön kaydı tamamlandı):** CNN tohum 2 ve 3 aynı tarifle eğitildi. Tohum başına ortanca
  0,7399 / 0,6846 / 0,7447, tohum ortalamalarının ortancası 0,7327; bir katta tohumlar arası fark 0,1249'a çıkıyor (M2).
  Resmî tanımla tohum ortalamalarının ortancası 0,5765 ve tohumlar arası fark bir katta 0,312'ye çıkıyor (M2: 0,3742 /
  0,6509 / 0,6862).
  Test değeri 0,9249 hiçbir tohumda ve katta aşılmıyor (en yüksek 0,8979); test başlığının iyimser olduğu yorumu
  üç tohumla da geçerli.

**Test hatalarının uçuş dökümü.** Resmî çalıştırmaların daha önce üretilmiş tahmin dosyalarından (yeni çıkarım yok;
dosyalardan hesaplanan macro F1 resmî 0,949951 ve O1 0,949904 değerlerini birebir verir) uçuş başına doğruluk
(`ucus_dokumu_test.json`):

| Test uçuşu | Gerçek pencere doğruluğu, CPU [Wilson %95] | O1 (TIDL) |
|---|---|---|
| NO_FAULT5 (normal) | 69/72 = 0,9583 [0,8845–0,9857] | 70/72 |
| NO_FAULT6 (normal) | 84/88 = 0,9545 [0,8889–0,9822] | 85/88 |
| FAULT_M4_5 (%5 hasar) | 60/76 = 0,7895 [0,6850–0,8660] | 58/76 |
| FAULT_M4_10 (%10 hasar) | 83/84 = 0,9881 [0,9356–0,9979] | 83/84 |

24 hatanın 16'sı hafif hasarlı uçuştadır: sistemin en zayıf olduğu durum hafif hasardır. 160 darbe örneği 160 ayrı
taban penceresinden gelir; 66'sının tabanı sette gerçek örnek olarak da vardır ve iki grupta da darbe doğruluğu 1,0'dır
(darbe sınıfı yarı sentetik olduğundan bu yine üst sınırdır).

### 4.12 Ön kayıtlı ek çalışmalar ve kart denetimleri (ADR-0023 – ADR-0031)

Sekiz çalışmanın protokolü sonuçlardan önce commit edildi ((F), (D)'nin olumsuz sonucundan sonra tasarlanmış bir
takiptir; onda yalnızca G1–G5 hücreleri sonuçlarından önce yazıldı). Hiçbiri test uçuşlarını ya da `test-seti/`'ni kullanmadı;
jüri modeli, `degerlendir.sh` ve çalışma zamanı varsayılanları değişmedi. (A) ve (C) için 2026-12-15'te O1'de (uzaktan
erişim kartı, kart hareketsiz, tek oturum) kart ölçümü yapıldı (`benchmarks/o1_2026-12-15/`); (B), (D), (F), (G) ve (H) yalnızca
kart dışındadır. (E) ve 2026-12-16'da eklenen (I) için 2026-12-16'da O1'de (dördüncü oturum, kart hareketsiz) kart
ölçümü yapıldı (`benchmarks/o1_2026-12-16/`); (G) ve (H)'nin kart adımları o oturumda süre nedeniyle atlandı.
2026-12-17'de (beşinci oturum, `benchmarks/o1_2026-12-17/`) (G) ve (H) kartta koşuldu, (I) yeniden koşuldu; (E)
tek deneme kuralı gereği yeniden koşulmadı. 2026-12-18'de (altıncı oturum, `benchmarks/o1_2026-12-18/`) (G) ADR-0034
kabul protokolünün parçası olarak FIFO ile yeniden koşuldu (KALDI).

**(A) Eğitim süzgecini kopyalayan sensör zinciri (ADR-0023).** Eğitim verisi ArduPilot'un 2. derece Butterworth
süzgecinden (ivme 20 Hz, jiroskop 46 Hz) geçmiştir; canlı zincir ise yonganın DLPF'sini kullanır (Bölüm 4.9). İsteğe
bağlı `--sensor-chain ardupilot-1125` yonga DLPF'sini geniş tutar, aynı süzgeci 1125 Hz'de yazılımda uygular ve
3'te 1 seyreltir (çıkış 375 Hz). Aynı "yerine koyma" öykünmesinde (doğrulama pencereleri, dondurulmuş jüri ONNX'i)
zincirsiz referans 0,8938, ön kayıtlı öykünme eşiği 0,8738'dir:

| Zincir | Gerçek veri F1 (2 sınıf) | 3 sınıf F1 | Öykünme koşulu |
|---|---|---|---|
| `dlpf` (mevcut, varsayılan; taban) | 0,7900 | 0,8596 | (taban) |
| `ardupilot-1125` | 0,9031 | 0,9348 | geçti |
| `ardupilot-375` | 0,6204 | 0,7466 | geçmedi |

*Kaynak: `benchmarks/dogrulama_2026-12-16/dlpf_zincir.json`.*

Yazılım süzgeci tasarım gereği eğitim süzgecidir; bu yüzden sonuç bir **tutarlılık denetimidir**, kart üstü doğruluk
değildir. Aynı süzgeç 375 Hz'de uygulanınca ~100 Hz'deki sızıntı yaklaşık yarıya iner (analitik kazanç ivmede
100 Hz'de 0,478) ve F1 düşer: "aynı süzgeç" yalnızca aynı örnekleme hızında aynıdır. Ön kayda göre zincir yalnızca
kart denetimi de geçerse (600 s dinlenme, CPU payı, öz-test; `scripts/board_chain_check.sh`) varsayılan olur.

**Kart denetimi (2026-12-15; olumsuz sonuç).** Aday `ardupilot-1125`, 600 s dinlenme, TIDL, FIFO okuma:

| Kural 2 denetimi | Ölçülen | Sonuç |
|---|---|---|
| geçersiz pencere 0 | 0 / 7031 | geçti |
| `fifo_resets` 0 ve `read_errors` 0 | 3 sıfırlama, 1 okuma hatası (88 örnek düştü) | **kaldı** |
| etkin hız 375 Hz ± %1 | 376,68 Hz | geçti |
| boşta oranı ≥ 0,99 | 1,00 | geçti |
| `ANOMALY` olayı 0 | 0 | geçti |
| süreç CPU'su ≤ `dlpf` + 10 puan | %68,19 ↔ `dlpf` %31,55 (+36,6 puan) | **kaldı** |
| öz-test 8 Hz, `rehearsal_summary.py` çıkış 0 | 0 (her dilimde ~0,3 s içinde cihaz anomalisi) | geçti |

*Kaynak: `benchmarks/o1_2026-12-15/sensor_chain/karar.json`.*

**Kural 2 geçmedi; varsayılan `dlpf` kalır, `ardupilot-*` zincirleri isteğe bağlıdır.** Aynı oturumdaki `dlpf`
referansında da 2 FIFO sıfırlaması ve 33 düşen örnek görüldü; 1125 Hz zincirde bunlar daha sık. Bilgi amaçlı
`ardupilot-375` dinlenmesi (180 s; kural 1'i geçmediği için aday değil) 0 sıfırlama, 0 okuma hatası ve %35,91 CPU
verdi. Öz-test basamak tepkisinde ivme t50 medyanı `dlpf` ~6,7 ms, `ardupilot-1125` ~12,1 ms, `ardupilot-375`
~13,6 ms'dir. Öykünmedeki 0,79 → 0,9031 kazancı yalnızca öykünme içi tutarlılık denetimi olarak geçerlidir.

**(B) Kanıt biriktiren alarm, üç tohum (ADR-0024; olumsuz sonuç).** ADR-0020 (c) ızgarası (58 aday: ardışık,
oylama, EWMA, CUSUM) değiştirilmeden LOMO tohum 1–3'ün katlar dışı akışlarında değerlendirildi; havuzlanmış sağlam akış
10,31 dk, bütçe 1 bölüm.

| Kural (havuzlanmış, 3 tohum) | Yanlış alarm bölümü [%95] | Saatte | Tespit (ADR-0015) / yalnız yeni alarm |
|---|---|---|---|
| Ardışık (6, 3), mevcut | 75 [58,99–94,01] | 436,5 | 29/30 / 17/30 |
| EWMA λ = 0,2, c = −1 | 18 [10,67–28,45] | 104,7 | 30/30 / 16/30 |
| CUSUM κ = 2, h = 16 (bütçeye uyan iki adaydan biri) | 1 [0,03–5,57] | 5,8 | 21/30 / 21/30 |

*Kaynak: `benchmarks/dogrulama_2026-12-16/alarm_kanit_oof.json`.*

**Hiçbir aday üç kısıtı birlikte sağlamadı;** ön kayıt gereği varsayılan (6, 3) kaldı ve olay düzeyi test
çalıştırılmadı. EWMA, aynı tespitte ardışık ailenin en iyisinden ((2, 6): 71 bölüm) yaklaşık 4 kat daha az yanlış alarm verir, ama saatte ~105 bölüm
hâlâ bütçenin çok üstündedir; bunun büyük olasılıkla kuraldan çok sınıflandırıcının motorlar arası genellemesinden
geldiğini düşünüyoruz (sınanmadı). ADR-0015 tespiti, eklenmeden önce süren bir yanlış alarmı 0 s gecikmeli tespit
sayar; EWMA'nın 30/30'unun 14'ü böyledir. Çalışma zamanı EWMA / CUSUM bayrakları çevrimdışı analizle birebir aynıdır
(2850 akış koşusu, uyuşmazlık 0); kipler isteğe bağlıdır (`TINY_AERO_ALARM_MODE`) ve kartta çalıştırılmadı.
Öğren-izle CUSUM'u çok oturumlu öğrenmede üstünlük göstermedi (arızalı uçuşta alarm süresi oranı ×1,5 eşiğinde
0,0852, CUSUM'da 0,0235; ikisi de 0 yanlış alarm; `ogren_izle_cusum.json`).

**(C) TIDL ↔ CPU ölçekleme sondaları (ADR-0025).** Bölüm 4.8'deki olumsuz bulgunun modelin
küçüklüğünden mi geldiğini ayırmak için eğitilmemiş TinyMotionNet varyantları hazırlandı: genişlik ×1/×2/×4/×8
(pencere başına 446.656–23.758.336 MAC; jüri modeli 943.488) × statik batch 1/8/32. 12 sondanın 12'si derlendi; hepsi
1 alt-graf, 11/11 düğüm C7x'te (x86 derleyici raporu; `benchmarks/tidl_olcekleme/derleme_ozeti.json`). Kart dışında
iki yan bulgu çıktı: x86 emülasyonunda batch 32 derlemelerinin pencere başına doğru hesap yaptığı gösterilemedi
(`emulasyon_slot_denetimi.json`) ve TIDL derleyicisi aynı girdiyle her seferinde farklı bir `subgraph_0_tidl_net.bin`
üretiyor, yani jüri modelinin bu dosyası SHA256 düzeyinde yeniden üretilemez (diğer dağıtım dosyaları
`model/manifest.json` ile aynı; `batch1_kontrol.json`, `batch1_ek_derlemeler.json`).

**Kart ölçümü (2026-12-15).** 12 sondanın 12'si ve jüri modeli (çapa, batch 1) O1'de TIDL ve CPU ile, boşta ve 3
meşgul süreç altında ölçüldü (`scripts/tidl_scaling_session.sh`, ölçüm 527,5 s). Pencere başına p50, boşta (ms):

| Varyant (MAC/pencere) | Batch 1: TIDL ↔ CPU | Batch 8: TIDL ↔ CPU | Batch 32: TIDL ↔ CPU |
|---|---|---|---|
| jüri modeli, çapa (943.488) | 1,16 ↔ 0,87 | – | – |
| ×1 (446.656) | 0,97 ↔ 0,47 | 0,27 ↔ 0,35 | 0,20 ↔ 0,33 |
| ×2 (1.614.208) | 0,94 ↔ 1,32 | 0,28 ↔ 1,01 | 0,21 ↔ 0,95 |
| ×4 (6.112.000) | 0,95 ↔ 4,44 | 0,31 ↔ 3,63 | 0,23 ↔ 3,47 |
| ×8 (23.758.336) | 0,98 ↔ 15,17 | 0,36 ↔ 14,39 | 0,29 ↔ 14,31 |

*Kaynak: `benchmarks/o1_2026-12-15/tidl_olcekleme/olcekleme_ozeti.json`, `OZET.md`.*

Ön kayıtlı birincil sonuç (boşta): **kesişim var.** Batch 1'de MAC kesişimi ×2'dedir (1,61 MMAC/pencere); batch
1'de kaybeden tek sonda ×1'dir. Batch 8 ve 32'de TIDL her genişlikte pencere başına kazanır. TIDL çağrı başına
~1 ms'de neredeyse sabittir (sabit ek yük), CPU ise MAC ile büyür (×8'de ~15 kat fark). **Jüri modeli kesişimin
altındadır: batch 1'de CPU çağrı başına daha hızlıdır** (TIDL/CPU 1,33); bu, Bölüm 4.8'deki olumsuz bulguyu modelin
küçüklüğüyle açıklar. Batch 1'de TIDL altında süreç CPU'su pencere başına 0,59–0,70 ms'dir, CPU arka ucunda ise
gecikmeyle aynı mertebededir; yani büyük modellerde TIDL hesabı ARM çekirdeklerinden alır. Meşgul çekirdekler
altında kesişim aynıdır ve CPU p99 kuyrukları çok daha fazla büyür (ör. ×2 batch 1: CPU p99 8,59 ↔ TIDL 1,31 ms).

Ön kayıttan sonra eklenen, karara girmeyen çıktı denetiminde **batch 32 TIDL çıktıları CPU ile tutmadı** (argmax
uyumu 0,50–0,75, bir sıra kaydırma farkı en çok 0,80); batch 1 ve 8'de argmax uyumu 1,0'dır (yalnızca ×2 batch 8'de
0,875). Bu yüzden batch 32 sayıları yalnızca hız sondasıdır ve bu tutarsızlık giderilmeden kullanılabilir bir hız
olarak sunulmaz. Sondalar eğitilmemiştir; doğruluk iddiası yoktur. Sonuç yalnızca raporu etkiler: jüri modeli, arka
uç politikası ve varsayılanlar değişmedi.

**(D) Hızlandırıcıyı haklı çıkaran geniş model (ADR-0026; kart dışı, olumsuz sonuç).** (C)'nin devamı: jüri tarifiyle
(E08yfw) yalnızca genişliği değiştirilerek eğitilen ×2 (E09w2, 32-64-128) ve ×4 (E09w4, 64-128-256) adaylar, tohum
1–3, yalnızca doğrulama bölmesi. Kural (A): 3 tohum ortalaması val macro F1 ≥ E08yfw ortalaması ve flip180x /
rot_random ortalamaları ≥ E08yfw − 0,01. Kural (C): paketlenen tohumun (en yüksek val F1) INT8 TIDL derlemesi jüri
modelinin ayarlarıyla 1 alt-graf, tüm düğümler C7x ve x86 emülasyonunda INT8 ↔ FP32 argmax uyumu ≥ 0,99 (258
doğrulama penceresi). (B) LOMO ön kayıtta planlandığı gibi koşulmadı.

| Kural | E09w2 (1.614.208 MAC) | E09w4 (6.112.000 MAC) | Eşik (E08yfw) |
|---|---|---|---|
| (A) val macro F1, 3 tohum ort. | 0,929347 | 0,931384 | ≥ 0,918554 |
| (A) flip180x ort. | 0,915087 | 0,927346 | ≥ 0,904132 |
| (A) rot_random ort. | 0,748413 | 0,752645 | ≥ 0,733367 |
| (C) alt-graf, C7x düğüm | 1, 11/11 | 1, 11/11 | 1, tümü |
| (C) emüle INT8 ↔ FP32 argmax uyumu (n=258) | 0,9574 (247/258) | 0,9767 (252/258) | ≥ 0,99 |
| Sonuç | (A) geçti, (C) **geçmedi** | (A) geçti, (C) **geçmedi** | |

*Kaynak: `benchmarks/dogrulama_2026-12-16/genis_model/karar_a_c.json`, `saglamlik.json`,
`derleme/E09w2/`, `derleme/E09w4/`.*

**Seçilen aday yok; sonuç olumsuz.** Genişletme FP32'de doğruluğu ve sağlamlığı düşürmedi, ama INT8 derlemesi FP32
kararlarını jüri modeli kadar korumadı (jüri modeli aynı denetimde 0,9922); uyumsuzluklar normal ↔ anormal titreşim
arasındadır. Nedeni ayrıştırılmadı (kalibrasyon, katman başına nicemleme ya da 16 bit denenmedi; ön kayıt derleme
ayarlarını sabitledi; sonradan yapılan kalibrasyon ızgarası için (F)'ye bakınız). Ön kayıt gereği isteğe bağlı model klasörü eklenmedi; jüri modeli değişmedi. Kart betiği
(`scripts/board_wide_model_check.sh`) hazırdır, ama paket "bilgi amaçlı" işaretlidir: kartta yapılacak ölçüm sonucu
değiştiremez; betiğin ARM64 konteynerdeki kuru çalıştırması kart sonucu değildir. Plandan sapma: altı eğitim
koşusunun `run.json`'u kod commit'ini kaydetmedi (kod konteynere `.git` olmadan kopyalandı); ön kayıttan sonra
koşuldukları yalnızca dosya zaman damgalarıyla desteklenir.

**(E) Sensör zinciri v2 (ADR-0027; kart dışı E1 geçti, kart denetimi geçmedi).** (A)'daki kart denetiminde kalan
`ardupilot-1125` için isteğe bağlı uygulama (`TINY_AERO_CHAIN_IMPL=v2`): kaynaşık ham boşaltma yolu (tek
`struct.unpack`, ölçekleme + süzgeç + seyreltme tek döngüde), FIFO boşaltması başına 4 yerine 2 `ioctl`, sıcaklık en
çok saniyede bir ve her FIFO sıfırlaması / okuma hatası için tanılama satırı. **E1 (kapı): geçti.** Register haritası
simülatöründe v2 ve v1 aynı tohumla birebir aynı çıkışı verdi (eksen değerleri, zaman damgası, geçerlilik, sıra,
meta ve sayaçlar; dinlenme, taşma / sıfırlama, okuma hatası, doyan / ölü çerçeve, yavaş yonga, öz-test durumları);
bu yüzden (A)'daki öykünme sonucu (0,9031) v2 için de geçerlidir. **E2 (bilgi amaçlı, simülatör):** okuma döngüsü iş
parçacığının CPU'su, giriş örneği başına, 60 s çip zamanı, 5 tekrarın ortancası:

| Ortam | v1 (µs) | v2 (µs) | v2 / v1, simüle veri yolu hariç | v2 / v1, veri yolu dahil | `ioctl` / giriş örneği v1 → v2 |
|---|---|---|---|---|---|
| Geliştirme Mac'i (arm64) | 7,69 | 3,10 | 0,403 | 0,654 | 0,500 → 0,250 |
| ARM64 konteyner (Neoverse-N1) | 14,92 | 6,04 | 0,405 | 0,681 | 0,500 → 0,250 |

*Kaynak: `benchmarks/dogrulama_2026-12-16/zincir_v2/profil_mac.json`, `profil_arm64.json`, `e1_testleri.txt`.*

Bu oranlar **kartın CPU'sunu öngörmez**: simülatörde spidev'in `ioctl` başına sistem süresi ve SPI saati yoktur; (A)'daki
kart koşusunda CPU'nun 19,8 puanı sistem süresiydi. Kart denetimi (`scripts/board_chain_v2_check.sh`, ~29 dk) önce SPI
1/4/7 MHz × boşaltma 8/12 çerçeve ızgarasında temiz ayarlar içinden CPU'su en düşük olanı seçer, sonra 600 s `dlpf`
referansı, 600 s v2 dinlenme ve öz-test koşar; karar ADR-0023 kural 2 eşikleriyle (değişmeden) verilir.

**Kart denetimi (O1, 2026-12-16): GEÇMEDİ.** Ön koşuda 6 ayarın 2'si temizdi; seçim kuralı SPI 1 MHz, boşaltma 12
çerçeveyi seçti (CPU %24,5). 600 s dinlenme:

| Koşu | FIFO sıfırlaması / okuma hatası / düşen örnek | Süreç CPU'su | Etkin hız (Hz) | Geçersiz pencere |
|---|---|---|---|---|
| `dlpf` (referans) | 5 / 1 / 64 | %30,83 | 376,37 | 0 |
| `ardupilot-1125` v2 (aday) | 6 / 0 / 146 | %46,65 | 376,44 | 0 |

*Kaynak: `benchmarks/o1_2026-12-16/zincir_v2/karar.json`, `rest_*_ozet.json`, `cpu_*.json`, konsol kayıtları.*

Üç koşul kaldı: adayda FIFO sıfırlaması 0 olmalıydı (6, hepsi `misaligned`: FIFO bayt sayısı iki ardışık boşaltmada
12'nin katı değil; boşaltmalar zamanındaydı), CPU farkı en çok +10 puan olmalıydı (+15,82; bunun +13,29 puanı
sistem, yani spidev süresi) ve öz-test `rehearsal_summary.py` çıkışı 0 olmalıydı (3: `read_errors=1`). Öz-testin
diğer ölçütleri geçti (iki 8 Hz bölümü 0,295 / 0,276 s'de algılandı, dinlenmede yanlış bölüm 0). Öz-testteki ve
`dlpf` referansındaki tek okuma hatası ilk örnekten ≈ 0,34 s önce 512 baytı aşan bir açılış FIFO sayısıdır (0 düşen
örnek); sürücü bunu açılış boşaltması yerine okuma hatası sayıyordu. Bu bir sınıflandırma kusurudur, kararı
değiştirmez (2026-12-17'de kart dışında düzeltildi, kartta doğrulanmadı). `misaligned` sıfırlamaları `dlpf`'de de görüldü (bu oturumda 4); yani kart/sürücü düzeyinde bir FIFO
hizalama sorunudur, v2'ye özgü değildir. v2 CPU farkını v1'in +36,64 puanından +15,82 puana indirdi, yeterli olmadı.
Varsayılan `dlpf` kalır, v2 isteğe bağlıdır; tek deneme kuralı gereği yeniden koşulmaz.

**(F) Geniş model için INT8 kalibrasyon ızgarası (ADR-0028; kart dışı, olumsuz sonuç).** (D)'nin (C) başarısızlığı
görüldükten sonra tasarlanan takip; (D)'nin kararı değişmez. Aynı iki aday (paketlenen tohum 1, yeniden eğitim yok),
yalnızca TIDL derleme/nicemleme ayarları değişir: aday başına sabit 6 hücre. G0 (D)'deki ayarın yeniden üretim
kontrolüdür (`calib_120`, 64 kare, 5 yanlılık kalibrasyonu yinelemesi, 8 bit); G1–G5 eğitim bölmesinden 510 karelik
kalibrasyon ve 25 yineleme kullanır. Seçim S1 = `val_emul_258` üzerinde (1 alt-graf, tüm düğümler C7x ve emüle INT8 ↔
FP32 argmax uyumu ≥ 0,99, yani en az 256/258); S2'ye (doğrulama bölmesinde S1 ile indeksçe ayrık 510 pencere) yalnızca
seçilen hücre için bir kez bakılacaktı.

| Hücre | Ayar | E09w2 S1 uyum (n=258) | E09w4 S1 uyum (n=258) |
|---|---|---|---|
| G0 | (D)'deki ayar | 0,9574 (247) | 0,9767 (252) |
| G1 | 510 kare, 25 yineleme | 0,9186 (237) | 0,9225 (238) |
| G2 | G1 + kanal başına ağırlık | 0,9186 (237) | 0,9225 (238) |
| G3 | G1 + ilk evrişim ve doğrusal katman 16 bit | 0,8992 (232) | 0,9264 (239) |
| G4 | G1 + üç evrişim ve doğrusal katman 16 bit | 0,8992 (232) | 0,9264 (239) |
| G5 | G1 + `tensor_bits=16` (tüm katmanlar) | 0,9070 (234) | 0,9264 (239) |

*Kaynak: `benchmarks/dogrulama_2026-12-16/genis_model_kalibrasyon/karar.json`, `secim_s1.json`, `kumeler.json`,
`derleme/`.*

**Seçilen hücre yok; sonuç olumsuz.** Her hücre 1 alt-graf, 11/11 düğüm C7x'tir, ama hiçbiri 0,99'a ulaşmadı; G1–G5
G0'dan da düşüktür, tam 16 bit (G5) dahil. S2'ye adaylar için hiç bakılmadı, model klasörü eklenmedi, jüri modeli
değişmedi. G0, (D)'nin emülasyon çıktılarını birebir yeniden üretti. Izgaranın etkin ayrımı altı ayardan azdır: G2'nin
emüle çıktıları G1 ile bayt bayt aynıdır (kanal başına seçenek etkisizdi) ve ölçülen 16 bit katman sayısı plandan
farklıdır (G3'te 5, G4 ve G5'te 8). G1–G5 G0'a göre kalibrasyon kümesini, kare ve yineleme sayısını birlikte
değiştirdiği için düşüşün nedeni (yanlılık kalibrasyonu yinelemeleri ya da kalibrasyon kümesi) bu çalışmada ayrılamaz.
Bilgi amaçlı: jüri modelinin gönderilen TIDL artefaktları aynı emülasyonda S1'de 0,9922 (256/258), S2'de 0,9882
(504/510) verdi; 0,99 eşiği jüri modelinin kendi düzeyindedir. Sınırlar: S2, S1'den yalnızca pencere indeksinde
ayrıktır (aynı kayıtların örtüşen pencereleri); derlemelerin ön kayıt commit'inden sonra koşulduğu yalnızca dosya
zamanlarıyla desteklenir (G0'ın sonucu zaten biliniyordu).

**(G) Canlı sensör arızası enjeksiyonu (ADR-0029; kart dışı, kart ölçümü değildir; kısmen olumsuz).** Kural tabanlı
doğrulayıcı (donma, zaman damgası boşluğu, doyma), pencereleyicinin tampon sıfırlaması ve jiroskop sapma izleyicisi
o güne kadar yalnızca tümüyle yapay akışlarda sınanmıştı. `live --stimulus inject-*` gerçek örneklere okunduktan sonra
yazılımda dört arıza ekler: donma (son örneğin tekrarı), kesinti (önce 12 örnek, sonra her 29 örnekte 3 örnek atılır),
doyma (ivme z tam ölçeğe kırpılır), jiroskop sapması (x ekseninde 0,2 °/s/s rampa). Enjekte edilen her örnek
**simülasyon verisidir** (kaynak `+inject`, günlükte `simule`). Tek koşuluk çizelge: 125 s dinlenme, donma, kesinti ve doyma
her biri 3 s açık / 10 s kapalı, jiroskop 15 s açık, sonra 246 s dinlenme (toplam 425 s). Kapı: K1 her arıza beklenen nedene beklenen sürede (jiroskop için eşik
geçişinden en çok 5,43 s), K2 duruştan sonra en çok 3 pencerede dönüş, K3 önce / sonra 120 s dinlenmede sıfır sensör
alarmı, K4 etiket.

| Koşu | Ortam | K1 | K2 | K3 önce / sonra | K4 | Karar |
|---|---|---|---|---|---|---|
| 1. benzetici (ön kayıtlı) | `SimClock` | 4/4 | 4/4 | geçti / geçti | geçti | **GEÇTİ** |
| 2. kuru çalıştırma (ön kayıtlı) | ARM64 konteyner, gerçek zaman | 3/4 (kesinti) | 4/4 | KALDI / KALDI | geçti | **KALDI** |
| bilgi: aynı komutun tekrarı | ARM64 konteyner | 4/4 | 4/4 | geçti / KALDI | geçti | KALDI |
| bilgi: plan dışı | Mac, gerçek zaman, başka yük | 3/4 (jiroskop) | 2/4 | KALDI / KALDI | geçti | KALDI |

*Kaynak: `benchmarks/dogrulama_2026-12-16/sensor_ariza/benzetici_karar.json`, `kuru_calistirma_arm64/karar.json`,
`kuru_calistirma_arm64_tekrar/karar.json`, `kuru_calistirma_mac/karar.json`.*

Benzeticide donma 2. pencerede `frozen_accel` + `frozen_gyro`, kesintide ilk pencerede `timestamp_gap`, doyma ilk
pencerede `saturation` verdi; jiroskop bayrağı eşik geçişinden 4,395 s sonra açıldı; önce / sonra fazlarındaki 1406 /
1407 pencerede alarm yoktu. ARM64 kuru çalıştırma enjeksiyondan bağımsız bir nedenle kaldı: `--cpus=1.5` konteynerde
benzetilmiş çipi gerçek zamanlı yoklayan sürücü 32 kez geç kaldı, 37 örnek yuvası düştü; dinlenmede önce 10, sonra 27
geçersiz pencere (`timestamp_gap`) oluştu. Kesinti K1'i de aynı nedenle kaldı: enjeksiyondan 0,16 s önce bir ana makine
boşluğu durum makinesini zaten `SENSOR_INVALID`'e almıştı. Donma, doyma, jiroskop (4,405 s) ve K2, K4 geçti. Eşikler
değiştirilmedi; ADR'nin "kart dışı kapı geçmeli" koşulu sağlanmadı. Sınırlar: kesintinin puanlamadaki başlangıcı
boşluktan sonra teslim edilen ilk örnektir (gerçek etkinleşme ≈ 32 ms öncedir ve arşiv günlüklerinde yoktur); arşiv
dosyaları koşuların commit'ini kaydetmez; kartta 600 s'lik temiz dinlenme kanıtı FIFO kipindedir, kart betiği ise
o tarihte yoklama kipini kullanıyordu (2026-12-18'den beri kullandığı okuma kipini çıktısına yazar ve
`--imu-read-mode` kabul eder, ADR-0034). Kart koşusu (`scripts/board_sensor_fault_check.sh`, ~8 dk) 2026-12-16 oturumunda süre nedeniyle atlandı.

**Kart koşusu (O1, 2026-12-17): KALDI.** K1 4/4, K2 4/4, K4 geçti: dört simüle arızanın dördü gerçek IMU akışında
beklenen nedenle yakalandı (jiroskop bayrağı eşik geçişinden 4,509 s sonra), her birinden sonra 1 pencerede dönüş.
K3 önce / sonra kaldı: 141 / 27 geçersiz pencere, 36 / 7 `SENSOR_INVALID` olayı (`timestamp_gap`; koşu boyunca
sürücü 4.751 örnek kaybı saydı, FIFO sıfırlama 0). Ön değerlendirme: betiğin okuma kipi (FIFO değil) örnek kaçırıyor;
kesin neden incelenmedi. Kural gevşetilmedi.
*Kaynak: `benchmarks/o1_2026-12-17/sensor_ariza/karar.json`, `benchmarks/o1_2026-12-17/OZET.md`.*

**FIFO ile yeni kart koşusu (O1, 2026-12-18; ADR-0034 A): KALDI.** Aynı betik ve K1–K4, okuma kipi `fifo`. K1 4/4,
K2 4/4, K4 ve K3 "önce" geçti (1.408 pencere: geçersiz 0, `SENSOR_INVALID` 0, sıfırlama 0). K3 "sonra" (1.405
pencere) geçersiz pencere 0 ve `SENSOR_INVALID` 0 iken 1 tampon sıfırlaması (FIFO sıfırlamasından) yüzünden kaldı.
2026-12-17 kararı değişmez; bu ayrı bir koşudur.
*Kaynak: `benchmarks/o1_2026-12-18/fifo_varsayilan/sensor_ariza/karar.json`, `benchmarks/o1_2026-12-18/OZET.md`.*

**(H) Dinlenmede sensörler arası tutarlılık (ADR-0030; kart dışı, olumsuz sonuç).** İsteğe bağlı `ConsistencyMonitor`
(`TINY_AERO_CONSISTENCY=1`, varsayılan kapalı; yalnızca ek `health` çıktısı ve pano kartı; sınıflandırıcı, durum
makinesi ve alarmlar değişmez) yalnızca geçerli dinlenme pencerelerinde çalışır: yerçekimi normu (g0'a göre ±%3,
kendi tabanına göre ±%2), ivme ↔ jiroskop tutarsızlığı (2° eğim, 0,5 °/s), takılı eksen; bayrak 2 ardışık pencerede
açılır. Jiroskop bias ↔ kalıp sıcaklığı yalnızca bilgi etiketidir. Kural: K1 kart ham dinlenmesinde ve doğrulama
uçuşu `NO_FAULT4`'ün üç IMU'sunda sıfır bayrak; K2 tüm değerlendirilebilen enjeksiyonların 3 dinlenme penceresinde
tespiti **ve** her türün üç IMU'nun her birinde denenmesi.

| Denetim | Sonuç |
|---|---|
| K1: kart ham dinlenme (O1 2026-12-11 kaydı, 700 dinlenme penceresi) | 0 bayrak (norm 0,9883–0,9916 g, eğim ≤ 0,074°, jiroskop artığı ≤ 0,053 °/s) |
| K1: `NO_FAULT4` IMU 0 / IMU 2 (211 / 211 dinlenme penceresi) | 0 bayrak |
| K1: `NO_FAULT4` IMU 1 | 0 dinlenme penceresi, ölçülemedi |
| K2: tespit (IMU 0 ve 2) | 40/40: ölçek +%5 4/4, jiroskop +1 °/s 12/12, takılı kanal 24/24; jiroskop 1., diğerleri 2. dinlenme penceresinde |
| K2: her tür üç IMU'da | sağlanmadı (yalnız IMU 0 ve 2) |
| Bilgi: kart JSONL vekili (5 günlük) | 0 açılış; bias değişimi en çok 0,129 °/s |
| Bilgi: `FAULT_M3_5/_10` | IMU 0/2'de 0 bayrak; IMU 1'de dinlenme penceresi yok |
| Bilgi: CPU, dinlenme penceresi başına | ARM64 konteyner ort. 75 µs, p99 139 µs; Mac ort. 84 µs; kartta ölçülmedi |

*Kaynak: `benchmarks/dogrulama_2026-12-16/tutarlilik/karar.json`, `kart_dinlenme.json`, `dogrulama_temiz.json`,
`enjeksiyon.json`, `arm64_maliyet.json`, `arm64_maliyet_yeniden.json`.*

**Sonuç olumsuz.** Ölçülebildiği her yerde yanlış bayrak yoktur ve enjeksiyonların tamamı 1–2 pencerede yakalanmıştır;
ama dağıtılmış dinlenme kapısı `NO_FAULT4` IMU 1'in yer gürültüsünü (ivme AC RMS ≈ 0,08–0,09 m/s², kapı 0,060)
dinlenme saymadığı için ön kayıtlı kapsama koşulu sağlanmadı. Kapı değiştirilmedi (jüri davranışını etkiler).
Sınırlar: kart kaydında sıcaklık yoktur, doğrulama verisinde sıcaklık aralığı < 1 °C'dir; bu yüzden sıcaklıkla ilişkili
bias dalı gerçek veride hiç çalışmadı. Kart ham dinlenmesi yalnızca 60 s'dir; taban bir kez öğrenilir, uzun dinlenmede
ısınma kayması ölçülmedi. Kart betiği (`scripts/board_consistency_check.sh`, ~9 dk, en çok 10, isteğe bağlı; ADR-0030 kararına
girmez) 2026-12-16'ya kadar koşulmadı; ARM64 kuru çalıştırması SİMÜLASYON etiketlidir. 2026-12-17'de kartta koşuldu
(bilgi): 480 s dinlenmede 0 bayrak, yerçekimi normu 1,016 g, eğim 0,03° (`benchmarks/o1_2026-12-17/tutarlilik/ozet.json`). Yalnızca doğrulama bölmesi ve önceden kaydedilmiş
kart dinlenme dosyaları kullanıldı, test verisi okunmadı.

**(I) Yük altında uçtan uca gerçek zamanlılık (ADR-0031; ön kayıt; kart kararı 2026-12-16 EKSİK, 2026-12-17 yeniden koşu GEÇTİ).** Kartta bugüne kadar
yalıtılmış çıkarım boşta ve yük altında (Bölüm 4.8) ve canlı akış rakip CPU yükü olmadan ölçüldü. Gerçek bir İHA
bilgisayarında izleme süreci tek başına çalışmaz; yük altında okuyucu geç uyanırsa donanım FIFO'su taşar, örnek
çizelgesinde boşluk oluşur ya da karar gecikir. `live`'a isteğe bağlı bayraklar eklendi: `--cpu-affinity` (çekirdek
sabitleme), `--rt-priority` (`SCHED_FIFO`; o anda çalışan iş parçacıklarına da uygulanır, sayıları kaydedilir),
`--latency-stats` (pencere hazır → karar günlükte gecikmesinin p50/p99/max'ı, son tarih kaçırma, kuyruk derinliği) ve
`--resource-interval`. İzin ya da platform desteği yoksa koşu durmaz, uygulanmadığı kaydedilir; bayrak verilmezse
varsayılan özet kaydının anahtarları aynıdır (`tests/test_rt_load.py` denetler), jüri yolu değişmez.

Ön kayıtlı matris: {boşta, yük (çıkarım çekirdeği dışındaki her çekirdekte bir meşgul döngü)} × {TIDL, CPU} ×
{varsayılan, sabit + RT 50}, FIFO kipi, hücre başına 120 s, adım 32 (`hop_ms` 85,33). Kural yük altındaki RT
hücrelerinde iki arka uç için: R1 sıfır FIFO sıfırlaması, okuma hatası, düşen örnek ve kuyruk taşması; R2 sıfır
geçersiz pencere; R3 pencere gecikmesi p99 ≤ 42,67 ms ve sıfır son tarih kaçırma; R4 p99 aynı yükteki varsayılan
hücreden kötü değil. Geçersiz ya da eksik hücre (G1–G6) EKSİK verir, kalma sayılmaz; kart dışı koşu hiçbir zaman kart
sonucu sayılmaz (`scripts/rt_load_score.py`). Kart koşusundan önce ARM64 Ubuntu 22.04 konteynerinde (simüle IMU, O1
değil) yapılan kuru çalıştırma yalnızca sabitleme ve `SCHED_FIFO`'nun Linux ARM64'te uygulandığını gösterdi.

**Kart koşusu (O1, 2026-12-16, `scripts/board_rt_load_check.sh`): EKSİK.** 4 çekirdek, çıkarım çekirdeği 3, yük
çekirdekleri 0–2. Hiçbir kural kalmadı; TIDL'de R1–R4, CPU'da R1–R3 geçti; CPU için R4 değerlendirilemedi, çünkü
gerekli `yuk_cpu_varsayilan` hücresi geçersizdi (G6: yük 65,007 s'de durdu, < 120 s). Ön kayıtlı metne göre bu
durumda sonuç yoktur ve yeniden koşu gerekir.

| Hücre (yük altında) | Pencere gecikmesi p50 / p99 / max (ms) | Uçtan uca p99 / max (ms) | Son tarih kaçırma |
|---|---|---|---|
| TIDL, varsayılan | 10,07 / 28,60 / 65,65 | 49,43 / 115,74 | 0 |
| TIDL, sabit + RT 50 | 9,87 / 11,62 / 13,11 | 33,58 / 35,31 | 0 |
| CPU, sabit + RT 50 | 9,54 / 11,20 / 12,58 | 33,31 / 53,58 | 0 |
| CPU, varsayılan (geçersiz) | 9,44 / 29,17 / 49,35 | geçersiz ölçü | 0 |

*Kaynak: `benchmarks/o1_2026-12-16/rt_yuk/karar.json`, `OZET.md`.*

TIDL'de R4: 11,62 ≤ 28,60 + 2,86 = 31,46 ms. Geçersiz hücrede IMU baştan nominalin ≈ 2 katı çerçeve verdi (752,4 Hz
↔ diğer hücrelerde ≈ 376,5 Hz); sürücünün FIFO zaman çizelgesi ana makine saatinin ilerisine kaydı ve uçtan uca
gecikme her pencerede negatif çıktı (p99 −679,88 ms). 1406 pencerelik koşu 59,95 s'de bittiği için yük erken durdu.
Donanım nedeni belirlenemedi (FIFO olay günlüğü kapalıydı); önceki ve sonraki hücreler normaldi. Özetteki "uçtan uca
max 0,00" bir ölçüm değil, sayacın başlangıç değeriydi; bu raporlama kusuru oturumdan sonra düzeltildi (karar ve
dosyalar değişmedi). Ön kayıtlı geçerlilik denetimleri örnek hızına bakmadığı için böyle bir hücreyi yalnızca yük süresi
denetimi dolaylı yakalar; ekleme yeni ön kayıt ister. Oturumdan sonra (2026-12-17) sürücüye çerçeve hızı denetimi eklendi: nominalin 1,25 katını aşan hız ya da 0,5 s'yi aşan zaman çizelgesi öncüsü sensör arızası sayılır (FIFO sıfırlaması, algılamadan sonraki veriyi içeren pencereler geçersiz; 3 ardışık arızada ya da 600 s içinde 3 öncü arızasında hata, sürekli 2× hızda ≈ 4,6 s'de, sık FIFO taşma sıfırlamasıyla 4,9–12,5 s'de; hız penceresi sıfırlamaların üstünden sayılır). Algılamadan önceki ≈ 0,5–1,8 s'lik veri geçerli kalır, ≈ 0,5 s'den kısa 2× algılanmaz; ılımlı kalıcı fazlalıkta etkin eşik ≈ +%6 (boşaltma 8) / ≈ +%4 (boşaltma 12). Yalnızca simülatörde doğrulandı; karar değişmez. İki boşta RT hücresinde birer koşu ortası FIFO sıfırlaması vardı
(16 / 17 düşen örnek; R1 yalnızca yük + RT hücrelerine uygulanır). Bilinen sınır (ön kayıtta yazıldı): yük çıkarım
çekirdeğini boş bıraktığından R4 RT'nin zarar vermediğini sınar, kazancını değil; yükün tüm çekirdekleri kapsadığı ağır
senaryo bu matriste yoktur. Sonuç ne olursa olsun RT varsayılan olmaz (root ya da `CAP_SYS_NICE` ister).

**Yeniden koşu (O1, 2026-12-17): GEÇTİ.** Aynı betik, matris ve kural; kod `52240e5` (çerçeve hızı denetimi dahil).
8/8 hücre geçerli; iki arka uçta R1–R4 geçti; bütün hücrelerde geçersiz pencere, FIFO sıfırlaması ve son tarih
kaçırma 0. Bu yeni bir koşudur; 2026-12-16 kararı (EKSİK) değişmez.

| Hücre (yük altında) | Pencere gecikmesi p50 / p99 / max (ms) | Uçtan uca p99 (ms) | Çıkarım p99 (ms) |
|---|---|---|---|
| TIDL, varsayılan | 10,24 / 16,78 / 40,72 | 36,41 | 3,61 |
| TIDL, sabit + RT 50 | 9,92 / 11,66 / 14,59 | 34,03 | 1,83 |
| CPU, varsayılan | 9,75 / 14,64 / 37,05 | 35,36 | 2,44 |
| CPU, sabit + RT 50 | 9,52 / 11,14 / 12,14 | 33,62 | 1,49 |

*Kaynak: `benchmarks/o1_2026-12-17/rt_yuk/karar.json`, `OZET.md`.*

R4: TIDL 11,66 ≤ 16,78 + 1,68 = 18,46 ms; CPU 11,14 ≤ 14,64 + 1,46 = 16,10 ms. Canlı hatta yük altında çıkarım p99
TIDL'de CPU'dan yüksek (3,61 ↔ 2,44 ms), süreç CPU payı hücrelerde %28,9–29,7. Yük altında varsayılan çalıştırma
da gerçek zamanlı kaldı (R1–R3, kaçırma 0); çekirdek sabitleme + RT pencere gecikmesinin kuyruğunu kısalttı (p99
16,78 → 11,66 / 14,64 → 11,14 ms, max 40,72 → 14,59 / 37,05 → 12,14 ms); arka uç belirleyici değil. Sınırlar aynıdır: tek koşu, tek kart; R4 kazancı değil zarar vermemeyi sınar.

### 4.13 Öğren ve izle katmanı görülmemiş motorda (ADR-0035; ön kayıtlı, test verisine dokunulmadı; sonuç olumsuz)

**Soru:** Sınıflandırıcı görülmemiş motorda zayıf genelliyor (LOMO resmî tanım 0,5765). Etiket kullanmayan cihaz
tabanı (ADR-0009) bu motorlarda arızayı CNN'den iyi ayırır mı? **Yöntem:** her LOMO katında eşli sağlam uçuşun ilk
20 s'si öğrenildi (ADR-0009 sabit ayarları, `bands`); kalanı ↔ o motorun %5 ve %10 uçuşları. Karşılaştırma: aynı
motor olmadan eğitilmiş CNN'in dengeli tespiti (TPR + TNR) / 2, üç tohum ortalaması. Kontrol: başka sağlam uçuşlar.
Kural (önceden): ortalama AUROC ≥ 0,70 **ve** en az 4/5 katta tabanın kendi eşiğindeki dengeli tespiti CNN'den yüksek.

| Kat | AUROC (kalan ↔ arızalı) | AUROC (kalan ↔ başka sağlam) | Tespit (eşikte) | Dengeli tespit, taban | Dengeli tespit, CNN |
|---|---|---|---|---|---|
| M1 | 0,9863 | 0,9457 | 0,1032 | 0,5516 | 0,5492 |
| M2 | 0,9999 | 0,9604 | 0,7639 | 0,8819 | 0,7219 |
| M3 | 0,9922 | 0,7170 | 0,6790 | 0,8395 | 0,8996 |
| M5 | 0,9615 | 0,7194 | 0,0305 | 0,5153 | 0,8007 |
| M6 | 0,9761 | 0,9457 | 0,1492 | 0,5746 | 0,7003 |

*Kaynak: `benchmarks/dogrulama_2026-12-18/ogren_izle_lomo/ogren_izle_lomo.json` (bu Mac, CPU; yeni eğitim yok).*

**Sonuç: DESTEKLENMEDİ.** AUROC koşulu tuttu (ortalama 0,9832), ama taban CNN'i yalnızca 2/5 katta geçti (M1'de fark
0,0024). Yüksek AUROC'ta uçuş kimliğinin payı kata göre değişir: M1/M6/M2'de taban başka
sağlam uçuşları da öğrenilen uçuşun kalanından iyi ayırıyor (AUROC_ctrl 0,95–0,96), skor büyük ölçüde uçuş kimliğini
yansıtıyor; M3/M5'te AUROC_ctrl 0,72, başka sağlam ↔ arızalı AUROC 0,97 / 0,86, yani arızaya özgü bir bileşen var.
Ön kayıtlı fark koşulu bilgi olarak tuttu (0,1256 ≥ 0,10), ama karar DESTEKLENMEDİ olduğu için uygulanmadı. Sabit eşikte öğrenilen uçuşun kalanında yanlış alarm yok, ama hafif arızalarda yakalama çok
düşük (M5 %3, M1 %10, M6 %15). M3 katı ADR-0009 doğrulamasıyla aynı sonucu verdi. Sınır: motor başına tek %5 ve tek
%10 uçuşu; M1 ve M6 aynı sağlam uçuşu paylaşır; taban ve CNN farklı pencere kümelerinde ölçüldü.

