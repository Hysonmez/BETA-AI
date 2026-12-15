# ADR-0025: TIDL ↔ CPU kesişimi, model genişliği × statik batch (ön kayıt)

- Durum: Kabul, **hiçbir derleme ya da kart ölçümü yapılmadan önce yazıldı** (2026-12-15). "Karar" bölümü
  sonuçlar görüldükten sonra değiştirilmez; sapma olursa "Sonuç" bölümünde gerekçesiyle yazılır.
- İlgili: [ADR-0003](0003-tidl-friendly-architecture.md) (TIDL dostu mimari), [ADR-0005](0005-backend-policy.md)
  (arka uç politikası), `benchmarks/o1_2026-12-11/` ve `benchmarks/o1_2026-12-14/OZET.md` (jüri modelinde TIDL
  ortanca gecikmede CPU'dan hızlı değil: boşta p50 1,201 ↔ 0,887 ms).
- Derleme sonuçları (kart dışı): `benchmarks/tidl_olcekleme/`. Kart sonuçları:
  `benchmarks/o1_2026-12-15/tidl_olcekleme/` (`scripts/tidl_scaling_session.sh` yazar).

## Bağlam

İki gerçek O1 oturumu, jüri modelinde (`tmn-w-375hz-dcyf-sev-v2`, pencere başına ~0,94 MMAC) C7x/MMA'nın tek
pencerelik çağrıda CPU'dan hızlı olmadığını gösterdi; TIDL yalnızca yük altında kuyruğu (p99) kısalttı. Bu bir
olumsuz bulgu olarak raporlandı. Açık soru şu: **bu, modelin küçüklüğünden mi (çağrı başına sabit ek yük baskın),
yoksa hızlandırıcı bu kartta genel olarak mı avantaj sağlamıyor?** Bunu ayırmanın ucuz yolu, hesap yükünü iki
eksende büyütmektir: (1) model genişliği (pencere başına MAC), (2) tek çağrıda işlenen pencere sayısı (statik
batch). Kesişim noktası (TIDL'in pencere başına CPU'yu geçtiği ilk nokta) bulunursa, jüri modelinin neden bu
noktanın altında kaldığı sayıyla açıklanır; bulunmazsa "bu ızgarada kesişim yok" diye raporlanır.

## Genel kurallar

- **Bunlar gecikme sondalarıdır, model değildir.** Ağırlıklar tohumlu ve **eğitilmemiştir**; hiçbir doğruluk
  iddiası yapılmaz, hiçbir sonda dağıtılmaz.
- **Jüri modeli değişmez.** `model/`, `test-seti/`, `degerlendir.sh`, çalışma zamanı varsayılanları ve arka uç
  politikası (ADR-0005) bu çalışmada değişmez. `model/` klasörünün SHA256 değerleri çalışmadan önce ve sonra
  aynı olmalıdır. Jüri modeli kart oturumunda yalnızca **çapa** olarak (batch 1, değiştirilmeden) ölçülür.
- **Test kullanımı: yok.** Test uçuşları ve `test-seti/` hiçbir adımda okunmaz. INT8 kalibrasyonu yalnızca eğitim
  bölmesinden gelir (aşağıda).
- Sonda artefaktları repoya değil `~/code/tiny-aero-data/tidl_out/scaling/` altına yazılır; repoya yalnızca küçük
  raporlar (derleme raporları, ızgara, paket SHA256 listesi) girer.

## Karar (protokol, değiştirilmez)

### Izgara (12 sonda)

- **Mimari:** `training/tinymotionnet.TinyMotionNet`, çekirdekler (7, 5, 3), (1,2) max-pool açık, 3 sınıf,
  giriş `[B, 6, 1, 128]`, BatchNorm katlanmış (`training/export_onnx.fold_bn`), ONNX opset 11, tek çıkış `logits`.
- **Genişlik:** standart (16, 32, 64)'ün ×1, ×2, ×4, ×8 katı: (16,32,64), (32,64,128), (64,128,256), (128,256,512).
  Pencere başına MAC (`training/tinymotionnet.count_macs`, conv + linear) ızgara dosyasına yazılır.
- **Statik batch:** 1, 8, 32. Aynı genişliğin üç batch varyantı aynı ağırlıkları taşır.
- **Ağırlıklar:** PyTorch varsayılan ilklendirmesi, genişlik çarpanı m için `torch.manual_seed(20261215 + m)`.
- **Çapa (sonda değil):** jüri modeli `model/` (batch 1), aynı oturumda aynı yöntemle ölçülür.

### Derleme (x86 Docker, kart dışı)

- edgeai-tidl-tools `11_00_06_00`, `advanced_options:c7x_firmware_version=11_00_00_00`; jüri modeliyle aynı
  imaj (`training/tidl/Dockerfile`) ve aynı seçenekler: `tensor_bits=8`, `accuracy_level=1`,
  `calibration_iterations=5`, `add_data_convert_ops=3`, `debug_level=1`, `--deny-op` yok.
- **Kalibrasyon:** jüri modelinin eğitim bölmesinden çekilmiş 120 pencerelik kalibrasyon dosyası
  (`tmn-w-375hz-dcyf-v1_calib.npy`, SHA256 `b734015ae8e300de21afcda948fa0d60b90df007f14900f3eb0475461611499a`,
  `training/package_model.py`, yalnızca eğitim bölmesi). Batch 1: 64 kare (jüri modeliyle aynı). Batch B > 1:
  ardışık B pencereden oluşan ⌊120 / B⌋ tensör (B=8: 15, B=32: 3); her pencere en fazla bir kez kullanılır.
- `compile_tidl.py --batch 1`, bugünkü betikle **bayt bayt aynı** artefaktı üretmelidir (jüri modeli yeniden
  derlenip `model/manifest.json` → `extra.tidl.files` SHA256 değerleriyle karşılaştırılır; `model/` değişmez).
- **Başarısız derleme bir sonuçtur:** çıkış kodu ve günlük kuyruğu kaydedilir; birincil ızgarada seçenek
  değiştirilerek yeniden denenmez. Her sonda için `compile_report.json` (alt-graf sayısı, C7x'e devredilen düğüm
  sayısı) ya da başarısızlık kaydı yazılır.

### Kart ölçümü (tek randevu, `scripts/tidl_scaling_session.sh`)

- Her varyant (12 sonda + çapa) ve arka uç (TIDL, CPU) için `scripts/tidl_perf.py` yöntemi: ONNX Runtime oturumu,
  `intra_op_num_threads=1`; sabit girdi (normal dağılım, tohum 0); ısınma çağrılarından sonra zamanlı çağrılar;
  **boşta** ve **meşgul çekirdekler altında** (çekirdek − 1 saf Python meşgul süreç).
- Süre sınırı: koşul başına bütçe varsayılan 15 s; çağrı sayısı ısınmadan tahmin edilir, en az 20 en çok 2000.
  Varyantlar ayrı alt süreçlerde ölçülür (bir varyanttaki yerel çökme ya da takılma diğerlerini kaybettirmez).
- Ölçüler: çağrı başına p50/p99 (ms), **pencere başına** p50/p99 = çağrı değeri / B, pencere başına süreç CPU
  süresi, TIDL/CPU oranı (p50, p99, süreç CPU; pencere başına).
- Bir TIDL ölçümü yalnızca oturumda `TIDLExecutionProvider` etkinse geçerlidir. Derleme raporunda tüm düğümler
  C7x'te değilse (kısmi devretme) ölçüm yazılır ama "kısmi" diye işaretlenir ve birincil kesişime girmez.

### Kesişim tanımı (önceden sabit)

- **Birincil koşul: boşta.** Bir varyantta TIDL "kazanır" ⇔ TIDL p50/pencere < CPU p50/pencere (kesin küçük).
- **MAC kesişimi (batch 1):** genişlikler MAC'e göre sıralandığında TIDL'in kazandığı **ilk** (en küçük MAC'li)
  varyant. **Batch kesişimi (her genişlik için):** TIDL'in kazandığı en küçük batch.
- Hiçbir tam devredilmiş varyantta TIDL kazanmıyorsa sonuç "**bu ızgarada kesişim yok**" olarak yazılır.
- Kazananlar monoton değilse (ör. ×4'te kazanıp ×8'de kaybetme) ilk kesişim yine yukarıdaki gibi yazılır ve tüm
  kazanan/kaybeden varyantlar listelenir; ek yorum yapılmaz.
- İkincil (karara girmez): meşgul çekirdekler altında aynı kurallar; p99 ve süreç CPU oranları; TIDL/CPU
  oranının MAC'e ve batch'e karşı grafiği.

### Sonucun kullanımı

- Sonuç ne olursa olsun (kesişim var/yok, derleme başarısız) raporlanır. Yalnızca raporu etkiler: jüri modeli,
  arka uç politikası ve varsayılanlar değişmez. Bir kesişim bulunması, jüri modelinin kesişimin altında kaldığı
  bulgusunu açıklar; bir öneri ya da yeni model iddiası değildir.
- Kart ölçümü yapılmadıysa hiçbir gecikme sayısı yazılmaz; yalnızca derleme sonuçları ve oturum planı raporlanır.

## Sonuç

### Kısmi: kart dışı adımlar (2026-12-15)

Kaynak dosyalar: [`benchmarks/tidl_olcekleme/`](../../benchmarks/tidl_olcekleme/README.md). Bu alt bölüm kart
ölçümünden önce yazıldı ve gecikme sayısı içermez; kart sonucu bir sonraki alt bölümdedir.

- **Derleme:** 12 sondanın 12'si derlendi; hepsi 1 alt-graf, 11/11 düğüm C7x'te (x86 derleyici raporu, kartta
  doğrulanmadı). Başarısız derleme olmadı. Toplam 206,6 s (`derleme_ozeti.json`).
- **`--batch 1` denetimi:** ön kayıttaki "bayt bayt aynı artefakt" ölçütü TIDL'in kendisi yüzünden
  uygulanamadı: eski betik aynı girdiyle iki kez çalıştırıldığında `subgraph_0_tidl_net.bin` 1.349.708 baytın
  933'ünde farklı çıktı (`batch1_kontrol.json`). Bu yüzden ölçüt şöyle uygulandı: eski betiğin iki çalıştırması
  arasında değişen dosyalar "tekrarlanmayan" sayıldı; yeni betiğin `--batch 1` raporu bunlar ve zamanlamalar
  dışında eskiyle aynı, tekrarlanan tüm artefaktlar (`allowedNode.txt`, `onnxrtMetaData.txt`,
  `subgraph_0_tidl_io_1.bin`, kalibrasyon istatistikleri) bayt bayt aynı ve ilk üçü `model/manifest.json` ile
  aynı. Beslenen kalibrasyon tensörleri ve rapor anahtarları ayrıca birim testleriyle eski davranışa eşit
  tutuldu. `model/` değişmedi. Jüri modeli ayrıca iki kez daha derlendi (`omp1_a`, `omp1_b`; ortam ayarı
  raporlara yazılmadı); onlar da tekrarlanmadı: beş derlemenin beşinde de `subgraph_0_tidl_net.bin` SHA256'sı
  farklı, diğer üç dağıtım dosyası `model/manifest.json` ile aynı (`batch1_ek_derlemeler.json`). Yan bulgu:
  jüri modelinin `subgraph_0_tidl_net.bin` dosyası yeniden derlemeyle SHA256 düzeyinde yeniden üretilemez.
- **Derlemenin kaynağı:** 12 sonda commit edilmemiş çalışma kopyasıyla derlendi ve `compile_run.json` betik ya
  da kalibrasyon SHA256'sı içermiyordu. Derleme sunucusunda kalan kopyalar sonradan karşılaştırıldı
  (`derleme_kaynagi.json`): `compile_tidl.py` ve `Dockerfile` 0454037 ile bayt bayt aynı, kalibrasyon girdisi
  `b734015a…`; `scaling_grid.py` yalnızca sunucuda çalışmayan bir özet satırında farklı. Bundan sonra
  `compile` bu SHA256'ları `compile_run.json`'a kendisi yazar.
- **Ön kayıtta olmayan ek (bilgi amaçlı, karara girmez):** her sonda derlendikten sonra x86 TIDL emülasyonu ile
  CPU karşılaştırıldı (`derleme/<sonda>/emulate_report.json`). En büyük fark logit aralığının 0,07–0,88'i,
  argmax uyumu 0,29–1,00 (`derleme_ozeti.md`). Batch'li sondalar için ayrıca konum denetimi yapıldı
  (`emulasyon_slot_denetimi.json`): batch içindeki ilk pencere CPU'ya yakın (en büyük fark ≤ 0,054), diğer
  konumlarda fark daha büyük. Aynı pencereler bir sıra kaydırılınca bir pencerenin TIDL çıktısı batch 8'de
  en çok 0,010–0,116, **batch 32'de 0,42–0,81** değişiyor (logit aralığı mertebesinde); batch 32'de TIDL satırı
  kendi penceresinin CPU çıktısına, aynı çağrıdaki başka pencerelerinkinden pek yakın değil (ortalama fark
  0,13–0,27 ↔ 0,18–0,32). Yani emülasyon derlenen batch'in **çalıştığıyla tutarlı**, ama batch 32 derlemelerinin
  emülasyonda pencere başına doğru hesap yaptığı **gösterilemedi**. C7x'te aynı mı bilinmiyor; kart oturumu bunu
  bilgi amaçlı denetler (aşağıda). Doğruluk anlamı yoktur (eğitilmemiş sondalar).
- **Yazılım sınaması:** ölçüm döngüsünün TIDL dalı x86 TIDL imajında (PC emülasyonu) 13 varyantın 13'ünde
  TIDL oturumu açtı (`yazilim_sinamasi_x86.json`; gecikme yazılmadı, O1 ölçümü değildir).
- **Kart oturumu:** `scripts/tidl_scaling_session.sh` hazır; ölçüm süresi tahmini 1170 s. Bu bir üst sınır
  değildir: "en az 20 zamanlı çağrı" kuralı çok yavaş bir varyantta (CPU'da w8_b32) koşulu bütçeden uzun
  tutabilir; kesin sınır alt süreç zaman aşımıdır (her (varyant, arka uç) için 4 × bütçe + 240 s). Paket repoda
  değil, oturumda scp ile kopyalanır (SHA256 `bundle_manifest.json`'da); başarısız bir oturumdan sonra paket
  silinmez (yeniden deneme için).

### Kart ölçümü (2026-12-15)

T3 Gemstone O1 (uzaktan erişim kartı), `scripts/tidl_scaling_session.sh`; 12 sonda + çapa, TIDL ve CPU, boşta ve
3 meşgul süreç altında. Paket SHA256'sı repodaki listeyle tuttu (`paket_denetimi.json`), ölçüm süresi 527,5 s
(tahmin 1170 s). Kaynak: [`benchmarks/o1_2026-12-15/tidl_olcekleme/`](../../benchmarks/o1_2026-12-15/tidl_olcekleme/OZET.md)
(`olcekleme_perf.json`, `olcekleme_ozeti.json`). Sondalar eğitilmemiştir; doğruluk iddiası yoktur. Test verisi
okunmadı; `model/`, varsayılanlar ve arka uç politikası değişmedi.

Boşta, pencere başına p50 (ms; batch 1'de çağrı = pencere):

| Varyant | MAC/pencere | Batch 1: TIDL ↔ CPU | Batch 8: TIDL ↔ CPU | Batch 32: TIDL ↔ CPU |
|---|---|---|---|---|
| jüri modeli (çapa) | 943.488 | 1,16 ↔ 0,87 (TIDL/CPU 1,33) | – | – |
| ×1 | 446.656 | 0,97 ↔ 0,47 | 0,27 ↔ 0,35 | 0,20 ↔ 0,33 |
| ×2 | 1.614.208 | 0,94 ↔ 1,32 | 0,28 ↔ 1,01 | 0,21 ↔ 0,95 |
| ×4 | 6.112.000 | 0,95 ↔ 4,44 | 0,31 ↔ 3,63 | 0,23 ↔ 3,47 |
| ×8 | 23.758.336 | 0,98 ↔ 15,17 | 0,36 ↔ 14,39 | 0,29 ↔ 14,31 |

Ön kayıtlı kurallara göre:

| Kural | Sonuç |
|---|---|
| Geçerlilik: oturumda `TIDLExecutionProvider` etkin; tam devretme | Sağlayıcı etkin; 12/12 sonda tam devredildi, "kısmi" işaretli ölçüm yok, dışarıda kalan yok |
| Birincil (boşta): "kesişim var / yok" | **Kesişim var** (uygun sonda 12/12) |
| MAC kesişimi (batch 1) | **×2 (`w2_b1`, 1.614.208 MAC/pencere)**: TIDL 0,94 ↔ CPU 1,32 ms. Batch 1'de kaybeden yalnızca ×1 (`w1_b1`, 0,97 ↔ 0,47 ms) |
| Batch kesişimi (genişlik başına en küçük kazanan batch) | ×1: 8; ×2, ×4, ×8: 1. Batch 8 ve 32'de TIDL her genişlikte kazanıyor |
| Monotonluk | Kazananlar MAC'e ve batch'e göre monoton; ek yorum gerekmiyor |
| İkincil (3 meşgul süreç altında) | Aynı kesişim (×2, batch 1); kaybeden yine yalnızca `w1_b1`. CPU p99 kuyrukları çok daha fazla büyüyor (ör. `w2_b1` CPU p99 8,59 ↔ TIDL 1,31 ms) |

Okuma:
- **Jüri modeli kesişimin altında.** Çapa ~0,94 MMAC/pencere ile ×1 (0,45 MMAC) ile ×2 (1,61 MMAC) arasında; batch
  1'de CPU çağrı başına daha hızlı (1,16 ↔ 0,87 ms, TIDL/CPU 1,33). Bu, önceki iki oturumdaki olumsuz bulguyu
  (`benchmarks/o1_2026-12-11/`, `benchmarks/o1_2026-12-14/`) modelin küçüklüğüyle açıklar.
- **TIDL çağrı başına ~1 ms'de neredeyse sabit** (batch 1'de 0,94–0,98 ms, ×1'den ×8'e), yani sabit ek yük
  baskın; CPU MAC ile büyür (×4: 4,44 ms, ×8: 15,17 ms, ~15 kat). TIDL, pencere başına ~1,6 MMAC'tan itibaren ya da
  batch'le kazanır.
- **ARM çekirdeklerinin yükü:** batch 1'de TIDL altında pencere başına süreç CPU'su 0,59–0,70 ms; CPU arka ucunda
  süreç CPU'su gecikmeyle aynı mertebede (ör. ×8: 15,18 ms). Büyük modellerde TIDL hesabı ARM çekirdeklerinden alır.
- **Batch 32 çıktıları CPU ile tutmuyor (bilgi amaçlı denetim, ön kayıttan sonra eklendi, karara girmez).** Kartta
  tek çağrılık TIDL ↔ CPU denetiminde batch 32'de argmax uyumu 0,50–0,75 (×1/×2/×4/×8), bir sıra kaydırma farkı en
  çok 0,80; batch 1 ve 8'de argmax uyumu 1,0 (yalnızca `w2_b8` 0,875). Kural yine aynı uygulandı, ama **batch 32
  hız sayıları yalnızca hız sondasıdır**: bu tutarsızlık giderilmeden kullanılabilir bir hız olarak sunulmaz.
  Emülasyondaki batch 32 bulgusu (yukarıda) kartta da görüldü. Eğitilmemiş sondalar olduğu için doğruluk anlamı yoktur.
- Grafik `oran_grafigi.png` kartta değil, aynı `olcekleme_perf.json`'dan bilgisayarda üretildi (kartta matplotlib
  yok); özet JSON kartınkiyle aynı.
- Sonucun kullanımı ön kayıttaki gibidir: yalnızca raporu etkiler. Jüri modeli, arka uç politikası ve varsayılanlar
  değişmez; bu bir öneri ya da yeni model iddiası değildir.

### Plandan sapmalar

Ön kayıttan (b20c8ff) sonra değişen ya da eklenen protokol ayrıntıları; "Karar" bölümü değiştirilmedi.

1. **`--batch 1` "bayt bayt aynı artefakt" ölçütü** TIDL 11_00_06_00 kendi içinde tekrarlanabilir olmadığı için
   harfiyen uygulanamadı; yukarıdaki karşılaştırma ile değiştirildi (eski betik iki kez + yeni betik, ek iki
   derleme `batch1_ek_derlemeler.json`'da).
2. **x86 emülasyon denetimi** (sonda başına, `emulate_report.json`) ve **konum denetimi**
   (`emulasyon_slot_denetimi.json`) eklendi. Bilgi amaçlıdır, karara girmez.
3. **Kartta TIDL ↔ CPU çıktı denetimi** eklendi (`scripts/tidl_perf.py`, sonda başına TIDL alt sürecinde,
   zamanlı ölçümlerden **sonra**: sabit girdili tek çağrı, toplam ve konum başına fark, argmax uyumu, bir sıra
   kaydırma farkı; `OZET.md`'de ayrı tablo). Zamanlama protokolü değişmedi; sonuç kesişim kuralına girmez. Bu
   denetim batch 32 emülasyon bulgusu kart ölçümünden **önce** görüldüğü için eklendi; bir sondanın kartta
   tutarsız çıktı vermesi, o sondanın gecikmesinin yorumunda (raporda) belirtilir, kural yine aynı uygulanır.
4. **Paket aktarımı:** ikili paket (~10,8 MB) repoya konmadı; oturumda scp ile kopyalanır ve SHA256'sı repodaki
   listeyle denetlenir. Yalnızca web terminali olan bir oturumda bu ölçüm yapılamaz.
5. **Kart sonuçlarının yeri:** kart dışı raporlar `benchmarks/tidl_olcekleme/`, kart sonuçları
   `benchmarks/o1_<tarih>/tidl_olcekleme/` (planda `o1_2026-12-1x`).
6. **Süre planı** "üst sınır" yerine "tahmin" olarak yazıldı (yukarıda); en az 20 çağrı kuralı değişmedi.
