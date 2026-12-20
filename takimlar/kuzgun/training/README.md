# training/

Eğitim, ONNX'e aktarma ve TIDL derlemesi RunPod üzerinde yapılır. TI'ın TIDL araçları yalnızca
x86_64 Ubuntu 22.04 ve Python 3.10 ile çalışır; kartta ya da Apple Silicon'da derleme yapılamaz.
Eğitim verisi bu klasöre konmaz.

| Dosya | Ne yapar | Nerede çalışır |
|---|---|---|
| `model_tanimi.py` | SismoNet-Lite tanımı, BatchNorm katlama, MAC sayımı | RunPod / bilgisayar (PyTorch) |
| `onnx_aktar.py` | ONNX'e aktarma (opset 11), operatör ve çıktı denetimi | RunPod / bilgisayar |
| `sentez.py` | Sentetik deprem, gürültü ve darbe pencereleri; geçici test seti | her yerde (numpy) |
| `runpod_kurulum.sh` | edgeai-tidl-tools `11_00_06_00` kurulumu | RunPod |
| `tidl_derle.py` | TIDL derlemesi, x86 öykünmesiyle doğrulama | RunPod (`tidl_ortam.sh` sonrası) |
| `stead_indir.sh` | STEAD (SeisBench biçimi, ~92 GB) indirme | RunPod |
| `veri_hazirla.py` | STEAD -> birim tepeli 1-20 Hz ivme dalgaları, olay bazında ayrık train/dev/test | RunPod (h5py, pandas) |
| `karisim.py` | Kart gürültüsü + ölçeklenmiş deprem karışımı, yumuşak etiketler (eğitim ve test ortak) | RunPod |
| `egit.py` | Eğitim, geliştirme kümesinde F1 ile model seçimi, eşik taraması, TIDL kalibrasyon girdileri | RunPod (GPU) |
| `test_seti_olustur.py` | Teslimdeki `test-seti/` ve canlı demonun olay dosyası | RunPod |
| `tidl_dogruluk.py` | Aynı pencerelerde CPU (float) ve TIDL öykünmesi (8/16 bit) P/S F1 karşılaştırması | RunPod |
| `surekli_alarm.py` | Sürekli kart kaydında canlı demo mantığıyla saatlik yanlış alarm; `--kaydirma` ile farklı adım zamanlamaları | her yerde (ONNX Runtime) |
| `instance_hn.py` | Gerçek ivmeölçer sınaması: INSTANCE HN kayıtlarından deprem havuzu (HTTP aralık okumasıyla) | RunPod (h5py, fsspec, pandas) |
| `akis_uyari.py` | Test depremlerini sürekli gürültüye canlı demonun koduyla ekleyip tespit gecikmesini ve uyarı süresini ölçer | her yerde (ONNX Runtime) |

## Veri ve etiketler

- **Deprem:** STEAD `earthquake_local` kayıtları kullanılır. Seçim ölçütleri:
  - P ve S etiketi var;
  - S-P farkı 0.3-25 s;
  - merkez üssü uzaklığı 150 km'nin altında;
  - ortalama SNR en az 10 dB.
- **Ön işleme:** Hız kaydı ivmeye türevlenir ve 1-20 Hz bandına süzülür.
- **Ölçek ve yön:** Her pencerede tepe ivme log-düzgün dağılımla 2-400 mg arasında rastgele seçilir. Kayıt rastgele bir 3B dönüşle kartın eksenlerine yansıtılır.
- **Olay bazında ayrım:** SeisBench test kümesindeki olayların (`source_id`) hiçbir kaydı eğitime girmez. Olay başına en fazla 3 istasyon kaydı alınır.
- **Gürültü:** kartın kendi ICM-20948 kaydı kullanılır. Üç ayrık parça vardır:
  - eğitim: oturum A'nın ilk %80'i (`--gurultu-bolum 0:0.8`);
  - geliştirme (model ve eşik seçimi): oturum A'nın son %20'si (`--dev-gurultu-bolum 0.8:1`), eğitimde hiç görülmez;
  - test: ayrı kaydedilen oturum B.
  - Eğitimde gürültünün %80'ine **faz karıştırma** uygulanır (`karisim.faz_karistir`): genlik spektrumu ve eksenler arası ilişki aynı kalır, dalga biçimi her seferinde yenidir.
  - Kazanç 0.7-2.5× arasında rastgele değiştirilir ve beyaz gürültü eklenir, böylece model daha gürültülü ortamlara da (ör. final günü) hazırlanır.
- **Ezber dersi:** ilk eğitimde gürültü olarak 20 dakikalık tek bir kayıt kullanıldı ve geliştirme kümesi de aynı kayıttan üretildi. Model bu kaydı ezberledi:
  - geliştirme kümesinde saatte 0 yanlış alarm gösterdi;
  - görmediği gürültüde pencerelerin %40'ında alarm verdi;
  - teslimdeki test setinde P F1 0.708; gürültü pencerelerinde saatte 55, oturum B'nin kesintisiz kaydında (sabit 0.5 s adımlı tarama) saatte 73 yanlış alarm verdi (`docs/model1_test_sonuc.json`: `yanlis_alarm_saat`, `surekli_yanlis_alarm_saat`).

  Faz karıştırma ve ayrık geliştirme gürültüsü bu yüzden eklendi.
- **Yanıltıcı örnekler:** pencerelerin %20'sine kısa, güçlü, 8-24 Hz'lik darbe eklenir (kapı çarpması benzeri).
- **P konumu:** pencerenin 0.5 s'sinden 29.7 s'sine kadar düzgün dağılır. Canlı akışta P önce pencerenin sağ ucunda görünür; model az bağlamla da P seçmeyi öğrenir.
- **Etiket:** P ve S anlarında σ = 0.2 s Gauss eğrisi, gürültü = 1 - P - S. Kayıp: sınıf ağırlıklı (1, 3, 3) yumuşak çapraz entropi.

## RunPod akışı

```bash
# 1. Pod: runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04, /workspace kalıcı disk >= 150 GB
cd /workspace && git clone -b kuzgun-sismo https://github.com/0smanturgut/challenge-01.git
cd challenge-01/takimlar/kuzgun

# 2. STEAD indirmesini arka planda başlat
nohup bash training/stead_indir.sh > /workspace/stead_indir.log 2>&1 &

# 3. TIDL araçları (bir kez)
bash training/runpod_kurulum.sh

# 4. ONNX (eğitim ortamında, PyTorch ile)
pip install onnx==1.16.2 onnxruntime==1.19.2
python3 training/onnx_aktar.py --rastgele --cikti model/sismonet.onnx      # deneme; eğitimden sonra --agirlik

# 5. TIDL derlemesi (TIDL ortamında)
source /workspace/tidl_ortam.sh
python3 training/tidl_derle.py --model model/sismonet.onnx --artifacts model/artifacts --temizle
deactivate
```

## Eğitim akışı (STEAD indikten ve kart gürültüsü kaydedildikten sonra)

```bash
cd /workspace/challenge-01/takimlar/kuzgun
pip install h5py pandas onnx==1.16.2 onnxruntime==1.19.2
python3 training/veri_hazirla.py --stead /workspace/seisbench/datasets/stead --cikti /workspace/veri

# Oturum A kaydını poda kopyalayın: docs/kayitlar/imu_A_*.npz -> /workspace/kayitlar/ (aşağıdaki komutlarda imu_A_tam.npz adıyla)
python3 training/egit.py --veri /workspace/veri --gurultu '/workspace/kayitlar/imu_A_*.npz' \
    --donem 30 --adim 1200 --cikti /workspace/egitim/tam   # teslimdeki model; A'nın ilk %80'i eğitim, son %20'si geliştirme

python3 training/onnx_aktar.py --agirlik /workspace/egitim/tam/en_iyi.pt --cikti model/sismonet.onnx

# TIDL kalibrasyon havuzu: STEAD eğitim bölümünden 600 pencere (ölçümdeki geliştirme olaylarıyla örtüşmez).
# tidl_derle.py bunların en yüksek genlikli 50'sini seçer (--secim tepe); nedeni aşağıda "Nicemleme".
python3 training/tidl_dogruluk.py uret --veri /workspace/veri --bolum train \
    --gurultu /workspace/kayitlar/imu_A_tam.npz --adet 600 --tohum 7 --cikti /workspace/kalib_egitim
source /workspace/tidl_ortam.sh
python3 training/tidl_derle.py --model model/sismonet.onnx --artifacts model/artifacts \
    --kalibrasyon /workspace/kalib_egitim/girdi.npy --bit 16 --temizle
deactivate

# Teslimdeki test seti ve demo olayları (oturum B; yoksa --gurultu-bolum 0.8:1 ile A'nın son %20'si)
python3 training/test_seti_olustur.py --stead-test /workspace/veri/stead_test.npz \
    --gurultu '/workspace/kayitlar/imu_B_*.npz' --yalniz-gurultu 96 --darbe 32 \
    --cikti test-seti --demo-olaylar src/kuzgun_sismo/demo_olaylar.npz      # teslimdeki 368 pencere
```

`egit.py` en iyi eşiği yazdırır. Bu değer `src/kuzgun_sismo/ayarlar.py` içindeki `P_ESIK`'e yazılır.

Derleme sonunda `model/artifacts/derleme_raporu.json` şunları gösterir:

- alt graf sayısı: hedef 1, yani ağın tamamı C7x'te;
- `allowedNode.txt` içeriği;
- x86 öykünmesindeki TIDL ile CPU çıktıları arasındaki fark.

`model/artifacts/` kartta `src/araclar/tidl_dene.py` ile sınanır.

## Nicemleme (18.12.2026)

`tidl_dogruluk.py` aynı 600 geliştirme penceresini ONNX Runtime CPU'da ve TIDL'da çalıştırır; kararlar kartta kullanılan kodla verilir (eşik 0.5). TIDL tarafı x86 öykünmesinde ya da kartın gerçek C7x'inde çalışabilir. İkisi aynı derlemede birebir aynı sonucu verdi.

| Derleme ve kalibrasyon | Nerede | P F1 | S F1 | olasılık farkı %99 / en büyük | gürültü alarmı |
|---|---|---|---|---|---|
| CPU, float (referans) | — | 0.824 | 0.901 | — | 0/230 |
| 8 bit, genliğe göre katmanlı kareler | öykünme | 0.800 | 0.837 | 0.88 / 0.96 | 0/230 |
| 16 bit, genliğe göre katmanlı kareler (önceki teslim) | öykünme ve C7x | 0.818 | 0.865 | 0.77 / 0.87 | 0/230 |
| 16 bit, adım 1 evrişim + 1×1 adım 2 seyreltme | C7x | 0.812 | 0.846 | 0.87 / 0.95 | 0/230 |
| 8 bit, **en yüksek genlikli 50 kare** | C7x | 0.818 | 0.892 | 0.17 / 0.20 | 1/230 |
| **16 bit, en yüksek genlikli 50 kare (repoda)** | **C7x** | **0.824** | **0.901** | **0.034 / 0.24** | **0/230** |

- **Kanıt:** "repoda" satırı `model/artifacts/derleme_raporu.json` (`kart_c7x_gelistirme_600`) ve "önceki teslim" satırı `docs/egitim_model2/tidl_dogruluk.json` (`artifacts16`) içinde. Öteki satırların ham çıktısı repoda yok; o günkü çalıştırma günlüğünden aktarıldı.
- **Belirti:** fark pencere kenarlarında değildi. Büyük genlikli (PGA > 150 mg) birkaç pencerenin orta karelerinde yoğunlaşıyordu. Asıl test setinde de C7x'in S kararı farklı çıkan 12 pencerenin hepsi 160-410 mg arasındaydı.
- **Yapısal neden değil:** derleyici adım 2×2'li 1×7 ve 1×5 evrişimler için "sınırlı doğrulama" uyarısı veriyordu.
  - Bu katmanlar matematiksel olarak eşdeğer bir biçime çevrildi: adım 1 evrişim ve birim ağırlıklı, adım 2×2'li 1×1 evrişim. Uyarı kalktı ama fark kalmadı.
  - Adım (1,2) TIDL'da desteklenmiyor; katmanlar CPU'ya düşüyor.
- **Neden aktivasyon aralığı:** kalibrasyon havuzun en yüksek genlikli 50 penceresiyle yapılınca fark ortadan kalktı. Tüm genlik aralığına yayılmış karelerde, büyük girdiler için aralık dar kalıyordu.
  - 16 bitte geniş aralık küçük değerleri bozmadı: P F1 ve gürültü alarmı CPU ile aynı.
  - İlk "katmanlı" denemede (genliğe göre eşit aralıklı seçim) yüksek genlikli kare sayısı azdı, o yüzden sonuç değişmemişti.
- **Seçim:** 16 bit, en yüksek genlikli kareler. `tidl_dogruluk.py` ile aynı oturumda kartta ölçülen model gecikmesi 16 bitte 2.06 ms, 8 bitte 1.72 ms. 0.3 ms kazanç; S F1'deki kayıp ve gürültü alarmı buna değmez. (Ana README'deki 2.37 ms resmî ölçüm aracıyla, başka bir oturumda alındı; bu iki sayı birbiriyle karşılaştırılmamalı.)
- **Veri ayrımı:** kalibrasyon havuzu STEAD eğitim bölümünden. Ölçüm pencereleri geliştirme bölümünden; olay paylaşmıyorlar.

## İkinci kartın gürültüsüyle eğitim denemesi (18.12.2026)

**Soru:** modele ikinci bir kartın gürültüsünü de göstermek genellemeyi artırır mı?

**Model 3:** model 2'nin tarifinin aynısı (`egit.py`, 30 dönem). Tek fark gürültü: oturum A (o1-01) ve oturum C'nin (o1-03) ilk %80'i. Kalibrasyon ve derleme aynı.

**Ölçüm:** iki ayrı 600 pencerelik geliştirme kümesi, `tidl_dogruluk.py`, TIDL 16 bit.
- Kümeler STEAD geliştirme olaylarıyla kuruldu.
- İlk kümenin gürültüsü A kaydının tamamından (nicemleme ölçümündeki küme). İki model de A'nın ilk %80'ini eğitimde gördü.
- İkinci kümenin gürültüsü C'nin son %20'sinden. Model 2 C'yi hiç görmedi; model 3 C'nin ilk %80'ini gördü.
- Gürültü pencerelerinin bir kısmına yapay darbe eklenir ve gürültü 2.5 kata kadar büyütülür. Bu yüzden kümeler kesintisiz kayıttan daha zordur.
- TIDL ve CPU iki modelde de aynı kararları verdi.

| | A gürültüsü (o1-01): P F1 / S F1 / gürültü alarmı | C gürültüsü (o1-03): P F1 / S F1 / gürültü alarmı |
|---|---|---|
| **Model 2 (repoda)** | **0.824 / 0.901 / 0 / 230** | 0.778 / 0.856 / 5 / 242 |
| Model 3 (A + C) | 0.820 / 0.884 / 2 / 230 | 0.794 / 0.873 / 0 / 242 |

Bu tablonun ham çıktısı repoya alınmadı; sayılar o günkü çalıştırma günlüğünden aktarıldı. Model 3 repoda değil.

**Sonuç:**
- **Kartlar arası fark var.** Model 2'nin P F1'i görmediği kartın gürültüsünde 4.6 puan düşük. Farkın bir kısmı, ilk kümedeki gürültünün eğitimde kısmen görülmüş olmasından gelebilir. O kartın kesintisiz iki kaydında (C ve D, toplam 162 dk) 1 yanlış alarm var.
- **İkinci kartın gürültüsünü eklemek karışık sonuç verdi.** O kartta iyileştirdi, ilk kartta S F1'i ve gürültü alarmını kötüleştirdi.
- **Repoda model 2 kaldı.** Asıl test seti ilk kartın gürültüsüyle (oturum B) kuruldu. Seçim yalnız geliştirme kümeleriyle yapıldı; model 3 test setinde çalıştırılmadı.
- **Final için:** daha çok kartın gürültüsü ve kartlar arası farka (sensör eğimi: x ekseninin ortalaması C'de -77 mg, A'da -17 mg) karşı veri artırma.
  - **Düzeltme (19.12.2026):** burada önceden "z ekseninin standart sapması C'de 4.0 mg, A'da 1.6 mg" yazıyordu. Bu, uzun float32 dizide toplama hatasıydı.
  - Float64 ile doğru değerler C'de 1.46 mg, A'da 1.58 mg. Yani iki kartın gürültü düzeyi benzer; kartlar arası fark ölçekte değil.

## Planlanan deney: kaydırmaya dayanıklı model (kabul ölçütü deneyden önce yazıldı; GitHub'a gönderim 18.12.2026 15:40:27, `135f007` ve `cc600c4`)

**Amaç:** girdi bir örnek kayınca P olasılığının değişmesini azaltmak (README, "Adım zamanlamasına duyarlılık").

**Adaylar** (tarif, veri, dönem sayısı ve 0.5 eşiği model 2 ile aynı):
1. Her 2 adımlı evrişimden önce sabit [1, 2, 1]/4 alçak geçiren süzgeç (blur-pool). Derinlemesine evrişimdir; TIDL'ın desteklediği bir katman.
2. Eğitimde tutarlılık kaybı: aynı pencerenin bir örnek kaydırılmış kopyasıyla çıktı farkı cezalandırılır.

**Seçimde kullanılan veri:** yalnız A tabanlı 600 pencerelik geliştirme kümesi (nicemleme ölçümündeki küme) ve A kaydı. B, C, D ve E yalnız raporlama içindir; seçimde kullanılmaz.

**Kabul ölçütleri** (hepsi gerekli):
1. Geliştirme kümesinde P F1 en az 0.814 ve S F1 en az 0.891.
   - Bu eşikler, model 2'nin aynı A tabanlı geliştirme kümesindeki değerlerinden (0.824 / 0.901, yukarıdaki "Nicemleme" tablosu) 0.01 düşülerek bulundu.
   - Test setindeki sayılarla (0.838 / 0.915) ilgisi yok.
2. Hizalama tutarlılığı, geliştirme kümesinin gürültü pencerelerinde, 8 kaydırmayla (0-7 örnek):
   - pencere başına en büyük P olasılığının kaydırmalar arasındaki farkının medyanı, model 2'ye göre en az %50 küçük;
   - en az bir kaydırmada 0.5'i aşan gürültü penceresi sayısı, model 2'den fazla değil.
3. A kaydında 10 başlangıçlı sürekli taramada yanlış alarm, model 2'den fazla değil.
4. TIDL: ağ tek alt graf olarak C7x'te; C7x ile CPU arasındaki P F1 farkı en fazla 0.01; kartta model gecikmesi en fazla 3.5 ms.

**Ölçüm araçları ve model 2'nin tabanı** (yalnız geliştirme verisi, 18.12.2026 akşamı, adaylar eğitilmeden önce):
- Aday 1: `egit.py --varyant bulanik`. Aday 2: `egit.py --tutarlilik 1.0` (ağırlık deneyden önce 1.0 olarak sabitlendi).
- Ölçüt 2: `training/kaydirma_tutarliligi.py`. A'nın son %20'sinden 2 s aralıklı, boşluksuz 240 pencere; her biri 0-7 örnek kaydırılır.
  - Model 2: fark medyanı 0.0185 (aday için sınır: en fazla 0.0093), %90'lık 0.081; eşiği aşan pencere 0 (`docs/tutarlilik_model2_dev.json`).
- Ölçüt 3: `training/surekli_alarm.py --kayit <A> --kaydirma 0 0.01 … 0.09`.
  - Model 2: 10 başlangıçta toplam 429 dk, 0 yanlış alarm; P olasılığının %99'luk değeri 0.18-0.27 (`docs/surekli_model2_A.json`, CPU, adaylar eğitilmeden önce).

**Karar son saati:** 19.12.2026 22:00.
- Ölçütler sağlanmazsa model 2 kalır; deney "denendi, alınmadı" diye buraya yazılır.
- Sağlanırsa 20.12.2026'da resmî ölçüm yenilenir. B, C, D ve E sonuçları, iyi ya da kötü, iki model için de raporlanır.

**Sonuç (GitHub'a gönderim 18.12.2026 21:58:33, `829d458`): iki aday da reddedildi, repoda model 2 kaldı.**
- Eğitim tarifi model 2 ile aynı (30 dönem × 1200 adım, tohum 11, A gürültüsü 0:0.8). Adaylar RunPod A4000'de paralel eğitildi.
- Eğitim içi geliştirme ölçümü (3000 pencere) yalnız bilgi içindir: P F1 model 2'de 0.726 (dönem 24), bulanık adayda 0.718 (27), tutarlılık adayında 0.715 (26).

| Ölçüt | Gereken | Aday 1: bulanık (blur-pool) | Aday 2: tutarlılık kaybı |
|---|---|---|---|
| 1. Geliştirme kümesi (600 pencere, CPU) P / S F1 | en az 0.814 / 0.891 | 0.825 / 0.893, geçti | 0.819 / **0.876, geçmedi** |
| 2. Kaydırma farkının medyanı (model 2: 0.0185) | en çok 0.0093 | **0.0139 (%25 azalma), geçmedi** | **0.0098 (%47 azalma), geçmedi** |
| 2. En az bir kaydırmada eşiği aşan gürültü penceresi | en çok 0 | 0, geçti | 0, geçti |
| 3. A'da 10 başlangıçta yanlış alarm (model 2: 0) | en çok 0 | 0, geçti | 0, geçti |
| 4. TIDL alt graf sayısı | 1 | **4, geçmedi** | 1, geçti |
| 4. C7x (x86 öykünmesi) ile CPU P F1 farkı | en çok 0.01 | 0 | 0.002, geçti |

- **Plandan sapma (ölçüt 4):** plan C7x/CPU farkının ve gecikmenin kartta ölçülmesini istiyordu.
  - Adaylar 1. ve 2. ölçütten zaten kaldığı için kart randevusu kullanılmadı. C7x/CPU farkı x86 öykünmesinde ölçüldü; gecikme ölçülmedi.
  - Kararı bu sapma değiştirmez.
- **Ölçütlerin dışında kalan bir kötüleşme:** iki aday da geliştirme kümesinin 230 gürültü penceresinin 4'ünde alarm verdi; model 2'de bu sayı 0.
- **Uçlarda iyileşme var ama ölçüt medyan:** kaydırma farkının %90'lık değeri 0.081'den 0.042'ye (bulanık) ve 0.031'e (tutarlılık) indi. En büyük fark 0.130'dan 0.046'ya ve 0.079'a indi. Ölçüt önceden medyan üzerine yazıldığı için değiştirilmedi.
- **Plandaki bir yanlış (düzeltme):** "Derinlemesine evrişimdir; TIDL'ın desteklediği bir katman" doğru değilmiş.
  - TIDL 11.0, 1x3 çekirdekli, adım 1 derinlemesine evrişimi desteklemiyor (derleme günlüğü: "Depthwise convolution layer with Kernel 1x3 and Stride 1x1 is not supported").
  - Bulanık adayın ağı bu yüzden 4 alt grafa bölündü; süzgeç katmanları CPU'da kaldı.
- **Hat hatası:** bulanık adayın ilk ONNX aktarımı, varyant verilmediği için varsayılan mimariyle denendi ve hata verdi. `onnx_aktar.py` artık varyantı eğitim dosyasından okuyor (`493274c`); model 2'nin aktarımı bu sürümle bayt bayt aynı (`cbb5019d…`).
- **Çalıştırılmayanlar:** adaylar test setinde, B'de ve C-E kör kayıtlarında çalıştırılmadı; kabul edilmeyen bir model için gerekmiyordu.
- **Final için:** süzgeci TIDL'ın desteklediği biçimde kurmak (ör. sabit ağırlıklı tam evrişim), tutarlılık ağırlığını yalnız geliştirme verisiyle taramak ve gürültü alarmındaki artışı incelemek.
- **Kanıt:** `docs/kaydirma_deneyi_20261218/`. Her aday için `tidl_dogruluk.json`, `surekli_A.json`, `derleme_raporu.json`, `ozet.json` ve `gunluk.csv`; ölçüt 2 için `olcut2_kaydirma_tutarliligi.json`; ONNX SHA-256 değerleri.

## Planlanan sınama: gerçek ivmeölçer kayıtları (plan sonuçlardan önce yazıldı; GitHub'a gönderim 18.12.2026 19:24:53, `c35f636`)

**Amaç:** test setindeki depremler hız ölçer kayıtlarının türeviyle ivmeye çevrilir (yarı sentetik). Bu sınama, modelin
gerçek ivmeölçer (kuvvetli yer hareketi, kanal kodu HN) dalga biçiminde de çalışıp çalışmadığını gösterir.

**Veri:**
1. Önce STEAD'in test bölümündeki (olaylar `source_id`'ye göre eğitimden ayrık) HN kayıtları.
2. STEAD test bölümünde 100'den az HN olayı varsa INSTANCE veri setinin (Michelini vd. 2021) HN kayıtları. Bu kayıtlarda eğitimle olay paylaşımı olamaz, çünkü model INSTANCE'ı hiç görmedi.
3. İkisi de olmazsa sınama yapılmadı diye yazılır.

**Hazırlık** (test setiyle aynı, tek fark türev alınmaması):
- Kayıt zaten ivme olduğu için türev alınmaz.
- 1-20 Hz bant geçiren süzgeç, 100 Hz.
- Tepe ivme 5-400 mg arasında log-düzgün, rastgele 3B dönüş.
- Oturum B gürültüsüne eklenir. P 2-10. saniyede; olay başına bir kayıt; en çok 240 olay; tohum 2027.

**Veri kararı (dalga verisine bakmadan önce; GitHub'a gönderim 18.12.2026 20:02:55, `977a298`):**
- STEAD'de 59 461 HN kaydı var; hepsinin türü `noise`, yani deprem içeren HN kaydı yok. Bu yüzden 2. seçeneğe, INSTANCE'a geçildi.
- Kaynak: SeisBench'in `InstanceGM` kopyası (yer hareketi birimleri, CC BY 4.0, doi:10.13127/INSTANCE).
  - 167 GB'lık dalga dosyası indirilmez; seçilen kayıtlar HTTP aralık okumasıyla alınır.
- Seçim, test setinin süzgeçleriyle:
  - HN kanalı; P ve S okuması var; S-P 0.3-25 s; mesafe en çok 150 km; ortalama SNR en az 10 dB;
  - olay başına bir kayıt; tohum 7 ile karıştırılıp ilk 300 olay okunur.
- Kesit: INSTANCE kayıtları 120 s. 60 s'lik kesit alınır; P'nin kesitteki yeri, STEAD test havuzundan rastgele seçilen bir kaydın P yerine eşittir (4-9 s).
  - Böylece pencerede P, teslimdeki test setindeki gibi 2-10. saniyeye düşer. S kesitin dışında kalırsa kayıt alınmaz.
- Pencereler `test_seti_olustur.py` ile kurulur: 240 deprem, 96 gürültü, 32 darbe, tohum 2027 (teslimdeki test setinin tarifi).

**Ölçüm:** model 2, eşikler ve kurallar `3ed12fc`'deki gibi. Değerlendirme `degerlendir.py` ile CPU'da:
- P F1 (±0.5 s), S F1, aynı pencerelerde STA/LTA;
- MMI bantlarına göre P duyarlılığı.

**Raporlama:** sonuç ne olursa olsun ana README'ye yazılır; teslimdeki test setiyle (0.838) yan yana.
Bu sınamanın sonucuna göre model, eşik ya da kural değiştirilmez.

**Sonuç (GitHub'a gönderim 18.12.2026 20:22:16, `219d8bb`):** model 2'nin P F1'i 0.771 (teslimdeki test setinde 0.838), S F1'i 0.834, STA/LTA'nınki 0.456. Gürültü ve darbe pencerelerinde alarm yok. Ayrıntı ve tablo: ana README, "Gerçek ivmeölçer kayıtlarıyla ek sınama"; ham sonuç `docs/hn_sinama_20261218.json`.

## Derleme sorunlarında yedek yollar

| Belirti | Yapılacak |
|---|---|
| Kartta "Network version ... Expected ..." | Derleme etiketi kart yazılımıyla uyuşmuyor; `11_00_06_00` dışında bir etiket kullanılmış olabilir |
| Alt graf sayısı > 1, bir düğüm CPU'da | `derleme_raporu.json` ve `tempDir/runtimes_visualization.svg`'de düğümü bul. Genişlemeli evrişimse `--varyant genislemesiz` |
| Adım (2,2) evrişim desteklenmiyor | Adım 1 evrişim + ayrı alt örnekleme ya da girişi 2B'ye katlama (8×375) |
| 8 bit doğruluk düşük (olasılık farkı > 0.1) | `--olcek-turu 4`, sonra ilk katman 16 bit, sonra `--bit 16` |
