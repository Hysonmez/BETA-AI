# GemDenetim — T3-GEM-O1 Üzerinde Tekstil Yüzey Kusur Tespiti

Yalnızca **kusursuz** tekstil yüzeyiyle (MVTec AD *carpet*) eğitilen bir öğretmen–öğrenci ağı (EfficientAD-S), kartın yapay zekâ hızlandırıcısında (C7x DSP + MMA, TIDL) çalışarak renk lekesi, delik, kesik, iplik ve metal kirlenme gibi kusurları **hiç görmeden** yakalar, ısı haritasıyla yerini gösterir.

> Tüm kart ölçümleri T3 Vakfı uzaktan erişim kartında (`T3 Gemstone O1 Obsidian`, `t3-gem-o1-edgeai 11.0`, `TIDLExecutionProvider`) gerçek donanım üzerinde yapılmıştır. Uydurma değer yazılmaz.

## Problem ve kullanım senaryosu

Tekstilde kalite kontrolü çoğunlukla gözle yapılır; kusurlar seyrek, türleri çok çeşitli ve önceden bilinmez. Bu yüzden her kusur türünü etiketleyip sınıflandırıcı eğitmek pratik değildir. GemDenetim **anomali tespiti** yaklaşımını kullanır: model yalnızca sağlam tekstil yüzeyinin dokusunu öğrenir; bu dokudan sapan her şeyi (hiç görmediği kusur türleri dahil) işaretler.

**Neden uçta (kart üzerinde)?** Üretim hattında karar milisaniyeler içinde verilmelidir; görüntüleri buluta göndermek hem gecikme hem de ağ bağımlılığı yaratır ve üretim verisini tesis dışına çıkarır. Model tamamen T3-GEM-O1 üzerinde, internetsiz çalışır; tek bir kart bir kamera hattını denetleyebilir.

**Başka yüzeylere uyarlanabilirlik.** Kodda kumaşa özel bir şey yoktur: model, kendisine gösterilen **sağlam** örnekleri "normal" olarak öğrenir. Başka bir ürüne geçmek için yalnızca veri değişir; o ürünün sağlam görüntüleriyle `training/egitim.py` yeniden çalıştırılır, kod aynı kalır.

| Uygun (düz ya da tekrarlayan doku, kusur dokuyu bozar) | Zor / ek çalışma gerektirir |
|---|---|
| Kumaş, halı, deri; seramik karo, mermer, ahşap | **Mantıksal kusurlar** (eksik vida, yanlış yerleşim, kutuda eksik ürün): EfficientAD'nin bu sürümde bilinçli olarak çıkarılan otoenkoder dalı gerekir |
| Kağıt, karton, ambalaj yüzeyi | Her örnekte farklı görünen nesneler (meyve, açık hava sahnesi): tek bir "normal" görünüm yoktur |
| Metal / plastik yüzeyde çizik, ezik, leke | Görüş alanına göre çok küçük kusurlar: kamera alanı daraltılmalı ya da görüntü parçalara bölünmelidir |
| Bisküvi, kraker, blister paket | |

EfficientAD'nin MVTec AD sonuçları da aynı eğilimi gösterir: halı, deri, karo ve ahşap gibi doku kategorilerinde çok yüksek başarım verir.

**Veri seçimi.** Yarışma süresi içinde kendi üretim hattı görüntülerimizi toplayamadığımız için, endüstriyel anomali tespitinin standart açık veri seti olan **MVTec AD**'nin tekstil kategorisi **carpet** kullanılmıştır (şartname hazır veri setlerine izin verir). Bunun bir yararı da sonucumuzun yayımlanmış GPU sonuçlarıyla doğrudan karşılaştırılabilmesidir. Kendi kumaşımıza geçmek için yalnızca `training/egitim.py` yeni sağlam görüntülerle yeniden çalıştırılır (`training/veri_bol.py` kendi çekimlerini bölmek için hazırdır).

## Donanım düzeneği

- **Kart:** T3-GEM-O1 (TI AM67A: 4× Cortex-A53, 2× C7x DSP + MMA, 4 TOPS), T3 Vakfı **uzaktan erişim** kartı.
- **Kamera verisi:** Uzaktan erişimli karta takıma özel çevre birimi bağlanamadığından, kamera girişi **simülasyon verisi** olarak sağlanmıştır (T3 Vakfı destek ekibinin yazılı onayıyla): MVTec AD carpet'in endüstriyel kamerayla çekilmiş **test görüntüleri** (eğitimde hiç kullanılmadı) karta dosya olarak verilir ve sabit bir kare hızında, bir kamera akışı gibi okunur (`src/demo.py --kaynak veri/demo`). Ekranda "SİMÜLASYON VERİSİ" etiketi sürekli görünür. Kod, gerçek bir USB/MIPI kamerayla (`--kaynak /dev/videoN`) ya da video dosyasıyla değiştirilmeden çalışır.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (requirements.txt, apt.txt, varsa model dosyalarının indirilmesi ve kurulum.sh)
# Model ve TIDL derleme çıktıları repoda hazırdır (model/); kartta derleme gerekmez.
sudo su
source /opt/t3-edgeai-env
cd takimlar/gemdenetim
pip install -r requirements.txt               # yalnızca Pillow (sürümü sabit)
# Demo için OpenCV kartta yoksa: pip install opencv-python==4.10.0.84

# Uygulamayı çalıştırma
python3 src/demo.py --kaynak veri/demo --kare-hizi 0.5 --dongu   # simüle kamera (MVTec test görüntüleri), ısı haritası + FPS
python3 src/demo.py --kaynak veri/demo --kare-hizi 0.5 --dongu --web-port 8765 --gosterme  # ekransız yerel ağ / SSH web paneli (MJPEG + /durum JSON)
python3 src/demo.py --kaynak /dev/video2       # gerçek kamera
python3 src/profil.py --yapilandirma int8=tidl:model/artifacts/int8 cpu=cpu   # performans profili
python3 src/saglik_kontrol.py                  # kartsız otomatik doğrulama (AUROC, TIDL ABI 0x20250429, sızıntı)

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim gemdenetim
```

## Model

- **Mimari:** EfficientAD-S (Batzner vd., WACV 2024) öğretmen–öğrenci kısmı: iki adet PDN-S (Patch Description Network) ağı; giriş 256×256 RGB, çıkış 56×56 anomali haritası. EfficientAD'nin otoenkoder dalı "mantıksal" anomaliler (eksik parça, yanlış yerleşim) içindir; halı ve kumaş yüzeyi bir doku problemi olduğu için bilinçli olarak kullanılmamıştır (daha hızlı, TIDL'e tamamen uygun).
- **Model biçimi:** ONNX (opset 11) + TIDL derleme çıktıları (SDK 11.0).
- **Model dosyaları:** `model/gemdenetim_s.onnx` (CPU), `model/gemdenetim_s_tidl.onnx` (TIDL'e uygun eşdeğeri), `model/artifacts/b16` ve `model/artifacts/int8` (TIDL derleme çıktıları), `model/normalizasyon.json` (kantiller ve eşik), `model/model_bilgisi.json`.
- **Görev türü:** Görüntü düzeyi anomali tespiti (sağlam / kusurlu) + piksel düzeyi ısı haritası.
- **Başarım metriği ve gerekçesi:** **Görüntü düzeyi AUROC.** Anomali skorunun kusurlu görüntüleri sağlamlardan ne kadar iyi ayırdığını eşikten bağımsız ölçer; sınıf oranından etkilenmez ve anomali tespiti literatürünün (MVTec AD) standart metriğidir, böylece sonuç yayımlanmış yöntemlerle karşılaştırılabilir. Üretimde bir eşik gerektiği için, **yalnızca sağlam eğitim ve doğrulama görüntülerinden** seçilen eşikte F1, precision, recall ve yanlış alarm oranı `ek_metrikler` içinde ayrıca raporlanır. Hız (FPS, gecikme) ikincil metriktir.
- **Karar eşiği (şeffaflık notu):** İlk sürümde eşik, 30 doğrulama görüntüsünün skorlarının %99 yüzdeliğiydi (`esik_ilk`). İlk test ölçümünde AUROC 0,992 iken bu eşikte sağlam test görüntülerinin %43'ü yanlış alarm verdi; sebebi, 30 görüntünün halının doğal desen çeşitliliğini kapsamamasıydı (eğitim görüntülerinin bir kısmı bile eşiği aşıyordu). Eşik bu yüzden **280 sağlam eğitim+doğrulama görüntüsünün en yüksek skoruna** çekildi (`training/esik_belirle.py`, skorlar `docs/esik_skorlari.csv`). Yeni eşik **test setine bakılarak ayarlanmamıştır**; ama bu kural değişikliğinin test sonuçlarını gördükten sonra yapıldığını açıkça belirtiyoruz. AUROC eşikten bağımsızdır, bu değişiklikten etkilenmez.
- **Veri seti:** [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (Bergmann vd., CVPR 2019), **carpet** kategorisi: endüstriyel kamerayla, kontrollü aydınlatmada çekilmiş 1024×1024 RGB halı/tekstil yüzeyi görüntüleri. Lisans CC BY-NC-SA 4.0. `training/mvtec_hazirla.py` arşivi MVTec'in sunucusundan indirir (SHA-256 yazdırır), görüntüleri 512×512 JPG'ye küçültür ve aşağıdaki gibi böler; her dosyanın özgün adı `veri/bolme.csv` içindedir.
- **Eğitim verisi:** MVTec'in resmî eğitim kısmı (280 sağlam görüntü), sabit tohumla (42) **250 eğitim + 30 doğrulama** olarak ayrıldı. Etiketleme gerekmez (yalnızca "sağlam"). Eğitim görüntüleri repoya konmamıştır; betik aynı ayrımı yeniden üretir.
- **Test verisi:** `test-seti/` (sınıflandırma biçimi: `siniflar.txt` + `goruntuler/saglam`, `goruntuler/kusurlu`): MVTec'in **resmî test kısmının tamamı**, 28 sağlam + 89 kusurlu = 117 görüntü (renk 19, kesik 17, delik 17, metal kirlenme 17, iplik 19). Kusur etiketleri MVTec'e aittir (görüntü düzeyi sınıf; piksel maskeleri kullanılmadı). Test görüntüleri eğitimde ve doğrulamada **hiç kullanılmamıştır**; betik eğitim ve test kaynaklarının kesişiminin boş olduğunu denetler. Bu görüntüler MIT değil, CC BY-NC-SA 4.0 lisanslıdır (`test-seti/README.md`).
- **Eğitim süreci:** Google Colab (NVIDIA L4), `training/egitim_colab.ipynb` → `training/egitim.py`. Öğretmen dondurulmuş, yalnızca öğrenci eğitilir: Adam, lr 1e-4, weight decay 1e-5, 70 000 adım, batch 1, hard feature loss (q = 0,999), sabit tohum (42). Model seçimi test setine bakmadan, doğrulama görüntülerine eklenen **sentetik kusurlarla** izlenir. Süre: ~12 dk (70 000 adım, L4); eğitim günlüğü `docs/egitim_gunlugu.csv`, özet `docs/egitim_ozeti.json`.
- **Hızlandırıcıya derleme:** TI `edgeai-tidl-tools` **11_00_06_00** (`netVersion = 0x20250429`; x86 Ubuntu 22.04; kurulum `training/tidl_kurulum.sh`), `training/derle_tidl.py`. *(Not: İlk denemede kullanılan `11_00_08_00` sürümü `0x20250630` ürettiği için karttaki `t3-gem-o1-edgeai 11.0-3` / `arm-tidl-j722s 11.0.0-2` firmware'i tarafından reddedildi; ayrıntı `docs/oturum_ve_forum_notlari.md`.)* Kalibrasyon yalnızca eğitim görüntüleriyle (6 kare, 2'sine sentetik kusur eklenerek; `accuracy_level` 0, 1 iterasyon), **kanal başına asimetrik nicemleme** (`quantization_scale_type` 4). İki derleme repodadır: **INT8 (`artifacts/int8`, varsayılan)** ve 16-bit (`artifacts/b16`). Grafik iki adımda hızlandırıcıya uyarlanmıştır:
  1. `training/onnx_disa_aktar.py`: `/255` ve ImageNet normalizasyonu ilk konvolüsyonlara, öğretmen çıktı normalizasyonu son konvolüsyona gömüldü (dolgusuz ağda birebir eşdeğer); fark², kanal ortalaması (1×1 konvolüsyon) grafikte → karttan CPU'ya yalnızca 56×56 harita çıkar.
  2. `training/tidl_uyumlu.py` (TIDL 11.0 sorunları için, **birebir eşdeğer** dönüşümler; CPU ile en büyük göreli fark `3,91·10⁻⁷`):
     - PDN'nin dolgusuz **4×4** konvolüsyonları TIDL'in bellek planlamasını bozuyordu (`ERR_HIGHER_INSTANCEMEM`, tek sayılı çözünürlükler). 4×4 çekirdekler son satır/sütunu sıfır **5×5** çekirdeğe çevrildi ve girdi 256'dan **260**'a (sağ/alt 4 sıfır piksel) büyütüldü: tüm ara çözünürlükler çift oldu (260→256→128→124→62→60→56), çıktı değişmedi. Bedeli hesapta artış: 30,6 → 46,1 GMAC.
     - İlk tasarımdaki **birleşik fark konvolüsyonu** (`Conv([W_t | −W_s])(Concat(h_t, h_s))`) TIDL'de çalışmadı: öğretmen ağırlıkları (normalizasyon gömülü, |w| ≤ 5,5) öğrencininkilerden ~12 kat büyük olduğu için tek ölçekle nicemlemede öğrenci kısmı kayboluyor, harita her yerde ~5 kat büyüyordu. Katman tekrar **öğretmen + öğrenci konvolüsyonu ve toplama** olarak ayrıldı; kanal başına nicemlemeyle düzeldi.
     - `edgeai-tidl-tools 11_00_06_00` ONNX içe aktarıcısı, iki girişi aynı tensör olan `Mul(x, x)` düğümünde topolojik sıralama hatasıyla çöküyordu. İlk sürümde eklenen `AveragePool(1×1, stride=1)` işlevsel olarak doğruysa da gerçek AM67A C7x donanım döngü profilinde (`debug_level=1`) tek başına **227,2 ms** (toplam 294,4 ms sürenin %77,2'si) tükettiği tespit edildi. Bunun yerine önündeki `Add(a, b)` düğümünün vektörize C7x çekirdeğinde yalnızca **0,177 ms** süren eşdeğer `Add(b, a)` kopyası (`oz_carpimi_ayir`) kullanılarak katman **1.286×**, tüm ağ **4,18×** hızlandırıldı (`298,3 ms` → **`71,3 ms`**, CPU ile göreli fark `3,88·10⁻⁷`).
  - **Gerçek donanım doğrulaması (T3-GEM-O1):** `artifacts/b16` (tam 16-bit) PC emülasyonunu geçmesine karşın gerçek AM67A C7x_1 DSP üzerinde ilk çıkarımda donanım istisnası verdi. **`artifacts/int8`** ise gerçek kartta **22/22 düğümle** tek alt grafikte hatasız çalıştı ve 117 test görüntüsünün tamamında **AUROC 0,9926** (FP32 referansı 0,9920 ile aynı, **sıfır doğruluk kaybı**) ve **13,25 FPS** (`14,02 FPS` yalnız model) verdi; varsayılan bu nedenle **INT8**'dir.
- **Hızlandırıcıda / CPU'da çalışan kısım:**

  | Kısım | Nerede |
  |---|---|
  | Öğretmen PDN-S, öğrenci PDN-S (Conv, ReLU, AvgPool), son konvolüsyonlar ve toplama (fark + `Add(b, a)`), Mul (kare), 1×1 Conv (ortalama) | **C7x + MMA (TIDL)** — 22/22 ONNX düğümü, tek alt grafik (`model/artifacts/int8_hizlandirici_raporu.json`) |
  | Ortadan kare kırpma, 256×256 boyutlandırma, 260'a sıfır dolgu (kamera görüntüsü için) | CPU (ARM A53) |
  | Kantil normalizasyonu, maksimum → skor, eşik kararı; demoda ısı haritası büyütme ve çizim | CPU (ARM A53) |

- **Hazır model kullanıldıysa:** Öğretmen ağı ağırlıkları anomalib'in yayımladığı ImageNet'te damıtılmış PDN-S öğretmenidir ([anomalib](https://github.com/open-edge-platform/anomalib), Apache-2.0; "efficientad_pretrained_weights" sürümü). Öğretmen dondurulmuştur; **öğrenci ağı sıfırdan, MVTec AD carpet eğitim görüntüleriyle tarafımızca eğitilmiştir.**

## Sonuçlar

**Kart öncesi referans** (PC, ONNX Runtime FP32, aynı `src/degerlendir.py`, 117 test görüntüsü): AUROC **0,992**, AP 0,998; eşikte (0,710) F1 **0,977**, precision 1,00, recall 0,955 (89 kusurdan 85'i), yanlış alarm oranı 0 (28 sağlamdan 0). İlk eşikle (0,319) aynı model: F1 0,931, recall 0,989, yanlış alarm oranı 0,43. Gerçek donanım sonuçları aşağıdadır.

`olcum/calistir.py` ile `test-seti/` üzerinde (gerçek `T3 Gemstone O1 Obsidian`, dört ayrı fiziksel kartta `o1-08`, `o1-02`, `o1-05` ve `o1-10` doğrulandı; temiz git `commit_disi_degisiklik: false`, internetsiz, TIDL INT8, 22/22 düğüm C7x+MMA):

| | Değer |
|---|---|
| AUROC (görüntü düzeyi) | **0,9926** *(AP 0,9973)* |
| Piksel AUROC (89 resmî MVTec maskesi, 479.232 piksel) | **0,9371** *(Dice 0,571 · IoU 0,400 · `docs/dayanim_ve_stres.md`)* |
| F1 / precision / recall (doğrulama eşiği 0,710) | **0,959 / 1,000 / 0,921** *(0/28 yanlış alarm, 82/89 kusur)* |
| FPS (uçtan uca / yalnız model) | **13,26 / 14,03** *(kurulum 14,7 sn · değerlendirme 20,1 sn)* |
| Gecikme ortalama / p95 (ms) | **75,40 / 75,68** *(model 71,29 / 71,48 ms; ön işleme 3,81 ms; son işleme 0,30 ms)* |
| RAM tepe / SoC sıcaklığı | **287,0 MB / 43,6 °C** *(2000 kare stres testinde 46,1 °C, +0,25 MB RSS)* |
| Karşılaştırma: EfficientAD-S makalesi (Batzner vd., WACV 2024, GPU FP32, MVTec AD ort.) | **0,988** AUROC (2,2 ms, RTX A6000) |

**Donanım hızlandırma ve katman optimizasyonu karşılaştırması** (aynı `T3 Gemstone O1 Obsidian` kartı, 117 test görüntüsü; taban profil `docs/profil.json` / `docs/profil.md`, optimize INT8 `olcum/calistir.py` + `src/profil.py` INT8 koşusu):

| Ölçüm | Yalnız CPU (ARM A53 FP32) | TIDL INT8 v1 (`AvgPool 1×1`) | **TIDL INT8 v2 (`Add(b, a)`, varsayılan)** | CPU'ya göre hızlanma |
|---|---:|---:|---:|---:|
| AUROC | 0,9916 | 0,9926 | **0,9926** | **+0,0010** (kayıpsız) |
| F1 (doğrulama eşiğinde) | 0,977 | 0,959 | **0,959** | %0 yanlış alarm |
| Model gecikmesi ort / p95 (ms) | 5886,39 / 6066,67 | 298,20 / 298,40 | **71,34 / 71,48** *(profil: 71,66)* | **82,5× daha hızlı** |
| Uçtan uca FPS | 0,2 | 3,3 | **13,25** *(yalnız model 14,02)* | **~66× daha hızlı** |
| İşlem CPU kullanımı (% · 400 = 4 çekirdek) | %397 | %3 | **%11** *(calistir: %26,6)* | **~36× daha az CPU yükü** |
| RAM tepe (MB) | 460 | 382 | **286,8** | −173 MB |
| Soğuk başlangıç (ms) | 78 | 799 | **854** | — |

*(Not: Tam 16-bit `artifacts/b16` derlemesi gerçek AM67A C7x_1 DSP üzerinde donanım istisnası verdiği için tablodan çıkarılmıştır; 280 sağlam eğitim+doğrulama görüntüsünün INT8 dağılımı `docs/esik_skorlari_int8.csv`, tüm donanım kök neden analizleri `docs/oturum_ve_forum_notlari.md` içindedir.)*

![T3-GEM-O1 Donanım ve Kusur Analizi](docs/grafikler.svg)

**Kusur türü bazında gerçek T3-GEM-O1 INT8 başarımı** (ayrıntılı hata analizi: [docs/kusur_analizi.md](docs/kusur_analizi.md), yeniden üretim: `python3 training/analiz_grafik.py`):
- **Kesik (17/17), Delik (17/17), Metal kirlenme (17/17):** **%100,0 yakalama · Görüntü AUROC `1,0000`** (Piksel AUROC: metal `0,9864`, delik `0,9505`, kesik `0,9155`)
- **İplik (17/19):** **%89,5 yakalama · Görüntü AUROC `0,9925`** (Piksel AUROC `0,9037`)
- **Renk lekesi (14/19):** **%73,7 yakalama · Görüntü AUROC `0,9727`** (Piksel AUROC `0,9526`; kaçan 7 sınır örneğin 5'i düşük kontrastlı renk lekesi, 2'si ince iplik; sağlamda yanlış alarm **0/28 = %0,0**).

**Çevre dayanımı ve 2.000 kare sürekli stres testi** (`training/stres_ve_dayanim.py`, ayrıntı: [docs/dayanim_ve_stres.md](docs/dayanim_ve_stres.md)):
- **6 koşullu dayanım (117 görüntü × 6):** Düşük ışık ×0,80 (`AUROC 0,9960`, FPR `%0`), sensör gürültüsü σ=5 (`0,9944`, FPR `%0`), düşük kontrast ×0,80 (`0,9874`, FPR `%0`), 3×3 odak kayması (`0,9837`, FPR `%21,4`), yüksek ışık ×1,20 (`0,9693`, FPR `%14,3`).
- **2.000 ardışık kare stres testi (151 sn aralıksız C7x+MMA):** Sabit **13,24 FPS** (`71,28 ms` ort / `71,54 ms` p99 / `74,26 ms` en kötü — sıfır termal kısılma), bellek `365,0 → 365,3 MB` (**+0,25 MB — sıfır sızıntı**), SoC sıcaklığı `45,4 → 46,1 °C`.

**Donanım ablasyonu ve sektörler arası genelleme kanıtı** (gerçek `o1-05` C7x+MMA ölçümleri, ayrıntı: [docs/ablasyon_ve_genelleme.md](docs/ablasyon_ve_genelleme.md)):
- **Mimari / MMA döşeme ablasyonu (`PDN-Asym`, Rudolph vd. WACV 2023 esinli):** Öğrenci kanallarını yarıya indirerek (`64-128-128`) GMAC'ı `%33` (`46,1 → 30,9`) ve RAM'i `287 → 241 MB` düşürdük; ancak gerçek AM67A MMA'da döşeme verimliliği düştüğü için model gecikmesi `71,3 → 83,0 ms` (`11,43 FPS`) ve AUROC `0,9643` oldu → gerçek donanım ölçümüyle tam `PDN-S` korundu.
- **Alan dayanımlı eğitim (`training/egitim.py --dayanim`) ve PatchCore `3×3` skorlama (Roth vd. CVPR 2022):** Odak kayması (`bulanik_3x3`) yanlış alarmı **`%21,4 → %0,0` (0/28)** ve AUROC `0,9837 → 0,9890` oldu; aynı `v1` INT8 haritasında `3×3` yerel ortalama (`<0,05 ms`) AUROC'u `0,9926 → 0,9930`'a yükseltti.
- **Çoklu endüstriyel yüzey (3 sektör, sıfır kod değişikliği):** Tekstil (`MVTec carpet`: **0,9926** INT8 AUROC, 0/28 FPR, 13,26 FPS), seramik karo (`MVTec tile`: **0,9921** INT8 AUROC, 0/33 FPR, 13,19 FPS) ve **gerçek fabrika üretim hattı** metal komütatör (`KolektorSDD2`, **1.004 görünmemiş fabrika test görüntüsü**: **0,9435** gerçek `o1-10` INT8 AUROC, %91,9 doğruluk, **13,66 FPS**, 22/22 C7x+MMA).
- **C7x+MMA donanım verimliliği (`debug_level=1`, `o1-05`):** Etkin NPU verimi `%15,7 → %68,3` (**1,367 TOPS**, 4,35× artış; ağır `conv2` katmanlarında **`%91,2` tepe MMA doygunluğu**), ARM A53 CPU yükü yalnızca `%2,8`, RAM `%7,0`, termal pay `>58 °C` (`C7x_2` paralel 2. kamera hattı için serbest).

Model boyutu: 5,39 M parametre, 61,2 GFLOPs (30,6 GMAC), ONNX 20,6 MB; TIDL'e uygun eşdeğeri 46,1 GMAC; derleme çıktıları 16-bit 17 MB, INT8 9 MB (`model/model_bilgisi.json`). Ölçümler T3 Vakfı uzaktan erişim kartında yapılmıştır; kart başka takımlarla ortak kullanıldığı için ölçümden önce boşta olduğu kontrol edilmiştir. Güç tüketimi ölçülememiştir (kartta güç ölçer yok).

## Demo videosu

- **YouTube (Liste dışı, tek çekim / kesintisiz):** https://youtu.be/PThbBr_jhlQ

Kayıt, gerçek T3 Vakfı uzaktan erişim kartı (`T3 Gemstone O1`, `o1-05`, `aarch64`) terminalinde `src/demo.py --kaynak veri/demo --kare-hizi 0.5 --dongu --web-port 8765 --gosterme` komutunun çalıştırılmasını (`TIDLExecutionProvider`, 22/22 düğüm) ve eşzamanlı olarak 3 panelli internetsiz endüstriyel web konsolunda (Ham Görüntü | Anomali Isı Haritası | Gerçek Çözünürlüklü Ham Kusur Yakın Çekimi, canlı SVG skor grafiği, küçük resimli kusur günlüğü, FPS, gecikme, CPU, RAM ve SoC sıcaklığı) canlı çıkarımı tek ekranda gösterir. Kamera girdisi **simülasyon verisidir** (eğitimde hiç kullanılmamış MVTec AD carpet test görüntüleri; kaynak eşlemesi `veri/bolme.csv` içindedir).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Katkılar:

- EfficientAD-S'nin TI TIDL 11.0 (`11_00_06_00`, `0x20250429`) hızlandırıcısında **tamamen** (22/22 düğüm) çalışan, CPU ile birebir eşdeğer biçimi: normalizasyonların ağırlıklara gömülmesi, 4×4 konvolüsyonların dolgusuz 5×5 + 260 piksel girdiyle yeniden yazılması, öğretmen–öğrenci farkının ayrık tutulması ve C7x donanım döngü profiliyle 227,2 ms'lik `AveragePool(1×1)` darboğazının 0,177 ms'lik vektörize `Add(b, a)` ile giderilerek **3,31 → 13,25 FPS** (**ARM CPU'ya göre 82,5×**) hızına çıkarılması (`training/tidl_uyumlu.py`).
- EfficientAD-S'nin MVTec AD carpet üzerindeki başarımının 4 TOPS'luk uç kartta **INT8** ile sıfır doğruluk kaybıyla (**0,9926 AUROC**) korunduğunun gerçek donanım üzerinde ölçülmesi.
- Kendi verisiyle yeniden eğitime hazır zincir: `training/veri_bol.py` (parça bazlı, sızıntı denetimli bölme), `training/mvtec_hazirla.py`, Colab defteri.
- **Üretim hattına hazır uç (edge) entegrasyon özellikleri:** Yalnızca Python standart kütüphanesiyle çalışan internetsiz 3 panelli (Ham Görüntü | Isı Haritası | Gerçek Çözünürlüklü Ham Kusur Yakın Çekimi) endüstriyel web konsolu (`src/demo.py --web-port 8765`, atomik `/kare/<no>.jpg` + `img.onload` sıfır-kayma senkronizasyonu, canlı SVG skor zaman grafiği, küçük resimli kusur günlüğü, PLC/SCADA uyumlu `/durum` ve `/rapor` JSON), otomatik kusur sınırlayıcı kutusu / alan yüzdesi (`kusur_ozeti`), kusur türü hata analizi (`training/analiz_grafik.py` → `docs/kusur_analizi.md`, `docs/grafikler.svg`), donanım ablasyonu ve çoklu-yüzey doğrulaması (`docs/ablasyon_ve_genelleme.md`) ile TIDL `0x20250429` ABI gerileme denetimi (`src/saglik_kontrol.py`).
- T3-GEM-O1 için açık **performans profili ve topluluk sorun giderme rehberi**: aşama bazlı gecikme, C7x katman döngüleri, CPU, RAM, sıcaklık, TIDL INT8 / CPU karşılaştırması (`src/profil.py`, `docs/profil.json`, `docs/oturum_ve_forum_notlari.md`).

## Kullanılan yapay zekâ araçları

- **Claude (Anthropic) ve Gemini (Google / Antigravity):** yarışma şartnamesinin ve literatürün incelenmesi, uygulama planı, kod iskeleti, T3-GEM-O1 uzaktan kart oturumunda C7x/TIDL hata ayıklama (`netVersion`, topolojik sıralama, katman döngü profili) ve dokümantasyonun hazırlanması. Tüm kod ve ölçümler takım tarafından incelenmiş, gerçek T3-GEM-O1 donanımında çalıştırılarak doğrulanmıştır.

## Takım ve lisans

- **Takım:** Synapse (Proje: GemDenetim)
- **Takım Kaptanı:** [@can-ozyasar](https://github.com/can-ozyasar)
- **Üyeler:** [@can-ozyasar](https://github.com/can-ozyasar), [@ahmettarikturkmen](https://github.com/ahmettarikturkmen)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - anomalib — PDN-S mimarisi ve hazır öğretmen ağırlıkları, Apache-2.0 (ağırlıklar için ayrı lisans belirtilmemiştir; kaynak olarak anılmıştır).
  - EfficientAD makalesi: K. Batzner, L. Heckler, R. König, "EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies", WACV 2024.
  - nelson1425/EfficientAD — eğitim ayarları için referans, Apache-2.0.
  - TI edgeai-tidl-tools — TIDL derleme, BSD-3-Clause; ONNX Runtime — MIT; PyTorch — BSD-3-Clause; NumPy — BSD-3-Clause; Pillow — MIT-CMU; OpenCV — Apache-2.0.
  - **MVTec AD** (carpet): P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019. Lisans **CC BY-NC-SA 4.0**; yalnızca ticari olmayan amaçla kullanılmıştır. `test-seti/` ve `veri/demo/` içindeki görüntüler bu lisansa tabidir (MIT değildir).
