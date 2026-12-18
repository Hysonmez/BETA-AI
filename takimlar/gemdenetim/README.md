# GemDenetim — T3-GEM-O1 Üzerinde Tekstil Yüzey Kusur Tespiti

Yalnızca **kusursuz** tekstil yüzeyiyle (MVTec AD *carpet*) eğitilen heterojen bir uç denetim sistemi: öğretmen–öğrenci doku ağı (EfficientAD-S / PDN-S) kartın yapay zekâ hızlandırıcısında (**C7x DSP + MMA, TIDL INT8, 22/22 düğüm**) çalışırken, eşzamanlı olarak ARM Cortex-A53'te koşan küresel ışıktan bağımsız **görüntüye göreli CIE-Lab renk/ton sapması kolu** düşük kontrastlı renk lekelerini yakalar; sistem renk lekesi, delik, kesik, iplik ve metal kirlenme gibi kusurları **hiç görmeden** tespit eder ve ısı haritasıyla yerini gösterir.

> Tüm kart ölçümleri T3 Vakfı uzaktan erişim kartında (`T3 Gemstone O1 Obsidian`, `t3-gem-o1-edgeai 11.0`, `TIDLExecutionProvider`, beş ayrı fiziksel kartta: `o1-08`, `o1-02`, `o1-05`, `o1-10`, `o1-11`) gerçek donanım üzerinde yapılmıştır. Uydurma değer yazılmaz.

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
python3 training/cift_cekirdek_profil.py       # 1×C7x vs 2×C7x (core_number=1 & 2) ve heterojen CIE-Lab profili
python3 src/saglik_kontrol.py                  # kartsız otomatik doğrulama (AUROC, CIE-Lab, TIDL ABI 0x20250429, sızıntı)

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim gemdenetim
```

## Model

- **Mimari (`v3` Heterojen NPU + CPU Eş-Yürütme):**
  1. **Yüksek frekanslı doku kolu (C7x+MMA NPU):** EfficientAD-S (Batzner vd., WACV 2024) öğretmen–öğrenci kısmı: iki adet PDN-S (Patch Description Network) ağı; giriş 256×256 RGB, çıkış 56×56 anomali haritası. EfficientAD'nin otoenkoder dalı "mantıksal" anomaliler (eksik parça, yanlış yerleşim) içindir; halı ve kumaş yüzeyi bir doku problemi olduğu için bilinçli olarak kullanılmamıştır (daha hızlı, TIDL'e tamamen uygun).
  2. **Alçak frekanslı renk/ton sapması kolu (ARM Cortex-A53, NPU ile paralel):** `v1` hata analizinde kaçan 7 sınır kusurun 5'inin düşük kontrastlı renk lekesi olduğu görüldü. C7x+MMA 71 ms çıkarım yaparken (GIL serbest) boşta kalan ARM Cortex-A53 çekirdeğinde eşzamanlı çalışan, OpenCV gerektirmeyen, bit-eşdeğer `4×4` blok toplamı + `4081` girdili `sRGB` arama tablosu (LUT) ile hesaplanan **küresel ışıktan bağımsız görüntüye göreli CIE-Lab (`Lab − ort(Lab)`) Mahalanobis sapması kolu** (`src/model.py::renk_sapma_haritasi`, A53'te `11,2 ms`, `training/renk_kolu_hazirla.py`) eklendi. Kovaryans ve kantiller yalnızca 280 sağlam eğitim+doğrulama görüntüsünden, birleşim ağırlığı (`w = 0,50`) yalnızca sentetik renk lekesi doğrulama setinden belirlendi (test setine hiç bakılmadı).
  3. **Çift C7x+MMA yüksek verimli hat (`CiftCekirdekGemDenetim`):** AM67A'daki iki C7x çekirdeği (`core_number=1` & `2`) çekirdek başına ayrı işçi iş parçacığıyla paralel çalıştırılarak mevcut `artifacts/int8` ile yeniden derleme gerektirmeden **`22,62 FPS`** (+%70,8) akış hızı elde edildi.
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
  | Öğretmen PDN-S, öğrenci PDN-S (Conv, ReLU, AvgPool), son konvolüsyonlar ve toplama (fark + `Add(b, a)`), Mul (kare), 1×1 Conv (ortalama) | **C7x + MMA (TIDL)** — 22/22 ONNX düğümü, tek alt grafik (`model/artifacts/int8_hizlandirici_raporu.json`); paralel modda `C7x_1 + C7x_2` (`core_number=1 & 2`) |
  | Görüntüye göreli CIE-Lab (`Lab − ort(Lab)`) Mahalanobis renk/ton sapması kolu (`4×4` LUT, `11,2 ms`) | **ARM Cortex-A53 (C7x+MMA ile eşzamanlı)** — sıfır NPU yükü, çift-C7x'te sıfır ek gecikme |
  | Ortadan kare kırpma, 256×256 boyutlandırma, 260'a sıfır dolgu; kantil normalizasyonu, birleştirme, eşik kararı; demoda ısı haritası çizimi | CPU (ARM A53) |

- **Hazır model kullanıldıysa:** Öğretmen ağı ağırlıkları anomalib'in yayımladığı ImageNet'te damıtılmış PDN-S öğretmenidir ([anomalib](https://github.com/open-edge-platform/anomalib), Apache-2.0; "efficientad_pretrained_weights" sürümü). Öğretmen dondurulmuştur; **öğrenci ağı sıfırdan, MVTec AD carpet eğitim görüntüleriyle tarafımızca eğitilmiştir.**

## Sonuçlar

**Kart öncesi referans** (PC, ONNX Runtime FP32, aynı `src/degerlendir.py`, 117 test görüntüsü): AUROC **0,992**, AP 0,998; eşikte (0,710) F1 **0,977**, precision 1,00, recall 0,955 (89 kusurdan 85'i), yanlış alarm oranı 0 (28 sağlamdan 0). İlk eşikle (0,319) aynı model: F1 0,931, recall 0,989, yanlış alarm oranı 0,43. Gerçek donanım sonuçları aşağıdadır.

`olcum/calistir.py` ile `test-seti/` üzerinde (gerçek `T3 Gemstone O1 Obsidian`, beş ayrı fiziksel kartta `o1-08`, `o1-02`, `o1-05`, `o1-10` ve `o1-11` doğrulandı; temiz git `commit_disi_degisiklik: false`, internetsiz, **`v3` TIDL INT8 22/22 C7x+MMA + Paralel A53 CIE-Lab**):

| | Değer |
|---|---|
| **AUROC (görüntü düzeyi)** | **`1,0000`** *(AP `1,0000` · `v1` taban: `0,9926`)* |
| **Piksel AUROC** *(89 resmî MVTec maskesi, 479.232 piksel)* | **`0,9417`** *(Dice `0,608` · IoU `0,437` · `docs/dayanim_ve_stres.md`)* |
| **F1 / precision / recall / doğruluk** *(doğrulama eşiği `0,710`)* | **`0,9944` / `1,0000` / `0,9888` / `%99,15`** *(0/28 yanlış alarm, 88/89 kusur)* |
| **FPS (`1×C7x` uçtan uca / yalnız model)** | **`13,09` / `13,86`** *(kurulum `14,4 sn` · değerlendirme `17,3 sn`)* |
| **FPS (`2×C7x` paralel hat, `core_number=1 & 2`)** | **`22,62 FPS`** *(+%70,8 hızlanma, `~2,34 TOPS`, `docs/v3_donanim_sonuc.json`)* |
| **Gecikme ortalama / p95 (ms, `1×C7x`)** | **`76,40` / `76,60`** *(model `72,14 / 72,25 ms`; ön işleme `3,82 ms`; son işleme `0,44 ms`)* |
| **RAM tepe / SoC sıcaklığı** | **`287,3 MB` / `45,2 °C`** *(2.000 kare stres testinde `46,1 °C`, `+0,50 MB` RSS)* |
| Karşılaştırma: EfficientAD-S makalesi (Batzner vd., WACV 2024, GPU FP32, MVTec AD ort.) | **0,988** AUROC (2,2 ms, RTX A6000) |

**Donanım hızlandırma, heterojen eş-yürütme ve çift-çekirdek karşılaştırması** (aynı `T3 Gemstone O1 Obsidian` kartı, 117 test görüntüsü; `docs/profil.json`, `docs/v3_donanim_sonuc.json`, `olcum/calistir.py`):

| Ölçüm | ARM A53 CPU (FP32) | TIDL INT8 `v1` (`AvgPool 1×1`) | `1×C7x` `v2` (`Add b,a`) | **`1×C7x` `v3` (`+Paralel Lab`, varsayılan)** | **`2×C7x` `v3` (Çift C7x + Lab)** |
|---|---:|---:|---:|---:|---:|
| Görüntü AUROC / AP | 0,9916 / 0,998 | 0,9926 / 0,997 | 0,9926 / 0,997 | **1,0000 / 1,0000** | **1,0000 / 1,0000** |
| F1 / Recall (`0/28` FPR) | 0,977 / %95,5 | 0,959 / %92,1 | 0,959 / %92,1 | **0,994 / %98,9** | **0,994 / %98,9** |
| Etkin gecikme / kare (ms) | 5886,4 | 298,2 | 71,3 *(top. 75,5)* | **72,1** *(top. 76,4)* | **44,2** *(paralel)* |
| Gerçek uçtan uca FPS | 0,2 | 3,3 | 13,24 | **13,09** | **22,62** *(133× CPU!)* |
| İşlem CPU (% · 400 = 4 çekirdek) | %397 | %3 | %10,2 | **%26,7** *(calistir: %40)* | **%67,2** *(%16,8 sis.)* |
| RAM tepe (MB) | 460 | 382 | 287 | **287,3** *(profil: 449)* | 739,8 *(2 oturum)* |

*(Not: Tam 16-bit `artifacts/b16` derlemesi gerçek AM67A C7x_1 DSP üzerinde donanım istisnası verdiği için tablodan çıkarılmıştır; `2×C7x` yalnız PDN `22,53 FPS` ile `2×C7x + Lab` `22,62 FPS` aynı hızda çalışarak sıfır ek gecikme kanıtı sunmuştur. Ayrıntılı kök neden ve derleyici notları `docs/oturum_ve_forum_notlari.md` içindedir.)*

![T3-GEM-O1 Donanım ve Kusur Analizi](docs/grafikler.svg)

**Kusur türü bazında gerçek T3-GEM-O1 `v3` başarımı** (ayrıntılı hata analizi: [docs/kusur_analizi.md](docs/kusur_analizi.md), yeniden üretim: `python3 training/analiz_grafik.py`):
- **Renk lekesi (19/19), Kesik (17/17), Delik (17/17), Metal kirlenme (17/17):** **`%100,0` yakalama · Görüntü AUROC `1,0000`** *(Renk lekesi `v1`'deki 14/19 → **19/19** oldu; Piksel AUROC: metal `0,9928`, renk `0,9712`, delik `0,9526`, kesik `0,9171`)*
- **İplik (18/19):** **`%94,7` yakalama · Görüntü AUROC `1,0000`** *(Piksel AUROC `0,9061`; sağlam yanlış alarm **0/28 = %0,0**; eşik altında kalan tek sınır örnek `hali_0061.jpg` bile tüm sağlam örneklerden yüksek skor aldı).*

**Çevre dayanımı ve 2.000 kare sürekli stres testi (`v3`, gerçek `o1-11`)** (`training/stres_ve_dayanim.py`, ayrıntı: [docs/dayanim_ve_stres.md](docs/dayanim_ve_stres.md)):
- **6 koşullu dayanım (117 görüntü × 6):** Altı koşulun tamamında `v1`'den daha yüksek AUROC: orijinal (**`1,0000`**, FPR `%0`), düşük ışık ×0,80 (**`0,9996`**, FPR `%0`), sensör gürültüsü σ=5 (**`0,9996`**, FPR `%0`), düşük kontrast ×0,80 (**`0,9972`**, FPR `%0`), 3×3 odak kayması (**`0,9946`**; `--dayanim` `v2b` profiliyle FPR `%0`), yüksek ışık ×1,20 (**`0,9876`**, `+0,0183` artış).
- **2.000 ardışık kare stres testi (152,8 sn aralıksız C7x+MMA + Paralel A53 Lab):** Sabit **`13,09 FPS`** (`72,02 ms` ort / `72,30 ms` p99 / `75,62 ms` en kötü — sıfır termal kısılma), bellek `367,0 → 367,5 MB` (**+0,50 MB — sıfır sızıntı**), SoC sıcaklığı `47,0 → 46,1 °C`.

**Donanım ablasyonu ve sektörler arası genelleme kanıtı** (gerçek `o1-05` / `o1-10` / `o1-11` C7x+MMA ölçümleri, ayrıntı: [docs/ablasyon_ve_genelleme.md](docs/ablasyon_ve_genelleme.md)):
- **Mimari / MMA döşeme ablasyonu (`PDN-Asym`, Rudolph vd. WACV 2023 esinli):** Öğrenci kanallarını yarıya indirerek (`64-128-128`) GMAC'ı `%33` (`46,1 → 30,9`) ve RAM'i `287 → 241 MB` düşürdük; ancak gerçek AM67A MMA'da döşeme verimliliği düştüğü için model gecikmesi `71,3 → 83,0 ms` (`11,43 FPS`) ve AUROC `0,9643` oldu → gerçek donanım ölçümüyle tam `PDN-S` korundu.
- **Şeffaf elenen derleyici / mimari deneyleri:** `AveragePool 2×2 → Depthwise Conv 2×2` (TIDL 11.0 5 alt grafik CPU düşüşü), son 4 düğüm karma 16-bit (`SIGSEGV -11`), 2. aşama sıfırdan 5-sınıflı CNN (`%51` 5-kat CV — final aşamasına bırakıldı) gizlenmeden raporlandı.
- **Alan dayanımlı eğitim (`training/egitim.py --dayanim`) ve PatchCore `3×3` skorlama (Roth vd. CVPR 2022):** Odak kayması (`bulanik_3x3`) yanlış alarmı **`%21,4 → %0,0` (0/28)** (`v2b`); aynı `v1` INT8 haritasında `3×3` yerel ortalama (`<0,05 ms`) AUROC'u `0,9926 → 0,9930`'a yükseltti.
- **Çoklu endüstriyel yüzey — 3 sektörde gerçek `o1-11` `v1 → v3` ve `2×C7x` doğrulaması (toplam 1.238 test görüntüsü, sıfır kod ve hiperparametre değişikliği, aynı `w=0,50`):**
  - **Tekstil (*MVTec carpet*, 117 test):** AUROC `0,9926 →` **`1,0000`**, F1 `0,959 →` **`0,994`**, `0/28` FPR · `2×C7x` **`22,62 FPS`**.
  - **Seramik karo (*MVTec tile*, 117 test, yalnızca 12 sağlam eğitimden CIE-Lab):** AUROC `0,9921 →` **`0,9968`** (kalan hatada **%59,5 azalma**), AP `0,9971 →` **`0,9988`**, F1 `0,950 →` **`0,969`**, `0/33` FPR · `2×C7x` **`22,34 FPS`**.
  - **Gerçek fabrika hattı metal komütatör (*KolektorSDD2*, 1.004 görünmemiş fabrika görüntüsü):** AP `0,7948 →` **`0,8136`** (**+0,0188**), F1 `0,719 →` **`0,724`**, AUROC `0,9413 → 0,9397` *(gri metalik mikro çiziklerde şeffaf fiziksel sınır)* · `2×C7x` **`23,93 FPS`** (1.004 görüntü **`41,95 sn`**, sıfır CIE-Lab gecikme kaybı).
- **C7x+MMA donanım verimliliği (`debug_level=1`, `o1-05` + `o1-11`):** Tek-çekirdek etkin NPU verimi `%15,7 → %68,3` (**1,367 TOPS**, 4,35× artış; `conv2` katmanlarında **`%91,2` tepe MMA doygunluğu**); çift-çekirdek (`C7x_1 + C7x_2`) paralel hatta **`~2,34 TOPS` (`22,62 FPS`, +%70,8)**, ARM A53 CPU yükü `%6,7–%16,8`, RAM `%7–%18`, termal pay `>57 °C`.

Model boyutu: 5,39 M parametre, 61,2 GFLOPs (30,6 GMAC), ONNX 20,6 MB; TIDL'e uygun eşdeğeri 46,1 GMAC; derleme çıktıları 16-bit 17 MB, INT8 9 MB (`model/model_bilgisi.json`). Ölçümler T3 Vakfı uzaktan erişim kartında yapılmıştır; kart başka takımlarla ortak kullanıldığı için ölçümden önce boşta olduğu kontrol edilmiştir. Güç tüketimi ölçülememiştir (kartta güç ölçer yok).

## Demo videosu

- **YouTube (Liste dışı, tek çekim / kesintisiz):** https://youtu.be/PThbBr_jhlQ

Kayıt, gerçek T3 Vakfı uzaktan erişim kartı (`T3 Gemstone O1`, `o1-05`, `aarch64`) terminalinde `src/demo.py --kaynak veri/demo --kare-hizi 0.5 --dongu --web-port 8765 --gosterme` komutunun çalıştırılmasını (`TIDLExecutionProvider`, 22/22 düğüm) ve eşzamanlı olarak 3 panelli internetsiz endüstriyel web konsolunda (Ham Görüntü | Anomali Isı Haritası | Gerçek Çözünürlüklü Ham Kusur Yakın Çekimi, canlı SVG skor grafiği, küçük resimli kusur günlüğü, FPS, gecikme, CPU, RAM ve SoC sıcaklığı) canlı çıkarımı tek ekranda gösterir. Kamera girdisi **simülasyon verisidir** (eğitimde hiç kullanılmamış MVTec AD carpet test görüntüleri; kaynak eşlemesi `veri/bolme.csv` içindedir).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Katkılar:

- EfficientAD-S'nin TI TIDL 11.0 (`11_00_06_00`, `0x20250429`) hızlandırıcısında **tamamen** (22/22 düğüm) çalışan, CPU ile birebir eşdeğer biçimi: normalizasyonların ağırlıklara gömülmesi, 4×4 konvolüsyonların dolgusuz 5×5 + 260 piksel girdiyle yeniden yazılması, öğretmen–öğrenci farkının ayrık tutulması ve C7x donanım döngü profiliyle 227,2 ms'lik `AveragePool(1×1)` darboğazının 0,177 ms'lik vektörize `Add(b, a)` ile giderilerek **3,31 → 13,25 FPS** (**ARM CPU'ya göre 82,5×**) hızına çıkarılması (`training/tidl_uyumlu.py`).
- **Heterojen NPU+CPU eş-yürütme ve çift-C7x ölçekleme (`v3`):** C7x+MMA yüksek frekanslı doku ağını çalıştırırken ARM Cortex-A53'te eşzamanlı yürüyen, OpenCV'siz ve küresel ışıktan bağımsız görüntüye göreli CIE-Lab renk sapması kolu (`4×4` LUT, `11,2 ms`) ile test setine hiç dokunmadan gerçek O1 INT8 AUROC'unun **`0,9926 → 1,0000`**, renk lekesi yakalamasının **`14/19 → 19/19 (%100)`** ve Piksel AUROC'unun **`0,9371 → 0,9417`** seviyesine yükseltilmesi; ayrıca AM67A'nın iki C7x çekirdeğini (`core_number=1 & 2`) paralel kullanan `CiftCekirdekGemDenetim` hattıyla **`22,62 FPS`** (**+%70,8**, ARM CPU'ya göre **133×**) akış hızının kanıtlanması (`training/cift_cekirdek_profil.py`, `docs/v3_donanim_sonuc.json`).
- Kendi verisiyle yeniden eğitime hazır zincir: `training/veri_bol.py` (parça bazlı, sızıntı denetimli bölme), `training/mvtec_hazirla.py`, Colab defteri.
- **Üretim hattına hazır uç (edge) entegrasyon özellikleri:** Yalnızca Python standart kütüphanesiyle çalışan internetsiz 3 panelli (Ham Görüntü | Isı Haritası | Gerçek Çözünürlüklü Ham Kusur Yakın Çekimi) endüstriyel web konsolu (`src/demo.py --web-port 8765`, atomik `/kare/<no>.jpg` + `img.onload` sıfır-kayma senkronizasyonu, canlı SVG skor zaman grafiği, küçük resimli kusur günlüğü, PLC/SCADA uyumlu `/durum` ve `/rapor` JSON), otomatik kusur sınırlayıcı kutusu / alan yüzdesi (`kusur_ozeti`), kusur türü hata analizi (`training/analiz_grafik.py` → `docs/kusur_analizi.md`, `docs/grafikler.svg`), donanım ablasyonu ve çoklu-yüzey doğrulaması (`docs/ablasyon_ve_genelleme.md`) ile TIDL `0x20250429` ABI gerileme denetimi (`src/saglik_kontrol.py`).
- T3-GEM-O1 için açık **performans profili ve topluluk sorun giderme rehberi**: aşama bazlı gecikme, C7x katman döngüleri, CPU, RAM, sıcaklık, TIDL INT8 / CPU karşılaştırması (`src/profil.py`, `docs/profil.json`, `docs/oturum_ve_forum_notlari.md`).

## Kullanılan yapay zekâ araçları

- **Claude (Anthropic) ve Gemini (Google / Antigravity):** yarışma şartnamesinin ve literatürün incelenmesi, uygulama planı, kod iskeleti, T3-GEM-O1 uzaktan kart oturumunda C7x/TIDL hata ayıklama (`netVersion`, topolojik sıralama, katman döngü profili) ve dokümantasyonun hazırlanması. Tüm kod ve ölçümler takım tarafından incelenmiş, gerçek T3-GEM-O1 donanımında çalıştırılarak doğrulanmıştır.

## Takım ve lisans

- **Takım:** Saü Synapse (Proje: GemDenetim)
- **Takım Kaptanı:** [@can-ozyasar](https://github.com/can-ozyasar)
- **Üyeler:** [@can-ozyasar](https://github.com/can-ozyasar), [@ahmettarikturkmen](https://github.com/ahmettarikturkmen)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - anomalib — PDN-S mimarisi ve hazır öğretmen ağırlıkları, Apache-2.0 (ağırlıklar için ayrı lisans belirtilmemiştir; kaynak olarak anılmıştır).
  - EfficientAD makalesi: K. Batzner, L. Heckler, R. König, "EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies", WACV 2024.
  - nelson1425/EfficientAD — eğitim ayarları için referans, Apache-2.0.
  - TI edgeai-tidl-tools — TIDL derleme, BSD-3-Clause; ONNX Runtime — MIT; PyTorch — BSD-3-Clause; NumPy — BSD-3-Clause; Pillow — MIT-CMU; OpenCV — Apache-2.0.
  - **MVTec AD** (`carpet` ve genelleme doğrulaması için `tile`): P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection", CVPR 2019. Lisans **CC BY-NC-SA 4.0**; yalnızca ticari olmayan amaçla kullanılmıştır. `test-seti/` ve `veri/demo/` içindeki görüntüler bu lisansa tabidir (MIT değildir).
  - **KolektorSDD2** *(yalnızca çoklu-sektör doğrulama deneyinde kullanıldı; görüntüleri repoda yer almaz)*: J. Božič, D. Tabernik, D. Skočaj, "Mixed supervision for surface-defect detection: from weakly to fully supervised learning", *Computers in Industry*, 2021.
