# GemDenetim — T3-GEM-O1 Üzerinde Kumaş Kusur Tespiti

Yalnızca **kusursuz** kumaşla eğitilen bir öğretmen–öğrenci ağı (EfficientAD-S), kartın yapay zekâ hızlandırıcısında (C7x DSP + MMA, TIDL) INT8 çalışarak kumaştaki leke, delik, kesik ve iplik çekmelerini **görmeden öğrenir**, ısı haritasıyla yerini gösterir.

> ⏳ İşaretli değerler kartta ölçüldükçe doldurulacaktır. Uydurma değer yazılmaz.

## Problem ve kullanım senaryosu

Tekstilde kalite kontrolü çoğunlukla gözle yapılır; kusurlar seyrek, türleri çok çeşitli ve önceden bilinmez. Bu yüzden her kusur türünü etiketleyip sınıflandırıcı eğitmek pratik değildir. GemDenetim **anomali tespiti** yaklaşımını kullanır: model yalnızca sağlam kumaşın dokusunu öğrenir; bu dokudan sapan her şeyi (hiç görmediği kusur türleri dahil) işaretler.

**Neden uçta (kart üzerinde)?** Üretim hattında karar milisaniyeler içinde verilmelidir; görüntüleri buluta göndermek hem gecikme hem de ağ bağımlılığı yaratır ve üretim verisini tesis dışına çıkarır. Model tamamen T3-GEM-O1 üzerinde, internetsiz çalışır; tek bir kart bir kamera hattını denetleyebilir.

**Başka yüzeylere uyarlanabilirlik.** Kodda kumaşa özel bir şey yoktur: model, kendisine gösterilen **sağlam** örnekleri "normal" olarak öğrenir. Başka bir ürüne geçmek için yalnızca veri değişir; o ürünün sağlam görüntüleriyle `training/egitim.py` yeniden çalıştırılır, kod aynı kalır.

| Uygun (düz ya da tekrarlayan doku, kusur dokuyu bozar) | Zor / ek çalışma gerektirir |
|---|---|
| Kumaş, halı, deri; seramik karo, mermer, ahşap | **Mantıksal kusurlar** (eksik vida, yanlış yerleşim, kutuda eksik ürün): EfficientAD'nin bu sürümde bilinçli olarak çıkarılan otoenkoder dalı gerekir |
| Kağıt, karton, ambalaj yüzeyi | Her örnekte farklı görünen nesneler (meyve, açık hava sahnesi): tek bir "normal" görünüm yoktur |
| Metal / plastik yüzeyde çizik, ezik, leke | Görüş alanına göre çok küçük kusurlar: kamera alanı daraltılmalı ya da görüntü parçalara bölünmelidir |
| Bisküvi, kraker, blister paket | |

EfficientAD'nin MVTec AD sonuçları da aynı eğilimi gösterir: halı, deri, karo ve ahşap gibi doku kategorilerinde çok yüksek başarım verir.

## Donanım düzeneği

- **Kart:** T3-GEM-O1 (TI AM67A: 4× Cortex-A53, 2× C7x DSP + MMA, 4 TOPS), T3 Vakfı **uzaktan erişim** kartı.
- **Kamera verisi:** Uzaktan erişimli karta takıma özel çevre birimi bağlanamadığından, kamera girişi **simülasyon verisi** olarak sağlanmıştır (T3 Vakfı destek ekibinin yazılı onayıyla): gerçek kumaş, sabit bir düzenekte telefon kamerasıyla çekilmiş; görüntüler/video karta dosya olarak verilmiş ve **gerçek zamanlı hızında** okunmuştur (`src/demo.py`). Kod, gerçek bir USB/MIPI kamerayla da (`--kaynak /dev/videoN`) değiştirilmeden çalışır.
- **Çekim düzeneği:** Tepeden dik bakan sabit kamera (tripod), iki sabit gölgesiz lamba, düz zemin; kamera kumaşta yaklaşık 8×8 cm'lik alan görür.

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
python3 src/demo.py --kaynak demo.mp4          # simüle kamera (video dosyası), ısı haritası + FPS
python3 src/demo.py --kaynak /dev/video2       # gerçek kamera
python3 src/profil.py --yapilandirma int8=tidl:model/artifacts/int8 cpu=cpu   # performans profili

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim gemdenetim
```

## Model

- **Mimari:** EfficientAD-S (Batzner vd., WACV 2024) öğretmen–öğrenci kısmı: iki adet PDN-S (Patch Description Network) ağı; giriş 256×256 RGB, çıkış 56×56 anomali haritası. EfficientAD'nin otoenkoder dalı "mantıksal" anomaliler (eksik parça, yanlış yerleşim) içindir; kumaş bir doku problemi olduğu için bilinçli olarak kullanılmamıştır (daha hızlı, TIDL'e tamamen uygun).
- **Model biçimi:** ONNX (opset 11) + TIDL derleme çıktıları (SDK 11.0).
- **Model dosyaları:** `model/gemdenetim_s.onnx`, `model/artifacts/` (TIDL), `model/normalizasyon.json` (kantiller ve eşik), `model/model_bilgisi.json`.
- **Görev türü:** Görüntü düzeyi anomali tespiti (sağlam / kusurlu) + piksel düzeyi ısı haritası.
- **Başarım metriği ve gerekçesi:** **Görüntü düzeyi AUROC.** Anomali skorunun kusurlu görüntüleri sağlamlardan ne kadar iyi ayırdığını eşikten bağımsız ölçer; sınıf oranından etkilenmez ve anomali tespiti literatürünün (MVTec AD) standart metriğidir, böylece sonuç yayımlanmış yöntemlerle karşılaştırılabilir. Üretimde bir eşik gerektiği için, **yalnızca sağlam doğrulama görüntülerinden** seçilen eşikte F1, precision, recall ve yanlış alarm oranı `ek_metrikler` içinde ayrıca raporlanır. Hız (FPS, gecikme) ikincil metriktir.
- **Eğitim verisi:** Kendi çekimimiz. Düz renkli pamuklu kumaş 20×20 cm parçalara (P01–P40) bölündü. Eğitim: P01–P20, yalnızca sağlam, ⏳ görüntü; doğrulama: P21–P25, yalnızca sağlam, ⏳ görüntü. Etiketleme gerekmez (yalnızca "sağlam"). Görüntüler 256×256'ya küçültülmüş olarak `veri/` altında paylaşılmıştır (MIT); EXIF bilgileri silinmiştir, kadrajda kişi yoktur.
- **Test verisi:** `test-seti/` (sınıflandırma biçimi: `siniflar.txt` + `goruntuler/saglam`, `goruntuler/kusurlu`). P26–P36 parçaları, eğitimden **farklı bir günde** çekildi; önce sağlam, sonra elle kusurlandırılarak (leke, delik, kesik, iplik çekme, yağ lekesi, kat izi; ateş/kimyasal kullanılmadı). ⏳ sağlam + ⏳ kusurlu görüntü. **Parça bazlı ayrım:** test parçaları eğitim/doğrulamada hiç yoktur (`training/veri_bol.py` sızıntı denetimi yapar; dağılım `veri/bolme.csv`). Demo videosundaki P37–P40 parçaları hiçbir sette yoktur.
- **Eğitim süreci:** Google Colab (NVIDIA A100), `training/egitim_colab.ipynb` → `training/egitim.py`. Öğretmen dondurulmuş, yalnızca öğrenci eğitilir: Adam, lr 1e-4, weight decay 1e-5, 70 000 adım, batch 1, hard feature loss (q = 0,999), sabit tohum (42). Model seçimi test setine bakmadan, doğrulama görüntülerine eklenen **sentetik kusurlarla** izlenir. Süre: ⏳ dk.
- **Hızlandırıcıya derleme:** TI `edgeai-tidl-tools` 11_00_08_00 (x86, WSL2 Ubuntu 22.04), `training/derle_tidl.py`. INT8 kalibrasyonu yalnızca eğitim görüntüleriyle (20 kare, 50 iterasyon; %25'ine sentetik kusur eklenerek, kusurlarda aktivasyon doymasın diye). Grafik hızlandırıcı için yeniden yazılmıştır (`training/onnx_disa_aktar.py`):
  1. `/255` ve ImageNet normalizasyonu ilk konvolüsyonların ağırlıklarına gömüldü (dolgusuz ağda birebir eşdeğer) → CPU'da normalizasyon yok.
  2. Öğretmen çıktı normalizasyonu son konvolüsyona gömüldü.
  3. Öğretmen ve öğrencinin son konvolüsyonları **tek bir "fark konvolüsyonunda"** birleştirildi: `Conv([W_t | −W_s])(Concat(h_t, h_s)) = t − s`. INT8'de iki büyük tensörü ayrı nicemleyip çıkarmak yerine doğrudan küçük farkı nicemler.
  4. Fark², kanal ortalaması (1×1 konvolüsyon) grafikte → karttan CPU'ya 2×384×56×56 yerine yalnızca 56×56 harita çıkar.
- **Hızlandırıcıda / CPU'da çalışan kısım:**

  | Kısım | Nerede |
  |---|---|
  | Öğretmen PDN-S, öğrenci PDN-S (Conv, ReLU, AvgPool), Concat, fark konvolüsyonu, Mul (kare), 1×1 Conv (ortalama) | **C7x + MMA (TIDL)** — ⏳/⏳ ONNX düğümü (`model/artifacts/int8_hizlandirici_raporu.json`) |
  | Ortadan kare kırpma, 256×256 boyutlandırma (kamera görüntüsü için) | CPU (ARM A53) |
  | Kantil normalizasyonu, maksimum → skor, eşik kararı; demoda ısı haritası büyütme ve çizim | CPU (ARM A53) |

- **Hazır model kullanıldıysa:** Öğretmen ağı ağırlıkları anomalib'in yayımladığı ImageNet'te damıtılmış PDN-S öğretmenidir ([anomalib](https://github.com/open-edge-platform/anomalib), Apache-2.0; "efficientad_pretrained_weights" sürümü). Öğretmen dondurulmuştur; **öğrenci ağı sıfırdan kendi verimizle eğitilmiştir.**

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde (TIDL, INT8):

| | Değer |
|---|---|
| AUROC (görüntü düzeyi) | ⏳ |
| F1 / precision / recall (doğrulama eşiğinde) | ⏳ |
| FPS | ⏳ |
| Gecikme ortalama / p95 (ms) | ⏳ |

**Hızlandırıcı – CPU karşılaştırması ve kart performans profili** (`src/profil.py`, 3 tekrar ortalaması, ayrıntı `docs/profil.json`):

| Ölçüm | TIDL INT8 | TIDL karma 16-bit | Yalnız CPU (FP32) |
|---|---|---|---|
| AUROC | ⏳ | ⏳ | ⏳ |
| Model gecikmesi ort / p95 (ms) | ⏳ | ⏳ | ⏳ |
| Uçtan uca FPS | ⏳ | ⏳ | ⏳ |
| İşlem CPU kullanımı (%) | ⏳ | ⏳ | ⏳ |
| RAM tepe (MB) | ⏳ | ⏳ | ⏳ |
| Soğuk başlangıç (ms) | ⏳ | ⏳ | ⏳ |

Model boyutu: ⏳ M parametre, ⏳ GFLOPs (`model/model_bilgisi.json`). Ölçümler T3 Vakfı uzaktan erişim kartında yapılmıştır; kart başka takımlarla ortak kullanıldığı için ölçümden önce boşta olduğu kontrol edilmiştir. Güç tüketimi ölçülememiştir (kartta güç ölçer yok).

## Demo videosu

⏳ YouTube bağlantısı (liste dışı). Tek çekim, kesintisiz ekran kaydı: uzak kartın terminali (kart modeli, `aarch64`, TIDLExecutionProvider), düzenek fotoğrafı, demo parçalarının (P37–P40) hiçbir veri setinde olmadığının `veri/bolme.csv` üzerinde gösterilmesi ve `src/demo.py` ile gerçek zamanlı çıkarım (ısı haritası, NORMAL/ANORMAL kararı, FPS, gecikme, CPU, RAM). Kamera girdisi **simülasyon verisidir** (önceden kaydedilmiş gerçek kumaş videosu, gerçek zamanlı hızında).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Katkılar:

- EfficientAD-S'nin TI TIDL hızlandırıcısına uygun tek-grafik biçimi: normalizasyonların ağırlıklara gömülmesi ve INT8 için **birleşik fark konvolüsyonu**.
- Sızıntısız, parça bazlı ayrılmış kendi kumaş anomali veri setimiz (eğitim/doğrulama paylaşılmıştır).
- T3-GEM-O1 için ilk açık **performans profili**: aşama bazlı gecikme, CPU, RAM, sıcaklık, TIDL INT8 / karma 16-bit / CPU karşılaştırması (`src/profil.py`, `docs/profil.json`).

## Kullanılan yapay zekâ araçları

- **Claude (Anthropic):** yarışma şartnamesinin ve literatürün incelenmesi, uygulama planı, kod iskeletinin (çıkarım, değerlendirme, profil, eğitim, ONNX dışa aktarma, TIDL derleme betikleri) ve bu README'nin taslağının hazırlanması. Tüm kod takım tarafından okunmuş, kartta ve Colab'da çalıştırılarak doğrulanmıştır.

## Takım ve lisans

- **Takım:** GemDenetim
- **Takım Kaptanı:** ⏳ GitHub kullanıcı adı
- **Üyeler:** ⏳ GitHub kullanıcı adları
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - anomalib — PDN-S mimarisi ve hazır öğretmen ağırlıkları, Apache-2.0 (ağırlıklar için ayrı lisans belirtilmemiştir; kaynak olarak anılmıştır).
  - EfficientAD makalesi: K. Batzner, L. Heckler, R. König, "EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies", WACV 2024.
  - nelson1425/EfficientAD — eğitim ayarları için referans, Apache-2.0.
  - TI edgeai-tidl-tools — TIDL derleme, BSD-3-Clause; ONNX Runtime — MIT; PyTorch — BSD-3-Clause; NumPy — BSD-3-Clause; Pillow — MIT-CMU; OpenCV — Apache-2.0.
  - Kumaş görüntüleri: kendi çekimimiz, MIT.
