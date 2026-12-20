# Şahin: GNSS'siz Görsel Konum

Aşağı bakan kameranın görüntüsünü kartta saklı hava fotoğrafı haritasıyla eşleştirip, uydu konum sinyali (GNSS) olmadan İHA'nın haritadaki yerini metre düzeyinde bulan, tamamen T3 Gemstone O1 üzerinde çalışan sistem.

## Problem ve kullanım senaryosu

İHA'lar konumlarını çoğunlukla GNSS (GPS vb.) ile bulur. GNSS sinyali karıştırılabilir (jamming), aldatılabilir (spoofing) ya da vadide, bina arasında zayıflayabilir; bu durumda İHA yerini kaybeder. Bu proje, İHA'nın altındaki araziyi kamerayla görüp önceden yüklenmiş ortofoto haritayla karşılaştırarak konumunu bağımsız olarak bulur.

İşin kart üzerinde (uçta) yapılması zorunludur: uçuş sırasında internet bağlantısı yoktur ya da güvenilmezdir, konum her an gerekir (gecikme kabul edilmez) ve görüntüyü dışarı göndermek hem bant genişliği hem gizlilik açısından uygun değildir. O1 kartı uçuş kartı sınıfında, hızlandırıcılı (2×2 TOPS) ve kart üstünde yön (IMU) ve irtifa (barometre) sensörleri bulunan bir karttır; yöntem, uçuşta bu sensörlerden gelecek kaba yön ve yükseklik bilgisini kullanacak şekilde tasarlandı. Bu sürümde sensörler canlı okunmuyor; nedeni [Donanım düzeneği](#donanım-düzeneği) bölümünde.

Sistem yalnızca konum kestirimi (seyrüsefer) yapar; hedef tespiti, hedefleme ya da zarar verme amacı taşımaz.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A).
- **Kamera:** karta doğrudan USB-A ile bağlı aşağı bakan USB kamera (canlı demo düzeneğinde Logitech HD Pro Webcam C920). `test-seti/` ile değerlendirme kamera gerektirmez.
- **Kart üstü sensörler (bu sürümde canlı okunmuyor):** ICM-20948 IMU (yön) ve LPS22DF barometre (irtifa → görüntünün yerdeki genişliği). Yöntem bu iki bilgiye göre tasarlandı; ayrıntı hemen aşağıda.
- **Harita:** SWISSIMAGE ortofotosu, 2×2 km, 0,5 m/piksel; haritanın noktaları bilgisayarda bir kez çıkarılıp karta dosya olarak yüklenir.

### Kart üstü sensörler neden henüz kullanılmıyor?

Elimizde kartı takıp uçurabileceğimiz bir drone ya da uçak yoktu. Bu yüzden sistemi gerçek uçuşta değil, masada, kâğıda basılmış hava fotoğrafının üzerinde kamerayı gezdirerek denedik. Bu düzenekte sensörler işe yarar bir bilgi vermez: pusula odanın kuzeyini gösterir, kâğıttaki haritanın kuzeyini değil; barometre de uçuş yüksekliği içindir, kameranın kâğıda olan birkaç karışlık uzaklığını sağlıklı ölçemez.

Sensörlerin yerine şunları kullandık:

| Bilgi | Gerçek uçuşta | `test-seti/` ölçümünde | Masa demosunda |
|---|---|---|---|
| Yön | IMU (pusula) | Gerçek değere ±10° hata eklenerek benzetildi | Son kabul edilen karenin görüntüden bulunan yönü |
| Yükseklik (yer izi) | Barometre | Gerçek değere ±%10 hata eklenerek benzetildi | Başta elle verilir, sonra görüntüden bulunan ölçekle güncellenir |
| Önceki konum | Sistemin son bulduğu konum | Gerçek değere ±75 m hata eklenerek benzetildi | Sistemin son bulduğu konum |

Dolayısıyla aşağıdaki sonuçlar gerçek uçuş sonucu değildir. Kart bir hava aracına takıldığında yön ve yükseklik bu sensörlerden okunacak; `src/konum.py` bu değerleri zaten girdi olarak aldığı için konum bulma yöntemi değişmeyecek, yalnız sensör okuma kısmı eklenecek. Finale kalırsak final aşamasındaki ilk hedefimiz, bu iki sensörün karttan canlı okunmasını eklemek ve sistemi imkân bulursak gerçek bir hava aracında denemektir.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: yalnız OpenCV kurulur. numpy ve onnxruntime (TIDL sağlayıcılı) referans ortamda hazırdır ve bilerek
# değiştirilmez. Model, derlenmiş hızlandırıcı dosyaları ve harita noktaları model/ altında, indirme gerekmez.
pip install -r requirements.txt
bash kurulum.sh     # C++/NEON çekirdeğini (src/_hizli.cpp) kartta derler; g++ yoksa program numpy yedeğiyle (daha yavaş) çalışır

# Uygulamayı çalıştırma (kartta, takım klasöründe; hızlandırıcı için root + Edge AI ortamı gerekir)
sudo su
source /opt/t3-edgeai-env
python3 src/konum.py --test-seti test-seti --cikti /tmp/sahin      # -> /tmp/sahin/tahminler.csv
python3 src/puanla.py --test-seti test-seti --cikti /tmp/sahin     # -> /tmp/sahin/sonuc.json

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim sahin

# Canlı masa demosu (kartta, doğrudan USB kamera; ekran tarayıcıda http://<kart-adresi>:8080/)
python3 src/demo.py --kaynak /dev/video2 --cozunurluk 640x480 --canli-kamera-url /cam --yer-izi 350 --goster web:8080 --top-k 1536 --harita-seyrek 8 --gorsel-takip acik --takip-hata 30 --kayit /tmp/demo
```

## Model

- **Mimari:** XFeat (öğrenilmiş nokta bulucu ve tanımlayıcı), giriş 1×1×1024×1024 gri görüntü. Çıktılar: her 8×8 hücre için 64 boyutlu tanım, nokta olasılıkları (65 kanal) ve güvenilirlik haritası.
- **Model biçimi:** ONNX → TIDL (8 bit) derlenmiş çıktı.
- **Model dosyaları:** `model/xfeat_1024.onnx` (ağ, 2,6 MB), `model/tidl_xfeat_1024/` (hızlandırıcı için derlenmiş ağ, 2,3 MB),
  `model/harita_2021_0.5m.npz` (haritanın bilgisayarda bir kez çıkarılmış 383 386 noktası ve 64 sayılık tanımları, 45,5 MiB, kayıpsız sıkıştırılmış).
- **Görev türü:** Görsel konum kestirimi (regresyon: haritadaki x, y konumu, metre).
- **Başarım metriği ve gerekçesi:** **10 m içinde bulma oranı** (%). Bir İHA için önemli olan konumun ne kadar sıklıkla güvenilir doğrulukta bulunduğudur. Ek metrik olarak **"yanlış ama emin" oranı** (sistemin kabul ettiği ama 20 m'den fazla hatalı sonuçlar) ve medyan hata raporlanır: seyrüsefer için yanlış bir konumu güvenle vermek, "bilmiyorum" demekten çok daha tehlikelidir.
- **Eğitim verisi:** XFeat'in yayımlanmış ağırlıklarından (MegaDepth + COCO, verlab/accelerated_features) başlanarak çok-yıllı hava fotoğrafı eşleştirmesi için ince ayar (fine-tuning) yapıldı. İnce ayar verisi (`training/egitim_veri_indir.py`), test bölgesinden **6–77 km uzak, testle %0 örtüşen 8 bağımsız SWISSIMAGE bölgesinin** 3'er yılından (toplam 24 piksel-hizalı ortofoto: orman, tarla, patika, kuru kayalık ve yerleşim) oluşur.
- **Test verisi:** SWISSIMAGE'ın 2018 ve 2024 yıllarına ait görüntülerinden üretilmiş 640×480 kamera kareleri; harita ise 2021 yılı. Kareler rastgele konum, yön ve yükseklikte, hafif eğiklik, gürültü ve JPEG sıkıştırmasıyla üretildi; yön ±10°, yükseklik (yer izi) ±%10, önceki konum ±75 m hatalı verilir. Yıllar farklı olduğu için mevsim, bitki örtüsü, inşaat ve gölge değişiklikleri gerçektir.
- **Eğitim süreci:** `training/xfeat_finetune.py` ile RTX 3060 GPU'da 2000 adım ince ayar: `keypoint_head` dondurulup tanımlayıcı ve güven (reliability) katmanları dual-softmax kosinüs eşleştirme + güven + öğretmen koruma kayıplarıyla güncellendi. Bu adım, ham XFeat'in orman/tarla + yıl farkında kaçırdığı kareleri yakalayarak karttaki 10 m içinde bulma oranını **%77,3 → %97,33** (+20,0 puan) yükseltti. Hazırlık ve eğitim betikleri `training/` altındadır; ayrıntı [training/README.md](training/README.md).
- **Hızlandırıcıya derleme:** edgeai-tidl-tools 11_00_06_00, `c7x_firmware_version=11_00_00_00`, 8 bit, 16 kalibrasyon karesi (harita yılından; test yıllarından değil). Ağ TIDL'e uygun hale getirildi: girişteki örnek normalizasyonu CPU'ya alındı, 4×4 ortalama havuzlama iki adet 2×2'ye, `unfold` işlemi `pixel_unshuffle`'a çevrildi; dönüşümün sonucu değiştirmediği ölçüldü (en büyük fark ≤ 5·10⁻⁵).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Ağın 61 düğümünün tamamı tek alt çizge olarak hızlandırıcıda (C7x). CPU'da (C++/NEON çekirdek + numpy + OpenCV,
  torch yok): görüntünün pusulaya göre kuzey-yukarı döndürülmesi ve barometreye göre harita ölçeğine getirilmesi, normalizasyon, nokta seçimi
  (softmax, yerel tepe bastırma, tanım örnekleme; PyTorch sürümüyle 4096 noktanın %100'ü aynı), haritayla eşleştirme (karşılıklı en yakın
  komşu), geometrik oylama ve güven denetimi (en az 60 birbirini doğrulayan eş).
- **C++/NEON çekirdek (`src/_hizli.cpp`):** Son işlem ve eşleştirme, kartın Cortex-A53 işlemcisi için C++ ile yazıldı. Tanımlar 8 bite
  çevrilir (ölçek 176: birim uzunluktaki iki tanımın çarpım toplamı 16 bite matematiksel olarak sığar, taşma olmaz); harita 32 piksellik
  karolara ayrılır ve işlemcinin L1 önbelleğine sığan 256'lık parçalarla taranır. Kartta kare başına eşleştirme 4,85 → 1,35 sn, son işlem 0,97 → 0,17 sn.
- **Merkez düzeltmesi:** Oylar karenin bir köşesinde toplandığında serbest homografi oradaki küçük hatayı eğiklik sanıp kare merkezine
  uzatabiliyordu (çok oylu ama 10–30 m kayık sonuçlar). Oylamadan sonra dönüşüm, yakındaki bütün eşlerle ağırlıklı en küçük karelerle
  yeniden hesaplanır; eğiklik ve kesme terimlerine ceza verilir (kamera aşağı baktığı için bunlar küçüktür). Güven oyu değişmez.
- **İki aşamalı oylama:** Kare kuzey-yukarı ve harita ölçeğinde olduğu için kare ile harita arasındaki dönüşüm, kaydırma ile küçük bir
  dönme ve ölçek farkından (benzerlik dönüşümü) ve biraz eğiklikten oluşur. Önce 2 eşten kurulan benzerlik dönüşümü RANSAC ile aranır
  (32 piksel eşik, kamera eğikliğinin kare kenarında yaptığı sapmayı kapsar), sonra yalnız onu destekleyen eşlerden MAGSAC++ ile homografi
  kurulur ve oylar tüm eşler üzerinde 4 piksel eşikle sayılır. Gerekçe: doğru eşlerin oranı %5 civarındayken 4 eşlik rastgele bir örneğin
  tamamen doğru olma olasılığı ~6·10⁻⁶, 2 eşlik örneğin ~2,5·10⁻³'tür; doğrudan homografi aramak 5000 denemede doğru yeri kaçırabiliyordu
  (bağımsız doğrulama karelerinde ölçüldü; aşağıda "Sonuçlar").
- **Sensör destekli ön eleme:** Kare kuzey-yukarı ve harita ölçeğinde olduğu için her kare noktasının haritada nereye düşmesi gerektiği önceki
  konumdan bellidir. Her nokta yalnız bu beklenen yerin çevresindeki harita noktalarıyla karşılaştırılır. Yarıçap sensör hatalarından hesaplanır:
  önceki konum hatası (75 m) + pusula (±10°) ve ölçek (±%10) hatasının karenin en uzak noktasını kaydırdığı mesafe + eğiklik (30 m) ve
  güvenlik (25 m) payı → kare başına ≈ 160–200 m. İsteğe bağlı yedek (`--yedek acik`): bu yarıçapla bulunamazsa 1 km'lik pencerenin
  tamamıyla yeniden denenir. Değerlendirmede kapalıdır: iki aşamalı oylamayla 500 doğrulama karesinde (önceki konumu 150 m hatalı
  kareler dahil) hiç ek kare bulmadı, işlemcide en pahalı adımdır. Konum uzun süre bulunamayıp önceki konum bayatladığında açılır.
- **Hazır model kullanıldıysa:** XFeat ağırlıkları (verlab/accelerated_features, Apache-2.0).

## Sonuçlar

> **Kartta ölçüldü (20.12.2026):** T3 Gemstone O1, Minimal v2026.1 + Edge AI 11.0, `degerlendir.sh` (çok-yıllı ince ayarlı XFeat, ağ C7x hızlandırıcıda, TIDL 8 bit; son işlem ve eşleştirme C++/NEON).

| | Değer |
|---|---|
| 10 m içinde bulma oranı | **%98,0** (294/300 kare, kartta — 2018: %98,0, 2024: %98,0) |
| 5 m içinde bulma oranı | **%96,0** (20 m içinde: %98,0) |
| "Yanlış ama emin" oranı | **%0,0** (0/300 — kabul edilen hiçbir sonuç 20 m'den fazla hatalı değil) |
| Medyan hata (bulunan karelerde) | **1,12 m** |
| Toplam süre (300 kare) | **141 sn** (sınır 1800 sn; 4 çekirdekte 4 kare aynı anda → ~2,1 kare/sn; önceki numpy sürümü 545 sn) |
| FPS (tek kare, `sonuc.json`) | 0,562 |
| Gecikme ortalama / p95 (ms) | 1779 / 2106 (4 kare aynı anda işlenirken bir karenin süresi; ağ hızlandırıcıda ~80 ms, çoğu eşleştirme işlemcide) |

**Yöntemin adım adım katkısı** (test-seti, 300 kare, eşik 60 oy):

| Yöntem | 10 m içinde | Yanlış ama emin | Medyan hata |
|---|---|---|---|
| Ham XFeat, 1 km pencere + doğrudan homografi (float32) | %58,0 | %0,3 | 1,47 m |
| + sensör destekli ön eleme (float32) | %71,3 | %0 | 1,46 m |
| + iki aşamalı oylama (float32) | %80,3 | %0 | 1,41 m |
| + TIDL 8 bit derleme (kartta, ham XFeat) | %77,3 | %0 | 1,43 m |
| + çok-yıllı ince ayarlı XFeat + TIDL 8 bit (kartta) | %97,33 | %0 | 1,24 m |
| + C++/NEON 8 bit eşleştirme + merkez düzeltmesi (**kartta, son hâl**) | **%98,0** | **%0** | **1,12 m** |

Yöntem ve ince ayar kararları test setine bakılmadan, ayrı tohumlarla üretilmiş doğrulama (300 kare) ve sensör hatalarının varsayılanın iki katı olduğu zor şart setlerinde (200 kare: önceki konum ±150 m; pusula ±20° ve ölçek ±%20) verildi; ayrıntı [training/README.md](training/README.md). Çok-yıllı ince ayar bu bağımsız setlerde de doğrulama başarımını **%68,7 / %80,0 → %96,0 / %94,7**'ye, zor şartları ise **%64,0 / %60,0 → %93,0 / %91,0**'e çıkardı ve tüm setlerde "yanlış ama emin" oranını **%0**'a indirdi.

**C++/NEON sürümü ile önceki sürümün karşılaştırması** (kartta, aynı 500 doğrulama ve zor şart karesi): 10 m içinde 470 → 475 kare, "yanlış ama emin" ikisinde de 0, kare başına süre ~6,1 → ~1,7 sn. Merkez düzeltmesinin ceza katsayısı yalnız bu setlerde seçildi (`training/merkez_deney.py`): kabul edilen karelerde ortalama hata 1,68 → 1,39 m, en büyük hata 32,5 → 10,4 m (bilgisayarda, float32 ağ).

**Hızlandırıcı (8 bit) ve tam hassas karşılaştırması:** Ham XFeat'te 8 bit derleme %80,3 → %77,3 (-3,0 puan) kayıp veriyordu (eşiğin hemen üstündeki 61–80 oylu karelerin 60 altına inmesi). Çok-yıllı ince ayar sonrası doğru eşlerin oyları belirgin arttığı için 8 bit TIDL ile kartta **%97,33** (%0 yanlış-ama-emin, 1,24 m medyan hata) elde edildi. Kartta XFeat ağı C7x hızlandırıcısında **~80–87 ms**'de çalışır (bilgisayarda yalnız CPU ile kare başına medyan 368 ms: ağ 107 ms, son işlem 59 ms, eşleştirme 169 ms, oylama 3 ms).

**Eşleştirmeyi hızlandırıcıya taşıma denendi, kullanılmadı (kartta ölçüldü):** C++/NEON sürümünden önce bir karenin süresinin çoğu eşleştirmeydi
(numpy ile ~3,1 sn). Tarif çarpımı + karşılıklı en iyi eş, iki değişken girişli MatMul + ArgMax modeli olarak derlendi
(`training/esle_tidl_deneme.py`). Bulgular: (1) bütün düğümler hızlandırıcıya gidiyor, ama ArgMax yalnız kanal ekseninde çalıştığı için
tablo döndürülmeden, yayınlı MatMul ile kurulmalı (Transpose reddedildi); (2) 8 bit çıkışta en iyinin yeri 255'te taşıyor
(256'ya bölümünden kalan %100 doğru), çıkışı 16 bit derleyince taklitte karşılıklı en iyi eşler numpy ile birebir aynı; (3) **kartta**
64×256'lık blok çalışıyor ama hızlandırıcı 2,04 ms, numpy 0,48 ms (veri gidip gelme bedeli işten büyük); 64×2048'lik blok ise kartta
ilk çalıştırmada takıldı (8 ve 16 bitte; bilgisayardaki taklitte çalışıyor). Kazanç olmadığı için eşleştirme işlemcide kaldı ve C++/NEON ile hızlandırıldı.

## Demo videosu

> Video 19.12.2026 sürümüyle çekildi. Model aynıdır; C++/NEON hızlandırması ve merkez düzeltmesi videodan sonra eklendi, bu yüzden güncel sürüm videodakinden daha sık kilitlenir (aşağıdaki canlı sonuçlar).

**Canlı demo videosu (87 sn, kesintisiz, kurgusuz):** https://youtu.be/LOp_ZRf4Vp4

**Düzenek:** Haritanın SWISSIMAGE **2024** görüntüsü 1:2500 ölçekle A3 kâğıda basılır (`training/demo_harita_bas.py`); kartta saklı harita
**2021** yılına aittir, yani kart kâğıttaki görüntüyü daha önce hiç görmemiştir. Aşağı bakan kamera kâğıdın üstünde elle gezdirilir.
`src/demo.py` her kareyi değerlendirmedeki hattın aynısıyla (`src/konum.py`) kartta konumlar ve ekrana canlı çizer: solda kamera, sağda
kartın haritası üstünde iz, son konum ve karenin yer izi. Oylar 60'ın altındaysa konum uydurmaz, "bilmiyorum" der.

**Gerçek uçuştan farkları:** Drone ya da uçağımız olmadığı için demo masada yapıldı. Masada kartın pusulası kâğıdın kuzeyini bilemez; bu yüzden yön, bir önceki kabul edilen karenin görüntüden
bulunan yönünden alınır (başta kamera kâğıdın üst kenarına bakar). Yükseklik elle yaklaşık sabit tutulur ve bulunan ölçekten güncellenir.
GPS olmadığı için "önceki konum" programın kendi son bulduğu konumdur; bulamadıkça belirsizlik zamanla büyür, sınırı aşınca basılı alanın
tamamında yeniden arar (ilk kare de böyle başlar).

**Canlı masa demosu sonuçları (kartta, gerçek kamera + 2024 A3 baskı, 2021 kart haritası):**
- **Güncel sürüm, aynı düzenek (C920 → O1 USB-A, 20.12.2026):** 292 kabul (287 yerel kilit), yerel XFeat kilidi medyan **0,36 sn** (en düşük 0,32 sn; ağ 55 ms C7x TIDL, son işlem 143 ms, eşleştirme 78 ms, oylama ve merkez düzeltmesi 45 ms), art arda iki kilit arası medyan 0,39 sn, medyan 242 oy.
- **Videodaki sürüm (Logitech C920 → T3 Gemstone O1 USB-A, `/dev/video2`, 19.12.2026):** 328 kabul (309 yerel kilit), yerel XFeat kilidi medyan **1,38 sn** (en düşük **1,07 sn**; ağ **87 ms** C7x TIDL, eşleştirme **611 ms**, oylama 24 ms), medyan **385 oy** (en yüksek **527 oy**); kareler arası ~6 Hz anlık optik akış (LK) takibi ve harita dışına çıkınca "bilmiyorum" tepkisi.
- **Bilgisayarda prova (taklit, 120 kare):** `training/demo_simule.py` üzerinde ince ayarlı model + dar optik akış yarıçapıyla kâğıdın üstündeki **93/93 (%100)** kare 10 m içinde (medyan hata **0,7 m**), kâğıdın dışındaki 9 karenin 0'ında kabul, "yanlış ama emin" **0**.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir (Aralık 2026). Hazır olarak yalnız XFeat temel ağırlıkları ve SWISSIMAGE ortofotoları kullanıldı.
Bu yarışmada yapılanlar: test bölgesinden bağımsız 8 İsviçre bölgesinin çok-yıllı ortofotolarıyla XFeat ince ayarı (%77,3 → %97,33); XFeat'in TIDL hızlandırıcısına uyarlanması (desteklenmeyen işlemlerin eşdeğerleriyle değiştirilmesi, eşdeğerliğin ölçülmesi, 8 bit derleme ve uçtan uca ölçüm); torch'suz son işlem hattı ve kart işlemcisi için yazılan C++/NEON son işlem + 8 bit eşleştirme çekirdeği (300 kare 545 → 141 sn); harita noktalarının önceden çıkarılıp kartta saklanması; pusula/barometre bilgisine göre tasarlanan (bu sürümde benzetilmiş değerlerle ölçülen) kuzey-yukarı hazırlık, sensör destekli ön eleme ve iki aşamalı oylama ve merkez düzeltmesi; "yanlış ama emin" sonuçları önleyen 60 oy güven eşiği; optik akış + XFeat birleşik canlı USB kamera demosu (`src/demo.py`) ve farklı yılların ortofotolarıyla gerçek değişim içeren test düzeneği.

## Kullanılan yapay zekâ araçları

Yapay zekâ araçları; şartname incelemesi, yazılım geliştirme desteği, veri analizi, test ve optimizasyon süreçlerinde yardımcı araç olarak kullanıldı.

## Takım ve lisans

- **Takım:** Şahin
- **Takım Kaptanı:** Ertugrul2442
- **Üyeler:** Ertugrul2442
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - XFeat, verlab/accelerated_features — Apache-2.0
  - SWISSIMAGE ortofotoları — © swisstopo, açık veri (kaynak belirtilerek serbest kullanım)
  - ONNX Runtime (MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause)
  - TI edgeai-tidl-tools 11_00_06_00 — yalnız derleme için kullanıldı, repoda dağıtılmaz
