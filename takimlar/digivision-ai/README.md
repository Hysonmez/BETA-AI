# DUP1-DigiVision AI — Uçta Havadan İnsan ve Taşıt Tespiti

Drone kamerasından gelen görüntüde insanları ve taşıtları, tamamen T3 Gemstone O1'in C7x/MMA hızlandırıcısında, internetsiz ve gerçek zamanlı bulan; kareler arasında izleyip benzersiz sayan sistem.

## Problem ve kullanım senaryosu

Arama-kurtarma, afet sonrası hasar tespiti ve trafik gözlemi gibi görevlerde drone'dan bakıldığında insanlar ve taşıtlar karede çok küçük görünür: eğitim verimizdeki kutuların yaklaşık %30'unun kenarı görüntünün %2'sinden küçüktür (4K karede ~40 piksel). Görüntüyü yer istasyonuna ya da buluta göndermek bant genişliği, gecikme ve bağlantı kopması sorunları doğurur; afet bölgesinde çoğu zaman bağlantı yoktur. Bu yüzden çıkarım kartın üzerinde yapılır; dışarıya yalnız sonuç (kutular, sayımlar) çıkar.

## Donanım düzeneği

- T3 Gemstone O1 (TI AM67A: 4× Cortex-A53, 2× C7x/MMA, 4 TOPS). Ölçümler ve demo, T3 Vakfı'nın **uzaktan erişim kartlarında** (SSH, Minimal v2026.1 + t3-gem-o1-edgeai 11.0) yapıldı.
- Görüntü kaynağı: uzaktan erişim kartlarına kamera bağlanamadığı için demo ve hız ölçümlerinde kaynak, eğitimde görülmemiş 1080p drone videosudur (karta kopyalanır, kendi hızında oynatılır). Uygulama ayrıca Raspberry Pi Kamera V2'yi (Sony IMX219, MIPI CSI0, kartın ISP'si üzerinden) ve USB UVC kamerayı destekler.
- Sonuç görüntüsü tarayıcıdan izlenir (MJPEG); uzaktan erişimde SSH port yönlendirmesiyle (`localhost:8080`).

![Kartta canlı çalışma](docs/kart_canli_calisma.jpg)

*Kartta canlı çalışma (T3 uzaktan erişim kartı o1-08, hassas kip, 2× C7x): turuncu taşıt, yeşil insan; sağ üstte kartın adı ve saati, altta "Nasıl çalışıyor?" paneli. Görüntü eğitimde görülmemiş bir TEKNOFEST örnek videosundan.*

## Sistem düzeni: hızlandırıcıların kullanımı

AM67A'da iki ayrı C7x/MMA çekirdeği vardır (her biri 2 TOPS). Tek bir ONNX oturumu yalnız birini kullanır; bu yüzden her çekirdeğe ayrı bir oturum açılır (`core_number=1/2`) ve iş, kip seçimine göre iki çekirdeğe bölünür. Görüntü işleme de olabildiğince donanımda yapılır.

```
IMX219 (1920×1080 Bayer) ─CSI─► VPAC ISP (Bayer→NV12, 2A)  ─► VPAC MSC ölçekleyici          [donanım]
                                                                 │ canlı kip: doğrudan 960×540
                                                                 ▼
               A53: en yeni kare (eski kareler atılır) → NV12→BGR → letterbox/kesit kırpma   [CPU]
                     │                                     │
            C7x_1 (TIDL, INT8)                    C7x_2 (TIDL, INT8)                            [hızlandırıcı]
                     │                                     │
               A53: ızgara kod çözme + sınıf bazlı NMS + kesit birleştirme → takip ve benzersiz sayım → MJPEG
```

| Kip | Ne yapar | Çekirdek kullanımı |
|---|---|---|
| **canlı** | Her kare tam olarak bir kez işlenir | Ardışık kareler sırayla C7x_1 / C7x_2'ye gider (çıkarım hızı ~2 kat) |
| **hassas** | Kare %15 örtüşmeli 2×2 parçaya bölünür; her parça 960×544'te işlenir (küçük insanlar ~1,7 kat büyük görünür) | Jüri değerlendirmesinde 4 parça → her çekirdeğe 2 (gecikme ~yarıya iner); canlı uygulamada her çekirdek ayrı kareyi işler (kare düzeyinde boru hattı, verim daha yüksek) |
| **hibrit** (isteğe bağlı; A53 yükü yüksek, kartta 4 FPS) | C7x_1 her kareyi tam işler; C7x_2 her karede 2×2 parçalardan birini sırayla tarar; parça sonuçları 0,5 sn tutulup tam kare sonuçlarıyla birleşir | Canlı hız korunur, küçük nesne taraması arka planda sürer |

**Takip ve benzersiz sayım** (`src/takip.py`, `src/kamera_hareketi.py`). Drone görüntüsünde insanlar 8–20 pikseldir. Bu boyutta 3 piksellik bir kayma bile iki kare arasındaki IoU'yu 0,3'ün altına düşürür; yalnız IoU ile eşleyen bir takipçi aynı kişiye yeni kimlik verir ve sayım şişer. İki önlem alındı:
- **Kamera hareketi telafisi:** Arka plandaki köşe noktaları optik akışla izlenir, RANSAC ile kameranın kayması (dönme + ölçek + öteleme) bulunur ve izler eşlemeden önce bu kaymayla taşınır. Tespit kutuları maskelenir ki hareket eden taşıtlar kamera hareketi sanılmasın. Kod, takım kaptanının önceki bir tek hedef takip projesinden uyarlandı.
- **Küçük hedef merkez kapısı:** IoU ile eşlenemeyen iz, aynı sınıftan en yakın tespite merkez uzaklığıyla bağlanır. Kapı yarıçapı hedef boyuyla ölçeklenir ama en az 6 pikseldir. Aynı ders, OpenCV'nin TrackerNano takipçisinde küçük hedefleri 10 piksele kırpan sınırın kaldırılmasıydı (opencv/opencv#30772, takım üyesinin katkısı).

Ölçüm (`training/analiz/takip_deney.py`): 3 kalabalık test karesi üzerinde drone kaydırması ve 0,08°/kare dönme taklit edildi, 30 karelik diziler, hassas kip tespitleri. Gerçek nesneler etiketlerden bilindiği için sayım doğrudan karşılaştırılabilir.

| Kaydırma (px/kare) | Yalnız IoU: insan sayımı / gerçek | Nesne başına kimlik | Yeni takipçi: sayım / gerçek | Nesne başına kimlik |
|---|---|---|---|---|
| 3 | 734 / 698 (+%5,2) | 1,12 | 716 / 698 (+%2,6) | 1,13 |
| 6 | 728 / 709 (+%2,7) | 1,11 | 721 / 709 (+%1,7) | 1,11 |
| 10 | 962 / 731 (**+%31,6**) | 2,54 | 730 / 731 (−%0,1) | 1,13 |

Gerçek test videolarında (ardışık kareler, hassas kip tespitleri) karşılaştırma. "Yaklaşık gerçek" sayı, etiketli kutuların kamera telafisiyle kareler arasında bağlanmasıyla bulundu (en az 3 karede görülen nesne):

| Test videosu | Yaklaşık gerçek | Yalnız IoU | Yeni takipçi |
|---|---|---|---|
| Kalabalık yürüyüş, insan (36 kare) | 112 | 53 (−%53) | 118 (+%5) |
| Yol çalışması, insan (36 kare) | 20 | 29 (+%45) | 24 (+%20) |
| Yol çalışması, taşıt | 14 | 13 | 12 |
| Şehir otoyolu, insan (48 kare) | 6 | 5 | 15 |
| Şehir otoyolu, taşıt | 40 | 11 | 17 |

Toplam insan sayım hatası 69'dan 19'a iner. Hızlı giden otoyol taşıtlarında iki takipçi de eksik sayar (kare başına kendi boyundan fazla ilerleyen araçlar); bu bilinen bir sınırdır.

Kamera telafisinin payı hızlı harekette görünür: 10 px/kare'de yalnız merkez kapısıyla sayım 791 (+%8,2, nesne başına 1,28 kimlik), kamera telafisi eklenince 730.

Jüri değerlendirmesinde (`degerlendir.sh`) ana metrik hassas kipte, ek metrik canlı kipte ölçülür; ikisi de iki çekirdekle çalışır. İkinci çekirdek açılamazsa betik tek çekirdekle devam eder.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. Model ve TIDL derleme çıktıları repodadır (`model/`), indirme gerekmez. `requirements.txt` ve `apt.txt` boştur: kod yalnız Edge AI paketinin getirdiği `numpy`, `onnxruntime` (TIDL) ve `python3-opencv`'yi kullanır.

```bash
# 1) Referans ortam (şartname 4. bölüm): Minimal v2026.1 imajı yazılmış kartta
sudo apt update && sudo apt install t3-gem-o1-edgeai git
sudo nano /boot/uEnv.txt      # overlays= satırının sonuna: k3-am67a-t3-gem-o1-edgeai-apps.dtbo (yoksa)
sudo reboot                   # GEREKLİ: paket C7x yazılımını günceller; yeniden başlatmadan
                              # TIDL "IPC init failed" hatası verir (Minimal imajda denendi)

# 2) Repo ve değerlendirme (repo kök dizininden)
git clone https://github.com/<kullanici-adi>/challenge-01.git && cd challenge-01
python3 olcum/kontrol.py --takim digivision-ai
sudo python3 olcum/calistir.py --takim digivision-ai     # -> sonuclar/<tarih>/digivision-ai/cikti/sonuc.json

# 3) Canlı uygulama (root, TI Edge AI ortamı); tarayıcıda http://<kart-ip>:8080/
sudo su
source /opt/t3-edgeai-env
python3 takimlar/digivision-ai/src/canli.py --kaynak imx219 \
  --model takimlar/digivision-ai/model/yolox_s_lite_960.onnx \
  --artifacts takimlar/digivision-ai/model/artifacts
# USB kamera: --kaynak /dev/video2 | video dosyası: --kaynak deneme.mp4 (kısa klipte --bellek: kareler önceden
# çözülür, A53'te yazılım H.264 çözme tespitle yarışmaz) | --kip canli (varsayılan) / hassas / hibrit
# --cizim tespit (varsayılan: her karenin tüm tespitleri + iz no) / iz (yalnız onaylı izler)
# Kapatmak için Ctrl+C ya da SIGTERM (kill -9 kullanmayın: hızlandırıcı iletişimi yarıda kalır)
```

## Model

- **Mimari:** YOLOX-s-lite (TIDL uyumlu "lite" yapı: SiLU→ReLU, Focus→3×3 adım-2 evrişim, SPP 5/9/13 → art arda 3×3 max-pool; sonuncusu matematiksel olarak eşdeğerdir). Giriş **960×544** (16:9; drone karesinin en-boy oranı korunur, küçük nesneler için 640×640'tan %27 daha fazla piksel). 8,9 M parametre, 33,4 GFLOPs.
- **Model biçimi:** ONNX (opset 11), **uint8 giriş** (ilk düğüm Cast; A53'te float dönüşümü ve 4 kat büyük tensör kopyası olmaz, dönüşüm C7x'te yapılır) + TIDL 11_00_06_00 derleme çıktıları (`model/artifacts/`).
- **Model dosyaları:** `model/yolox_s_lite_960.onnx`, `model/artifacts/`.
- **Görev türü:** Nesne tespiti, 2 sınıf (`tasit`, `insan`) + IoU tabanlı takip ve benzersiz sayım.
- **Başarım metriği ve gerekçesi:** **mAP@0.5** (COCO 101 nokta enterpolasyonu; pycocotools ile birebir aynı sonucu verdiği doğrulandı, `training/map_dogrula.py`). Arama-kurtarma ve sayımda önemli olan nesnenin bulunması ve kabaca konumudur; 40 piksellik bir insanda etiket sınırının kendisi ±2–3 piksel belirsizdir ve sıkı IoU eşikleri bu belirsizliği orantısız cezalandırır. Ek olarak sınıf AP'leri, küçük nesne (<32×32 px) mAP'si, 0,25 güvende kesinlik/duyarlılık, uçtan uca ve yalnız hızlandırıcı gecikmesi `sonuc.json`'a yazılır.
- **Eğitim verisi:** Takımın TEKNOFEST Havacılıkta Yapay Zekâ çalışmasında oluşturduğu, kendisine ait drone görüntü kümesi: 22.912 görüntü (çoğu 3840×2160), 327.067 kutu (taşıt 231.456, insan 95.611), YOLO biçiminde etiketli. Veri seti yayımlanmamıştır.
- **Test verisi ve sızıntı önlemi:** Eski kümede test karelerinin %95'i eğitimdeki videolardan geliyordu (komşu kareler → şişik skor). Bu yüzden veri **video düzeyinde** yeniden bölündü (`training/veri_hazirla.py`): bir videonun bütün kareleri tek bölmeye girer, kimliği belirsiz numaralı diziler yalnız eğitim/doğrulamaya alınır. Ardından görsel parmak izi denetimiyle kalan kopyalar da ayıklandı (ayrıntı: Sonuçlar). `test-seti/` temiz kalan 133 videodan, her videodan eşit aralıklı kareler alınarak seçildi (`training/test_seti_yap.py`). Kalibrasyon kareleri yalnız eğitim bölmesindendir. Test görüntüleri yüksekten çekilmiş, kişilerin tanınamadığı karelerdir.
- **Eğitim süreci:** İki aşama, betikler `training/` altında (RTX 5070 Ti, fp16, yığın 32).
  1. **Ana eğitim (20 epok):** COCO ön-eğitimli YOLOX-s (Megvii, Apache-2.0) ağırlıklarından başlanarak lite yapıya uyarlandı; mozaik + mixup, 16:9 çoklu ölçek. 4K karelerden örtüşmeli 2×2 kesitler eğitime eklenerek küçük nesneler büyük ölçekte de gösterildi (48.748 eğitim görüntüsü).
  2. **Hassas kip için ince ayar (18 epok):** Hassas kip kareyi 2×2 parçaya bölüp her parçayı ~1,7 kat büyütür; ama 4K olmayan karelerde eğitimde bu ölçekte örnek yoktu. `training/ft_veri.py` bu karelerden hassas kiple aynı geometride (%15 örtüşmeli 2×2) 17.614 kesit üretti (toplam 66.362 görüntü). Mozaik ölçek aralığı yukarı kaydırıldı (0,5–1,8), öğrenme oranı yarıya indirildi. Doğrulama setinin tamamında mAP@0.5 0,748 → **0,760**. Teslim modeli bu aşamanın son epoku; seçim doğrulama setine göre yapıldı. Test setinde iki aşama arasındaki fark istatistiksel olarak anlamlı değildir (aşağıda).
- **Hızlandırıcıya derleme:** edgeai-tidl-tools 11_00_06_00 (kartın PSDK 11.00.00.06 sürümüyle eşleşir), C7x firmware 11_00_00_00. INT8, asimetrik nicemleme; tüm tahmin (reg/obj/cls) evrişimleri 16 bit (`training/derle.py`). İlk evrişimin de 16 bit yapıldığı derleme kartta emülasyondan saptığı için kullanılmadı (Sonuçlar). TI'ın kendi ölçümünde YOLOX-s düz 8 bitte 5,8 AP kaybederken karma hassasiyetle kayıp 0,2 AP'ye iner; kendi modelimizdeki etkisi aşağıdaki tabloda.
- **Hızlandırıcıda / CPU'da çalışan kısım:** ONNX grafiğinin **200 düğümünün 200'ü** tek bir TIDL alt grafiğinde C7x/MMA'da çalışır (uint8→float dönüşümü, gövde, FPN/PAN, başlık, sigmoid). CPU'da (A53) yalnız: görüntü okuma ve letterbox küçültme, ızgara kod çözme (numpy), sınıf bazlı NMS, hassas kipte kesit sonuçlarının birleştirilmesi ve takip.
- **Hazır model kullanıldıysa:** YOLOX-s COCO ağırlıkları (Megvii-BaseDetection/YOLOX, Apache-2.0), yalnız başlangıç noktası olarak.

## Sonuçlar

**Test seti** (`test-seti/`): 400 görüntü, **133 farklı video**, eğitimde ve doğrulamada hiç kullanılmamış. Video düzeyinde bölme tek başına yetmedi: görsel parmak izi denetimimiz (`training/sizinti_denetle.py`, 256 bitlik dHash) ilk test setimizde 22 görüntünün eğitimde neredeyse aynı kopyası olduğunu buldu. Nedenleri aynı videonun "ad (1)" adlı ikinci kopyası, farklı stok koduyla satılan aynı çekim ve tek tek numaralanmış komşu karelerdi. Test seti bu yüzden yeniden kuruldu (`training/test_seti_yap.py`). Herhangi bir karesi eğitim/doğrulamadaki bir görüntüye 36 bitten yakın olan, adı " (n)" eki atılınca ya da sayıları atılınca eğitimdeki bir adla eşleşen video grubu tümüyle dışlandı. Sonuç: test görüntülerinin eğitim+doğrulamadaki 51.062 görüntüye en yakın uzaklığı **en az 42, ortanca 81 bit**. Karşılaştırma için aynı videonun komşu kareleri tipik olarak 45 bit içindedir. Her test görüntüsünün en yakın uzaklığı `test-seti/kaynak.csv`'de yazılıdır.

Doğruluk (teslim modeli, FP32, bilgisayarda; köşeli parantez: görüntü düzeyinde bootstrap %95 güven aralığı). Alttaki üç satır aynı test setinin **kartta**, resmî `olcum/calistir.py` ile, repo GitHub'dan temiz klonlanarak ölçülen sonucudur (18 Aralık, T3 uzaktan erişim kartları). Şartnamedeki referans ortamda (Minimal v2026.1 + t3-gem-o1-edgeai 11.0) ve Desktop imajlı ikinci bir kartta sonuçlar birebir aynıdır: `docs/kart_juri_sonuc_minimal.json`, `docs/kart_juri_sonuc.json`: kartta INT8 sonuç FP32 ile aynıdır.

| | Canlı kip (tam kare, 1 geçiş) | **Hassas kip (2×2, 4 geçiş)** | Çok ölçekli (2×2 + 3×3, 13 geçiş) |
|---|---|---|---|
| **mAP@0.5** | 0,710 [0,678–0,747] | **0,793 [0,757–0,819]** | 0,811 [0,785–0,838] |
| Taşıt AP@0.5 | 0,942 | 0,950 [0,930–0,963] | 0,950 |
| İnsan AP@0.5 | 0,478 | 0,637 [0,573–0,687] | 0,673 |
| Küçük nesne (<32×32 px) mAP@0.5 | | 0,730 | |
| Kesinlik / duyarlılık (güven 0,25) | | 0,820 / 0,816 | |
| **Kartta jüri betiği** (TIDL INT8, iki C7x): mAP@0.5 | **0,712** | **0,796** | **0,813** |
| Kartta jüri betiği: insan / taşıt AP@0.5 | | 0,643 / 0,949 | 0,677 / 0,949 |
| Kartta FPS, gecikme ort. / p95 (ms) | **16,7**, 59,8 / 99,7 | 7,4, 135,6 / – | 2,5 |

İki eğitim aşamasının test setinde karşılaştırması (eşleştirilmiş bootstrap, aynı yeniden örneklemler): ince ayar − ana model = hassas kipte −0,3 puan [−1,1, +0,5], canlı kipte +0,5 puan [−0,4, +1,6]; fark anlamlı değil. Doğrulama setinde ince ayar +1,2 puan önde olduğu için teslim modeli odur.

**Kartta hız** (T3 Gemstone O1, t3-gem-o1-edgeai 11.0-3, TIDL; `src/kart_olc.py`, ham çıktı `docs/kart_hiz_olcumu.json`, 1920×1080 test görüntüleri, ısınmadan sonra 50 tekrar ortalaması):

| Ölçüm | Sonuç |
|---|---|
| Yalnız model (960×544, INT8), C7x_1 / C7x_2 | 36,7 / 36,8 ms |
| İki C7x paralel (iki oturum, `core_number=1/2`) | **49,8 çıkarım/sn** (tek C7x: 27,2) → 1,83 kat |
| Canlı kip, aşamalar (tek iş parçacığı) | ön işleme 10,0 + hızlandırıcı 36,9 + kod çözme/NMS 11,8 = **58,8 ms** |
| Hassas kip (2×2): tek C7x → iki C7x | 229 → **152 ms** |
| Çok ölçekli (2×2 + 3×3), iki C7x | 430 ms |
| Düşük gecikme kipi (`inference_mode=2`, tek kare iki C7x'e bölünür) | **27,2 ms** (aynı modelin tek C7x süresi 36,8 ms) |
| `high_resolution_optimization=1` | 43,9 ms (36,8'e göre yavaş; kullanılmadı) |
| Canlı uygulama (`src/canli.py`), 1080p kaynak, iki C7x | canlı kip **14,9 FPS**, hassas kip **7,1 FPS** (ilk sürüm: 9,1 / 3,9; ayrıntı aşağıda) |

**Kartta hız iyileştirmesi (A53 darboğazı).** İlk kart kaydında hassas kip 3,9 FPS'te kaldı. Kartta aşama aşama ölçüp şu değişiklikleri yaptık; hepsinde tespit çıktısı bit düzeyinde aynı kaldı (jüri mAP'si 0,7962 değişmedi):

| Değişiklik | Kartta etkisi |
|---|---|
| Kod çözmede nesnellik ön süzgeci (skor = nesnellik × sınıf olasılığı ≤ nesnellik; yalnız nesnelliği eşiği geçen çapalar çözülür) | kod çözme 11,8 → **1,0 ms**/geçiş |
| Letterbox: küçültme doğrudan iş parçacığına özel dolgulu tuvale, HWC→CHW `cv2.split` ile | ön işleme 12,4 → 10,5 ms/kesit |
| Kesit ön işleme boru hattı: bir kesit C7x'te çalışırken sıradakiler CPU'da hazırlanır | jüri hassas kip 6,5 → 7,5 FPS, canlı kip 15,6 → 16,7 FPS |
| Canlı uygulamada hassas kip: iki C7x ayrı kareleri işler (önce her kare iki çekirdeği bekliyordu) | saf tespit verimi 7,0 → 9,5 kare/sn |
| Kamera hareketi küçültmesi: 1080p'den doğrudan INTER_AREA yerine 2 kat doğrusal + gri + alan (gri düzeyde en çok 1 fark; takip deneyi sonuçları ±1 sayım) | 32,6 → **9,3 ms** |
| Tespit, takip ve çizim/JPEG ayrı iş parçacıklarında (C7x işçisi CPU işini beklemez) | canlı uygulama hassas 5,9 → **7,1 FPS**, canlı 12,6 → **14,9 FPS** |

Ekranda artık her karenin tüm tespitleri (skor ≥ 0,3) çizilir, onaylı bir izle eşleşenlere iz numarası yazılır. Önceden yalnız 3 karede doğrulanmış izler çiziliyordu; yeni görünen ya da hızlı hareket eden nesneler birkaç kare kutusuz kalıyordu. Kart üzerindeki çizim, jüri değerlendirmesindeki tespitlerle aynıdır.

**Kartta bulunan ve düzeltilen hata: 16 bit ilk katman.** PC emülasyonunda ilk evrişimi de 16 bit yapmak INT8 kaybını 0,34'ten 0,06 puana indiriyordu. Kartta ise bu derlemenin çıktısı emülasyondan saptı (aynı giriş tensörü için kutu korelasyonu 0,66) ve jüri betiği mAP'yi 0,745 ölçtü. Yalnız tahmin katmanları 16 bit olan derlemede kart ile emülasyon birebir aynı çıktı verdi (korelasyon 1,000). Teslim modeli bu ayarla derlendi. Ders: nicemleme ayarları kartta, aynı tensörle emülasyona karşı doğrulanmalı.

**İnsan sınıfı neden zor? Boyut kırılımı** (test seti, 3.672 insan kutusu; kutu kenarı = √(genişlik×yükseklik), özgün çözünürlükte). İnsanların ortanca kenarı **18,7 piksel**; canlı kipte görüntü yarıya küçüldüğü için model onları ~9 piksel görür. Taşıtların ortanca kenarı 60 pikseldir.

| İnsan kenarı (px) | Adet | AP@0.5 canlı kip | AP@0.5 hassas kip |
|---|---|---|---|
| < 8 | 97 | 0,03 | 0,13 |
| 8–12 | 593 | 0,19 | 0,44 |
| 12–16 | 796 | 0,34 | 0,55 |
| 16–24 | 888 | 0,38 | 0,60 |
| 24–32 | 684 | 0,72 | 0,83 |
| 32–64 | 476 | 0,82 | 0,85 |
| ≥ 64 | 138 | 0,78 | 0,78 |

Sınıf karışması yok denecek kadar azdır: insanların %0,4'ü taşıt sanıldı. Asıl sorun piksel azlığıdır. IoU eşiği 0,3'e indirildiğinde hassas kipte insan AP'si 0,64'ten 0,77'ye çıkar; yani bulunan küçük insanların bir kısmında kutu yalnız 1–2 piksel kayıktır. Elle incelemede bazı "yanlış alarmların" etiketlenmemiş gerçek insanlar olduğu görüldü; test etiketleri buna rağmen değiştirilmedi.

**Denenen çıkarım seçenekleri** (ana model üzerinde, test seti, yeniden eğitim yok; `training/analiz/` betikleriyle):

| Seçenek | Geçiş/kare | İnsan AP | mAP@0.5 |
|---|---|---|---|
| Tam kare | 1 | 0,469 | 0,705 |
| Tam kare + 2×2 | 5 | 0,632 | 0,794 |
| **Yalnız 2×2 (seçilen hassas kip)** | **4** | **0,642** | **0,796** |
| Tam kare + 3×3 | 10 | 0,635 | 0,795 |
| 2×2 + 3×3 (çok ölçekli) | 13 | 0,672 | 0,810 |
| NMS eşiği 0,6 / 0,65 (0,5 yerine), 2×2 + tam kare | 5 | 0,624 / 0,616 | 0,790 / 0,785 |
| Ağırlıklı kutu birleştirme (WBF), tam + 2×2 + 3×3 | 14 | 0,664 | 0,809 (NMS: 0,809) |

Yalnız 2×2, tam kare eklemekle aynı sonucu verir ve 4 geçiş iki çekirdeğe eşit bölünür; bu yüzden seçildi. Çok ölçekli tarama (2×2 + 3×3) kartta +1,7 puan daha verir (0,813; insan AP 0,643 → 0,677) ama 3 kat iş ister (2,5 FPS). Kazanç test setine özgü değil: doğrulama setinden rastgele 400 1080p karede (FP32) 2×2 0,842, 2×2 + 3×3 **0,851**, tam kare + 2×2 0,845. Ana metrik gerçek zamanlı hassas kipte kalır; jüri betiği çok ölçekli kipi ek metrik olarak ayrıca ölçer (`mAP50_cok_olcekli`, `cok_olcekli_fps`; kapatmak için `--cok-olcekli-ek 0`). Canlı uygulamada `--kesitler 2,3` ile açılır.

**640p/720p kareler.** 1536 pikselden küçük karelerde 2×2 kesit tek başına insanı kaybediyordu, tam kare de küçük nesneyi. Bu karelerde hassas kip artık tam kare + 2×2 kullanır (5 geçiş): doğrulama setinin bu boydaki 109 karesinde mAP 0,672 (tam kare) → **0,686** (yalnız 2×2: 0,643). Test setinde bu boyda yalnız 9 kare olduğundan jüri sonucu değişmedi.

**Dış veri testi: UAV123** (`training/analiz/uav123_deney.py`, ham çıktı `training/analiz/uav123_FT.log`). Eğitimde hiç kullanılmamış, başka bir ekibin başka ülkede çektiği drone videoları (Mueller vd., ECCV 2016; 1280×720). Veri seti tek hedef takip içindir: her karede yalnız bir nesne etiketlidir. Bu yüzden ölçüt, etiketli hedefin doğru sınıfla bulunma oranıdır; kesinlik ölçülemez. Görüntüler lisans nedeniyle repoya konmadı. Araç, insan, grup içindeki insan ve bisikletli dizilerden her 20. kare alındı (4.326 kare, PC'de FP32):

| Kip | Taşıt (car) | İnsan (person) | Grup içinde insan | Bisikletli | Kamyon | **Toplam** (IoU ≥ 0,5 / ≥ 0,3) |
|---|---|---|---|---|---|---|
| Tam kare | 0,859 | 0,794 | 0,820 | 0,534 | 0,230 | 0,791 / 0,833 |
| Yalnız 2×2 | 0,846 | 0,778 | 0,865 | 0,598 | 0,259 | 0,790 / 0,838 |
| **Tam kare + 2×2 (720p'de hassas kip)** | **0,893** | **0,832** | **0,883** | **0,613** | 0,267 | **0,833 / 0,876** |

720p için seçtiğimiz tam kare + 2×2 kuralı (doğrulama setine göre seçildi) dış veride de en iyisi: tam kareye göre +4,2 puan. Zayıf nokta kamyon: UAV123'teki kamyonlar alçaktan, eğik açıyla ve kareyi dolduracak kadar yakından çekilmiş. Eğitim verimiz ağırlıkla tepeden bakan, uzak görüntüler olduğu için bu nesneleri büyük ölçüde kaçırıyoruz.


**Denenen ve seçilmeyen: P2 (adım-4) çıkış seviyesi.** Küçük nesneler için başlığa dördüncü, yüksek çözünürlüklü bir seviye ekleyip (33,4 → 74,4 GFLOPs) ana modelden ince ayar yaptık. İlk test setimizde hassas kipte (tam kare + 2×2) 0,773 (ana model 0,777), canlı kipte 0,696 (0,690), küçük nesnede 0,733 (0,732) verdi; çıkarım ise 2,2 kat yavaşladı. Küçük nesne kazancını parçalı tarama zaten sağladığı için teslim modeli P2'siz YOLOX-s-lite'tır (`training/p2_model.py` deney için repodadır).

**INT8 nicemleme etkisi** (TIDL 11_00_06_00 PC emülasyonu, canlı kip, aynı görüntülerde FP32 ile karşılaştırma):

| Model / derleme | Görüntü | FP32 | INT8 (karta giden) | Kayıp |
|---|---|---|---|---|
| **Teslim modeli: ince ayar, uint8 giriş, tahmin katmanları 16 bit** | test setinden 100 | 0,8535 | **0,8513** (emülasyon) | 0,22 puan |
| Teslim modeli, **kartta** (resmî jüri betiği, hassas kip) | test seti, 400 | 0,7934 | **0,7962** | kayıp yok |
| İlk evrişim de 16 bit (kullanılmadı) | test setinden 100 / kartta 400 | 0,8535 / 0,7934 | 0,8529 emülasyon / **0,745 kart** | emülasyon 0,06, kart **4,8 puan** |
| Ana model, float giriş (ilk evrişimin 16 bit ayarı ad uyuşmazlığı yüzünden uygulanmamıştı) | ilk test setinden 100 | 0,8229 | 0,8195 | 0,34 puan |
| Epok 1 modeli | ilk test setinden 100 | 0,5701 | 0,5719 | yok |

Not: TIDL, evrişimi ardındaki ReLU ile birleştirdiği için 16 bit katman listesinde evrişim yerine ReLU çıkışının adı verilmelidir; `training/derle.py` bunu kendisi yapar.

Eğitim boyunca doğrulama mAP@0.5 (YOLOX değerlendiricisi, 2.314 doğrulama görüntüsü): epok 10: 0,746 · epok 15: 0,747 · **epok 20: 0,748**.

## Demo videosu

**https://youtu.be/fcw7Xtq9qv4** (1 dk 25 sn, kesintisiz)

T3 uzaktan erişim kartında (o1-08) canlı çalışma: bağlantı ve kart bilgisi terminalde, yayında sağ üstte kartın adı ve ilerleyen saati görünür. Kullanılan görüntünün eğitim verisinde olmadığı videonun başında gösterilir: her saniyeden bir kare eğitim + doğrulama setindeki 51.062 görüntüyle dHash ile karşılaştırıldı, en yakın uzaklık 68 bit (test seti kuralımız > 36 bit). Demo düzeni betikleri bilgisayar tarafındadır: klip hazırlama ve sızıntı denetimi, kart kurulumu, port yönlendirmesiyle canlı yayın.

## Bu yarışmadaki katkı

Eğitim verisi takımın TEKNOFEST Havacılıkta Yapay Zekâ yarışması için önceden topladığı ve etiketlediği veridir. Bu yarışma süresinde yapılanlar: verinin video düzeyinde sızıntısız yeniden bölünmesi, TIDL uyumlu YOLOX-s-lite modelinin 960×544 girişle sıfırdan eğitilmesi, TIDL derleme ve karma hassasiyet ayarlarının ölçülerek seçilmesi, kart üzerinde çalışan tespit, hassas kip, takip/sayım ve canlı yayın uygulaması, değerlendirme betikleri.

## Kullanılan yapay zekâ araçları

Geliştirmede Anthropic'in Claude yapay zekâ asistanı (Claude Code) kullanıldı: araştırma (TIDL belgeleri, yarışma kuralları), veri hazırlama ve eğitim betiklerinin yazımı, kod incelemesi ve README taslağı. Eğitim ve bilgisayardaki ölçümler takımın bilgisayarında, kart ölçümleri ve demo T3 uzaktan erişim kartlarında çalıştırılmıştır; tüm sonuçlar repodaki betiklerle yeniden üretilebilir.

## Takım ve lisans

- **Takım:** DUP1-DigiVision AI
- **Takım Kaptanı:** MEG-1453 (GitHub) · [T3 Forum: meg-1453](https://community.t3gemstone.org/u/meg-1453)
- **Üyeler (T3 Gemstone Forum profilleri):**
  - [meg-1453](https://community.t3gemstone.org/u/meg-1453) (kaptan)
  - [era](https://community.t3gemstone.org/u/era)
  - [medineokan](https://community.t3gemstone.org/u/medineokan)
  - [eslem](https://community.t3gemstone.org/u/eslem)
  - [kizilcinarmuhyiddin](https://community.t3gemstone.org/u/kizilcinarmuhyiddin)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - YOLOX (Megvii-BaseDetection) — kod ve COCO ön-eğitimli ağırlıklar, Apache-2.0
  - TI edgeai-tidl-tools 11_00_06_00 — TIDL derleyici ve ONNX Runtime TIDL sağlayıcısı, TI Text File License; derlenmiş TIDL dosyaları bu araçla üretilmiştir
  - ONNX Runtime (MIT), NumPy (BSD-3-Clause), OpenCV (Apache-2.0), Pillow (HPND), PyTorch (BSD-3-Clause, yalnız eğitimde)
  - Kamera boru hattı T3 Gemstone `examples/ai` örneğinden uyarlanmıştır (Apache-2.0)
  - Eğitim ve test verisi: takıma aittir
