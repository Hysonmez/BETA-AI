# KROKİ

Tek kamera ve kartın kendi ivmeölçeriyle, iç mekânda yürünebilir zemini bulup kuş bakışı bir harita (kroki) çıkaran ve bu haritada engellerden kaçan yolu, tamamen T3 Gemstone O1 kartının üzerinde, gerçek zamanlı hesaplayan sistem.

> **Öne çıkan:** Edge AI kurulumunda hiç kullanılmayan **MCU R5F** çekirdeğine kendi FreeRTOS firmware'imizi yazdık. Kart IMU'su orada 1 kHz'de okunuyor; tüm yapay zekâ hattı çalışırken en büyük zamanlama sapması **50 µs** (Linux'ta 11,6 ms). Aynı çekirdek, segmentasyon modelini **kartta, çalışırken ve etiketsiz** olarak yeni mekâna uyarlıyor. Bunun için C7x, DMPAC-DOF ve MCU R5F birlikte çalışıyor. Ayrıntılar: [Bu yarışmadaki katkı](#bu-yarışmadaki-katkı).

## Problem ve kullanım senaryosu

**Problem.** İç mekânda hareket eden bir sistemin (küçük bir robot ya da bir kişinin yanında taşınan yardımcı cihaz) üç soruyu sürekli cevaplaması gerekir: *Önümde nereye basabilirim? Şimdiye kadar gördüğüm yer neye benziyor? Hedefe hangi yoldan, neye çarpmadan giderim?* Bunun alışılmış çözümü lazer tarayıcı (lidar) ve güçlü bir bilgisayardır; ikisi de pahalı, ağır ve enerji ister. KROKİ aynı soruları **tek bir kamera ve kartın üzerindeki ivmeölçerle** cevaplar:

1. Her karede derin öğrenme modeli her pikseli *yürünebilir zemin* ya da *engel* olarak ayırır (hızlandırıcıda).
2. İvmeölçerden kameranın eğimi bulunur; zemin maskesi bu eğim ve bilinen kamera yüksekliğiyle metre ölçekli kuş bakışı görünüme çevrilir.
3. Zeminin kareden kareye kayması (kartın optik akış donanımı) cihazın ne kadar ilerleyip döndüğünü verir; kuş bakışı görünümler bu konuma göre üst üste eklenerek kroki birikir.
4. Krokide A* algoritması engellerden güvenli uzaklıkta kalan yolu bulur ve "sola 30° dön, 1 m ilerle" biçiminde yön önerisi üretir.

Model senaryodan bağımsız tek bir şeyi öğrenir: *bu piksel yürünebilir düz zemin mi?* Bu yüzden sistemin geçerli olduğu yer **düz zeminli iç mekânlardır** (koridor, oda, ofis, okul, hastane). Moloz yığını gibi düz olmayan zeminler kapsam dışıdır: kuş bakışı dönüşümü düz zemin varsayar.

**Neden bulutta ya da bilgisayarda değil, kartta (uçta)?**

- **Gecikme:** Hareket ederken engelden kaçmak kapalı bir döngüdür. Kartta kare başına model 20 ms, tüm hat 30 kare/sn çalışıyor (aşağıdaki Sonuçlar). Görüntüyü buluta gönderip yanıt beklemek hem ağ gecikmesini hem kesinti riskini döngüye sokar.
- **Bağlantı:** İç mekânda (bodrum, merdiven boşluğu, büyük binaların iç kısımları) ağ çoğu zaman zayıftır ya da yoktur. KROKİ kurulumdan sonra internetsiz çalışır.
- **Mahremiyet:** Kamera evlerin, okulların, hastanelerin içini görür. Görüntü karttan hiç çıkmaz; dışarıya gerekirse yalnızca kroki ve yön önerisi verilir.
- **Maliyet, boyut ve enerji:** Lidar ve dizüstü bilgisayar yerine tek kamera ve avuç içi bir kart. Kartın özel birimleri (C7x/MMA, VPU, MSC, DMPAC) işi CPU'dan alır: aynı model kartın ARM çekirdeklerinde ~800 ms/kare sürüyor, hızlandırıcıda 20 ms (~38×).

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A), T3 Gemstone OS + Edge AI SDK 11.0.
- **IMU:** Kartın üzerindeki ICM-20948 (SPI; jiroskop + ivmeölçer + manyetometre). `imu/imu-udp` (C) sensörü 100 Hz'de okur, Mahony AHRS filtresiyle yönü hesaplar ve kart içinde (127.0.0.1, ağ yok) uygulamaya gönderir. Kameranın eğimi ve yuvarlanması buradan gelir; kuş bakışı harita bu eğimle kurulur.
- **Kamera (canlı kaynak, kodda hazır):** Karta rijit bağlanacak USB kamera (`v4l2:` kaynağı) ya da ağ üzerinden telefon kamerası (`url:` kaynağı, `araclar/demo_telefon.sh`). Kamera ile IMU arasındaki açı takıldıktan sonra bir kez ölçülür (`araclar/kart_imu_kalib.py`). **Durum:** Karta yalnızca dönem dönem erişebildik ve teslim tarihine kadar kamera düzeneğini kuramadık. Bu yüzden canlı kamera yolu gerçek bir kamerayla **denenmedi**; telefon betiği taklit bir telefon akışıyla (MJPEG) uçtan uca denendi. Kartta yapılan tüm ölçümler ve demo videosu kayıtlı TUM RGB-D verisiyle alındı (aşağıda).
- **Taşıma ve güç (hedeflenen kullanım):** Kart, kamera ve powerbank birlikte taşınır; çalışırken PC ya da internet gerekmez. Ekran kaydı kartta VPU ile alınır (`--kayit`). Geliştirmede arayüz USB-C kablosu üzerinden (yerel bağlantı, internet değil) PC tarayıcısında izlendi.
- **Geliştirme ve ölçüm (canlı sistemin parçası değil):** TUM RGB-D veri seti üç iş için kullanıldı: eğitim verisi (`training/`), doğruluk ölçümü (gerçek konum ve derinlik kayıtlı olduğu için; `araclar/odometri_dogrula.py`, `ipm_dogrula.py`) ve kamera düzeneği yokken uygulamayı kayıtlı videoyla çalıştırma (`araclar/app_tum.py`). TUM'a özgü kodun tamamı `araclar/tum.py`'dedir; `src/kroki/` yalnızca canlı sistemi (kamera + kart IMU'su) içerir.

![Kartta çalışan KROKİ arayüzü](docs/kroki_arayuz.jpg)

*Kartta VPU ile kaydedilmiş arayüz (TUM pioneer_360 kaydıyla, kamera düzeneği yokken): sol üst segmentasyon (yeşil zemin, kırmızı engel; TIDL 20,4 ms), sol alt kuş bakışı, sağda biriken kroki, mavi izlenen yol, yeşil A* yolu ve yön önerisi.*

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek Python ya da apt paketi gerekmez (requirements.txt, apt.txt boş); model ve TIDL dosyaları repoda (model/).
# C kodlarını kartta derle: imu/imu-udp (kart IMU'su) ve A* çekirdeği
bash takimlar/wolves/araclar/c_derle.sh

# Uygulamayı çalıştırma (kartta, root + Edge AI ortamı; takım klasöründe)
sudo su
source /opt/t3-edgeai-env
cd takimlar/wolves
imu/imu-udp --udp 127.0.0.1 &        # kart IMU'su → 127.0.0.1:5005 (ilk çalıştırmada manyetometre kalibrasyonu)
# Canlı kamerayla (kamera bağlıyken; gerçek kamerayla henüz denenmedi, bkz. Donanım düzeneği):
PYTHONPATH=src python3 -m kroki.app --source v4l2:/dev/videoN --imu kart --h 0.50 --kayit pano.mp4
#   Kayıt:             --kayit pano.mp4          (ekran kartta VPU ile H.264'e kaydedilir)
#   İzleme (isteğe bağlı): --yayin 8080 → PC tarayıcısında http://192.168.7.2:8080/ (USB-C kablosu, internet gerekmez)
#   Kamera iç parametreleri: config/kroki.yaml → kamera

# Yalnızca geliştirme/ölçüm (kamera yokken, TUM kaydıyla; canlı sistemin parçası değil):
#   PYTHONPATH=src python3 araclar/app_tum.py --tum <TUM klasörü> --source file:<video> [kroki.app seçenekleri]
#   Seçenekler:        --akis dof|lk, --hedef baslangic|kesif, --pano-hz, --kroki-aralik, --poz-kayit

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim wolves
```

## Model

- **Mimari:** DeepLabV3+ (MobileNetV2 omurga), TI'nin hızlandırıcı dostu `deeplabv3plus_mobilenetv2_tv_edgeailite` tanımı; giriş 512×288 RGB, çıkış 2 sınıf (0 engel, 1 zemin).
- **Model biçimi:** ONNX (opset 11; normalizasyon modelin içine gömülü, uint8 girdi/çıktı) + TIDL derleme dosyaları.
- **Model dosyaları:** `model/kroki_seg.onnx` (9,6 MB) ve `model/artifacts/`.
- **Görev türü:** Anlamsal segmentasyon (yürünebilir zemin / engel).
- **Başarım metriği ve gerekçesi:** **mIoU** (zemin ve engel IoU'larının ortalaması; maskede 255 = yok sayılır). Kroki doğrudan bu iki sınıfın sınırından çıkar. Piksel doğruluğu, sahnenin çoğunu kaplayan sınıf yüzünden yanıltıcı derecede yüksek çıkar; IoU iki sınıftaki hatayı ayrı ayrı cezalandırır. Ek olarak sınıf başına IoU ve piksel doğruluğu raporlanır.
- **Eğitim verisi:**
  - *TUM RGB-D, Freiburg 2 Pioneer dizileri* (tek salon, robot üstünde ~0,6 m kamera; CC BY 4.0): maskeler derinlikten **otomatik** üretildi (`training/otomatik_etiket.py`: RANSAC zemin düzlemi → 1 zemin, 0 engel, 255 derinlik yok/uzak/kenar). Eğitimde slam/slam2/slam3'ten 2031 kare, doğrulamada pioneer_360'tan 277 kare.
  - *NYU Depth V2* (Silberman vd., ECCV 2012; 464 farklı iç mekân): resmi etiketlerden "floor" ve "floor mat" → zemin, etiketsiz → 255, diğerleri → engel (`training/nyu_hazirla.py`). Eğitim 1231 kare; NYU'nun kendi test bölümünden 136 kare doğrulama. İnsan içeren 82 kare atıldı.
  - *SUN RGB-D* (Song vd., CVPR 2015; NYU kısmı hariç, Kinect v2 / RealSense / Xtion ile çekilmiş binlerce farklı iç mekân): kare başına nesne adlarından floor, ground, halı/kilim/paspas → zemin, diğerleri → engel (`training/sunrgbd_hazirla.py`). Resmi bölme: eğitim 4306 kare, test bölümünden 587 kare doğrulama. İnsan içeren 197 kare atıldı.
  - *TUM RGB-D fr3* (CC BY 4.0; structure_texture_near, nostructure_texture_near_withloop, structure_notexture_near — eğitimdeki salondan farklı bir salon, kamera 0,76–1,02 m, yere yakından bakış; yerde posterler zemin, kumaş kaplı kutular engel): maskeler derinlikten otomatik (`training/otomatik_etiket.py`, `training/veri_hazirla.py --onek rgbd_dataset_freiburg3_`), 1183 kare. Kayıtlarda insan yok.
  - *3D simülasyon evi* (`araclar/sim/`, kendi yaptığımız three.js sahnesi): kusursuz etiket (zemin meshleri ayrı çizilir), rastgele görünüm (zemin dokusu ve tonu, duvar renkleri, ışık, fazladan kutular; eğim 0–35°, kamera 0,35–0,7 m), 1600 kare. Amaç: kamera duvara/zemine çok yakın bakınca zeminin kaçırılması. Aynı evin değiştirilmemiş görünümünden 400 karelik ayrı ölçüm seti (`sim_ev`) eğitime girmez; ama geometri aynı olduğundan bağımsız test sayılmaz.
  - *Bağımsız test (eğitime hiç girmedi):* TUM fr1_floor (başka bir ofis, kamera 0,61 m; insan görünen kareler çıkarıldı), derinlikten otomatik etiket, 683 kare. Açık not: hata analizinde ve karar eşiğinin (engel payı) seçiminde diğer setlerle birlikte bu sete de bakıldı; ağırlıklar bu kareleri hiç görmedi.
  - Tüm kareler 512×288'e **kırpmadan** ölçeklendi (kartta tiovxmultiscaler'ın yaptığıyla aynı geometri).
- **Test verisi:** `test-seti/` — yukarıdaki bağımsız TUM fr1_floor kaydından **304 kare** (iki karede bir; ayak/bacak görünen 455–530 arası kareler ve daha önce çıkarılan insanlı kareler yok). Ofis, eğitimdeki hiçbir mekânla aynı değil; ağırlıklar bu kareleri görmedi. Maskeler Kinect derinliğinden otomatik (RANSAC zemin düzlemi; 1 zemin, 0 engel, 255 derinlik yok/kenar). Kaynak zaman damgaları `test-seti/kaynak.csv`'de. Biçim: [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) → Segmentasyon (`siniflar.txt`, `goruntuler/`, `maskeler/`; 255 = yok sayılır). Lisans: TUM RGB-D, CC BY 4.0 (Sturm vd., IROS 2012).
- **Eğitim süreci:** PC'de, yalnız CPU (PyTorch 2.4.0, `~/Projects/egitim-venv`; betikler `training/`). TI model zoo'nun COCO üzerinde ön-eğitimli ağırlıklarından ince ayar: önce TUM salonu (12 tur × ~8,4 dk), sonra salon + NYU (6 tur × ~13,6 dk), sonra salon + NYU + SUN RGB-D (6 tur × ~31 dk), en son + TUM fr3 ve "yere yakın bakış" çoğaltmasıyla (3 tur × ~39 dk), son olarak + simülasyon verisi (3 tur × ~44 dk). AdamW, lr 2e-4 (OneCycle), çevirme + ölçekle-kırp + parlaklık + loş ortam (gama, kararma, gürültü) çoğaltması. En iyi model doğrulama mIoU ortalamasıyla seçildi.
- **Hızlandırıcıya derleme:** TI `edgeai-tidl-tools` **11_00_06_00** (AM67A, `training/tidl_derle.py`), INT8, 50 kalibrasyon karesi (salon + NYU + SUN + fr3 eşit, yalnız eğitim bölümlerinden) × 10 tekrar. (11_00_08_00 ile derlenen ağ, kartın C7x yazılımıyla açılmadı.)
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modelin **124/124 düğümü C7x/MMA'da**, CPU'ya düşen katman yok. Segmentasyon dışında kartın diğer birimleri de kullanılıyor:

  | Birim | İş | Durum |
  |---|---|---|
  | C7x + MMA | Zemin segmentasyonu (TIDL) | 19,9 ms/kare |
  | VPU | H.264 çözme (video girişi) ve H.264 kodlama (kayıt) | ✅ |
  | VPAC-MSC | 512×288'e ölçekleme | ✅ |
  | DMPAC-DOF | Optik akış → zemin odometrisi | ✅ akış 1,4 ms/kare |
  | **MCU R5F** (kendi FreeRTOS firmware'imiz) | IMU okuma + AHRS (1 kHz), çalışırken öğrenme (SGD) | ✅ tam yükte sapma ≤ 50 µs; SGD 2,2 ms |
  | A53 (CPU) | IMU okuma + AHRS (C, 100 Hz), kuş bakışı dönüşüm, kroki, A* (C), arayüz | – |

- **Hazır model kullanıldıysa:** Ön-eğitimli ağırlık: TI edgeai-modelzoo `dlv3p_mnv2_cocoseg21` (BSD 3-Clause, Texas Instruments). Ağ tanımı: TI edgeai-tensorlab r11.0 (BSD 3-Clause).

## Sonuçlar

**`test-seti/` sonuçları** (304 kare, `degerlendir.sh`):

| | PC, CPU (ONNX, float) | Kart, TIDL (C7x/MMA, INT8) |
|---|---|---|
| mIoU | 0,835 (zemin IoU 0,947, engel IoU 0,724; piksel doğruluğu 0,954) | **0,8442** (zemin IoU 0,9515, engel IoU 0,7369; piksel doğruluğu 0,9573)¹ |
| FPS / gecikme ort. (ms) | 166,8 / 6,0 (PC işlemcisi, kartla karşılaştırılamaz) | **48,9 FPS** / 20,5 ms (p95 20,7 ms; model 19,9 ms) |

¹ Kartta `olcum/calistir.py --takim wolves` ile ölçüldü (19 Ara 2026, TIDL C7x/MMA, 304 kare). INT8 sonucunun float'tan biraz yüksek çıkması önceki PC öykünmesiyle tutarlı (fr1_floor 82,31 → 83,31).

Geliştirme sırasında kartta yapılan ölçümler (ayrıntı ve yöntem: [`docs/olcumler.md`](docs/olcumler.md)):

**Hızlandırıcı ve yalnız CPU.** Aynı ONNX modeli kartta C7x/MMA'da (TIDL) **19,9 ms/kare**, yalnız ARM çekirdeklerinde **750–820 ms/kare** (~38× hızlanma). INT8 nicemlemenin doğruluk maliyeti küçük (PC öykünmesi, 40'ar kare, float / TIDL mIoU): salon %99,63 / %99,61; NYU %89,63 / %89,57; SUN RGB-D %86,60 / %87,75; fr1_floor %82,31 / %83,31. (Süreler 7 Ara modeliyle ölçüldü; mimari aynı.)

**Genelleme (görülmemiş mekânlar).** Yalnız TUM salonuyla eğitilen model NYU test bölümünde %65,3 mIoU (zemin IoU %41,0) verdi; NYU eklenerek ince ayar yapılınca %88,9 (zemin IoU %80,5); SUN RGB-D de eklenince %90,9 (zemin IoU %84,0). SUN RGB-D doğrulamasında (587 kare) %85,4 → %89,6 (zemin IoU %77,2 → %83,7). Engelin zemin sanılması (robot için tehlikeli hata) NYU'da %29,5 azaldı. Kalan tipik hatalar: koyu halı engel, üstten görülen masa/tezgâh zemin sanılıyor. Modelin hiç görmediği, kameranın 0,61 m'de yere baktığı TUM fr1_floor kaydında (683 kare) TUM fr3'ün yere yakın kayıtları ve "yere yakın bakış" çoğaltmasıyla mIoU %74,4 → %82,4, simülasyon verisiyle %84,4; karar eşiği (engel payı 0,5, son evrişime gömülü) tehlikeli hatayı (engel → zemin) hiçbir sette artırmayacak şekilde seçildi (ayrıntı `docs/olcumler.md`).

**Uçtan uca hat** (kartta; video kaynağı kayıtlı TUM videosu + segmentasyon + eğim + odometri + kroki + A* + MJPEG arayüzü açık):

| Sürüm | Video kaynağı | İşlenen FPS |
|---|---|---|
| İlk sıralı Python sürümü | 17 FPS | 0,3 |
| IMU ve RANSAC vektörel, A* C'de | 17 FPS | ~5,5 |
| Model ve arayüz ayrı iş parçacığında, kroki seyreltildi | 30 FPS | ~20 |
| **Odometri DMPAC-DOF'ta** | 30 FPS | **~30 (kaynak hızı)** |

**Odometri doğruluğu** (TUM pioneer_360, 16,3 m yol, hareket yakalama sistemine göre konum hatası RMSE):

| | Akış süresi | Konum hatası | Yolun %'si |
|---|---|---|---|
| OpenCV Lucas–Kanade (CPU) | 22 ms + köşe arama | 0,95 m | %5,8 |
| **DMPAC-DOF (donanım)** | **1,4 ms** | **0,50 m** | **%3,1** |

**Kuş bakışı mesafe doğruluğu** (TUM kayıtlarında, Kinect derinliğine göre, yalnız ivmeölçerden eğimle; kart IMU'sunda jiroskop da var): 1–2 m'de %2,5–3,2, 4–5 m'de %7,9–9,1 hata.

## Demo videosu

https://youtu.be/Ad2wHOegwPM

Videodaki çalışma: kart üzerinde gerçek zamanlı, ekran kaydı kartın kendi VPU'suyla (H.264) alındı. Girdi, TUM RGB-D
`freiburg2_pioneer_360` kaydı (kamera düzeneği yokken kayıtlı veri; eğim TUM ivmeölçerinden). Bu kayıt test setinde
(fr1_floor) **değil**, başka bir mekân. Ekranda: sol üstte TIDL segmentasyonu (yeşil zemin, kırmızı engel), sol altta
kuş bakışı görünüm, sağda biriken kroki, A* yolu ve yön önerisi. Üst satırda MCU R5F'teki çalışırken öğrenen başlığın
güncelleme sayısı var. Model, DOF, kroki ve öğrenme aynı anda çalışırken 13–14 FPS.

**Açık not:** Şartname, videoda kartın ve düzeneğin canlı kamerayla gerçek bir ortamda gösterilmesini istiyor. Kamera
düzeneğini teslime kadar kuramadığımız için videoda girdi canlı kamera değil, kayıtlı TUM verisi. Videoda kartta gerçek
zamanlı çalışan kısımlar şunlar: model (C7x), DOF, kroki, A* ve R5F. Telefon kamerasıyla canlı çalışma için betik hazır
(`araclar/demo_telefon.sh`). Bu betik yalnızca taklit bir telefon akışıyla denendi, gerçek bir telefonla denenmedi.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. En önemli katkımız şu: **kartın boşta kalan çekirdeğini çalıştırdık.**
T3 Gemstone O1'in Edge AI kurulumunda C7x'ler ve main R5F TI vision_apps'e aittir; **MCU R5F hiç kullanılmaz**
(remoteproc `offline`). Kartın IMU'su da tam bu çekirdeğin SPI hattına (MCU_MCSPI0) bağlıdır. Bu çekirdeğe kendi
FreeRTOS firmware'imizi yazdık. Firmware iki iş yapıyor: IMU'yu gerçek zamanlı okuyor ve modeli **kartta, çalışırken** eğitiyor.

| Çekirdek | Edge AI kurulumunda | KROKİ'de |
|---|---|---|
| C7x #1 + MMA | TIDL | Segmentasyon + **çalışma anında ağırlık alan** öğrenen başlık + geometri denetimi |
| C7x #2 | TIOVX | (vision_apps) |
| main R5F | VPAC/DMPAC sürücüleri | MSC ölçekleme, DOF optik akış |
| **MCU R5F** | **boş** | **Kendi firmware'imiz: 1 kHz IMU + AHRS ve çevrimiçi öğrenici (SGD)** |
| A53 × 4 | Linux | Uygulama, sahte etiket, kroki, A* |

### 1. MCU R5F'te kendi gerçek zamanlı firmware'imiz ([`mcu/r5f_imu/`](mcu/r5f_imu/))

IMU okuma ve AHRS önceden Linux'taydı (100 Hz). Bunu MCU R5F'e taşıdık. Artık **1 kHz**'de, her örnekte Mahony AHRS
çalışıyor ve firmware kendi zamanlamasını ölçüyor. Veriler RPMsg ile Linux'a gidiyor. Linux köprüsü (`imu/r5f_kopru`) aynı UDP
biçimini verdiği için uygulama **hiç değişmeden** çalışıyor. ICM-20948 sürücüsü ve AHRS, Linux sürümüyle aynı kaynak dosyalar.

**Kartta ölçüldü (19 Ara 2026), 1 kHz IMU örneklemesinde zamanlama sapması:**

| Yük | **MCU R5F (bizim firmware)** | Linux, normal öncelik | Linux, SCHED_FIFO |
|---|---|---|---|
| Boşta | **1 µs** | 2,2 ms | – |
| Yapay yük (4 çekirdek + bellek + disk) | **1 µs** (23 760 örnekte >50 µs: 0) | 8,2 ms (%10,8'i >500 µs) | 127 µs |
| **Tüm uygulama** (TIDL + DOF + kroki + A* + VPU kaydı + öğrenme) | **en çok 50 µs** (64 840 örnekte >50 µs: 0, SPI hatası 0) | 11,6 ms (%19,9'u >500 µs) | 692 µs |

Aynı iş, kart tam yükteyken Linux'ta **230 kata kadar** daha düzensiz (11,6 ms'ye karşı 50 µs). R5F'te ise yapay zekâ ne kadar
yüklenirse yüklensin IMU tam zamanında örnekleniyor.

- **Güvenli tasarım:** Firmware yalnızca Linux ile IPC kurar. vision_apps'in belleğine ve diğer çekirdeklere dokunmaz
  (linker haritasında doğrulandı). Pinmux yazmaz ve kalıcı değişiklik yapmaz (`r5f.sh geri`). T3'ün kendi NuttX
  çalışması main R5F'i kullandığı için Edge AI ile birlikte çalışamaz. Bu firmware ikisini aynı anda mümkün kılıyor.
- **Kartta bulduğumuz donanım ayrıntısı:** MCSPI sürücüsü açılışta modülü sıfırlayınca aynı hattaki diğer aygıtların
  (CS0–CS2, basınç sensörü dahil) seçme hatları etkin-yüksek kipe düşüyordu. Bu yüzden o aygıtlar IMU ile aynı anda
  seçiliyor ve MISO'da çakışma oluyordu. `/dev/mem` ile Linux'un yazmaç ayarlarını okuyarak bulduk. Çözümde firmware bu
  kanalları Linux gibi etkin-düşük kuruyor.

### 2. Çalışırken öğrenen model: üç hızlandırıcı birlikte ([`araclar/ogrenen/`](araclar/ogrenen/))

Eğitilmiş bir model donmuştur ve yeni bir mekânda hep aynı hatayı yapar. KROKİ'de model **kartta, çalışırken ve
etiketsiz** olarak bulunduğu yere uyarlanır. Öğretmen geometridir: düz zemin optik akışta 8 parametreli düzlem akışı
modeline uyar, engel uymaz. Döngü her karede kartın dört farklı biriminden geçer:

```
 kamera karesi ──► C7x/MMA: segmentasyon + özellikler ──────────────┐
       │                                ▲                            │
       ▼                                │ yeni ağırlıklar            ▼
 DMPAC-DOF: optik akış ──► A53: düzlem akışı → sahte etiket ──► MCU R5F: SGD (2,2 ms)
                                        (kesin zemin / kesin engel)
```

- **C7x, çalışma anında ağırlık alıyor:** TIDL'de ağırlıklar derlemede sabitlenir. Biz son başlığı sabit Conv yerine
  `Conv_birler(F ⊙ w) + b` olarak yazdık; böylece ağırlıklar **modelin girdisi** oldu. Model her karede R5F'in o ana
  kadar öğrendiği ağırlıkla koşuyor. C7x firmware'ine dokunulmadı, 127/127 düğüm C7x'te.
- **R5F'te öğrenici:** Lojistik kayıp ve SGD kullanıyor. İlk ağırlığa L2 bağı ve izdüşüm (kayma freni) var. Ayrıca kendini
  denetliyor: yeni örneklerde eski ve yeni ağırlığın isabetini ölçüyor. IMU görevinin altında öncelikte çalıştığı için,
  öğrenirken bile 1 kHz IMU'daki en büyük sapma **6 µs**.
- **Doğruluk:** Gerçek R5F'in öğrendiği ağırlıklar, Python başvuru sürümüyle göreli **1,5·10⁻⁸** içinde aynı.

**Kartta uçtan uca ölçüldü** (C7x TIDL + MCU R5F, `test-seti/` 304 kare; hiperparametreler başka bir dizide seçildi):

| | mIoU |
|---|---|
| Öğrenme kapalı (aynı model, w = w0) | 0,8421 |
| **Çalışırken öğrenen (78 R5F güncellemesi)** | **0,8499 (+0,0078)** |

PC benzetimindeki kazanç (+0,0082) kartta da birebir tuttu. PC benzetiminde hiperparametreler pioneer_360'ta seçildi,
sınama fr1_floor'da yapıldı: **fr1_floor mIoU 0,8387 → 0,8433**, test-seti karelerinde 0,8354 → 0,8436. Tehlikeli hata
%3,1 → %3,5. Model zaten iyiyse (pioneer_360, 0,997) değişiklik olmuyor.

**Sınırlar:** Kazanç şimdilik küçük. Tehlikeli hata (engelin zemin sanılması) kartta %3,7'den %5,2'ye çıkıyor, çünkü
öğrenen başlık daha çok kaçırılan zemini geri kazanıyor. Öğrenme açıkken uygulama 27 FPS yerine 16 FPS çalışıyor. Bu yüzden
öğrenme varsayılan olarak kapalı (`--ogren r5f` ile açılır). Jüri değerlendirmesi (`degerlendir.sh`) orijinal modeli
kullanır. Ayrıntılar klasör README'sinde.

Geliştirirken kartta bulduğumuz bir hata da vardı. R5F FreeRTOS'ta FPU yazmaçları yalnızca
`portTASK_USES_FLOATING_POINT()` çağıran görevlerde saklanıyor. IMU görevi araya girince öğrenicinin float hesabı
bozuluyordu ve R5F ile Python arasındaki ağırlık farkı %290'dı. Bu çağrı eklenince fark 1,5·10⁻⁸'e indi.

### 3. Tüm hat kartın özel birimlerinde

Segmentasyon C7x/MMA'da (124/124 düğüm), ölçekleme VPAC-MSC'de, odometri için optik akış DMPAC-DOF'ta (22 ms → 1,4 ms, konum hatası 0,95 → 0,50 m), video çözme/kayıt VPU'da; kart IMU'su MCU R5F'teki firmware'imizle (1 kHz; yedek olarak Linux'ta `imu/imu-udp`, 100 Hz) okunuyor, A* C'de.

### 4. C7x'te modelden bağımsız geometri denetimi ([`araclar/c7x_geometri/`](araclar/c7x_geometri/))

Öğrenen modelin öğretmeni. Ölçülen akış ile beklenen zemin akışı arasındaki farkı (artık) hesaplayan işlemi **bir ONNX grafiği olarak yazıp TIDL ile C7x'e derledik** (yalnız Conv/Mul/Add/Abs; 7/7 düğüm C7x). Gerçek veride (fr1_floor, DOF yerine DIS) artık, modelin hatalı kararlarını doğrularından **AUC 0,68** (sahte zemin) ve **0,74** (sahte engel) ile ayırıyor. Tek karede pikselleri doğrudan çevirmek kazanç getirmedi (mIoU 0,8406 → 0,8410). Aynı sinyal, kareler boyunca birikerek modeli öğreten sahte etiket olarak kullanılınca kazanç verdi (yukarıda).

![Geometri denetimi örneği](docs/gorseller/geo_ornek.jpg)

*Soldan sağa: model "zemin" dediği yer; C7x grafiğinin ürettiği artık; artığı yüksek olduğu için şüpheli bulunan "zemin" hücreleri; gerçekte engel olup zemin sanılan hücreler (duvar dibi).*

## Kullanılan yapay zekâ araçları

Proje fikri, kapsamı ve tasarım kararları takıma aittir. Geliştirmede Claude Code (Anthropic) kullanıldı: kod yazımı, seçenek ve alternatif önerme, kartta ölçüm ve hata ayıklama. Asistanın önerileri takım tarafından değerlendirildi; hangisinin uygulanacağına takım karar verdi. Tüm ölçümler kartta yeniden üretilebilir.

## Takım ve lisans

- **Takım:** wolves
- **Takım Kaptanı:** stkyzn
- **Üyeler:** stkyzn, coghill
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - TI edgeai-tensorlab r11.0 ve edgeai-modelzoo (ağ tanımı, ön-eğitimli ağırlık `dlv3p_mnv2_cocoseg21`) — BSD 3-Clause, Texas Instruments.
  - TI MCU+ SDK 10.01 (FreeRTOS, MCSPI ve IPC sürücüleri, SysConfig; MCU R5F firmware'i) ve T3 Gemstone examples (`ipc_rpmsg_echo_linux` başlangıç projesi, ICM-20948 sürücüsü ve Mahony AHRS — Apache 2.0, T3 Vakfı) — BSD 3-Clause / Apache 2.0.
  - TI edgeai-tidl-tools 11_00_06_00 (derleme) ve kartın Edge AI SDK'sı (onnxruntime-tidl, TIOVX GStreamer eklentileri) — Texas Instruments lisansları.
  - TUM RGB-D veri seti (Sturm vd., IROS 2012) — CC BY 4.0.
  - NYU Depth Dataset V2 (Silberman, Hoiem, Kohli, Fergus, *Indoor Segmentation and Support Inference from RGBD Images*, ECCV 2012). Orijinal sayfada lisans belirtilmemiş, yalnızca bu makaleye atıf isteniyor. Kullanılan kopya: Hugging Face `jagennath-hari/nyuv2` (yükleyenin beyanı: MIT).
  - SUN RGB-D (Song, Lichtenberg, Xiao, *SUN RGB-D: A RGB-D Scene Understanding Benchmark Suite*, CVPR 2015; içerdiği B3DO — Janoch vd., ICCV-W 2011 — ve SUN3D — Xiao, Owens, Torralba, ICCV 2013 — kareleriyle). Sayfada lisans belirtilmemiş, bu makalelere atıf isteniyor. NYU kısmı kullanılmadı (yukarıdaki NYU kopyasıyla çakışmasın).
  - `imu/`: ICM-20948 sürücüsü ve AHRS, T3 Vakfı'nın `examples/imu` örneğinden (Apache 2.0) türetilip takımca UDP çıkışı eklendi; dosya başlıkları korunmuştur.
  - PyTorch, ONNX, ONNX Runtime, OpenCV, NumPy, GStreamer (eğitim ve çalışma ortamı).
