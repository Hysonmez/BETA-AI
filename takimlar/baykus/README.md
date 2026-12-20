# Drone Takibi: DJI Neo tespiti, takibi ve rota tahmini

Yerden bakan bir kamerada küçük bir drone'u (DJI Neo) T3 Gemstone O1'in iki C7x hızlandırıcısında tespit eden, tek
hedef olarak takip eden ve 0,4–0,8 saniye sonraki konumunu tahmin eden uç (edge) uygulaması. İnternet gerekmez.

**Demo videosu:** https://youtu.be/neNx35ItGFg (51 sn tek çekim, gerçek Neo uçuşu, eğitim ve test verisinde olmayan yer; ayrıntı [Demo videosu](#demo-videosu) bölümünde).

![Canlı kip ekran göstergesi](docs/canli.gif)

*Kartın kendi çizdiği gösterge (kartın H.264 yayınından kaydedildi, kurgu yok): Halmstad test videosu (CC0, eğitimde yok) canlı kip
hattından geçirildi. Üç doğrulama kapısı geçildiği için "ONAYLI DRONE"; turuncu çizgi ve halka 0,4 / 0,8 sn sonraki
konum tahmini, alt şeritte canlı ölçülen rota isabeti. Tam boy kare: [docs/canli_ekran.jpg](docs/canli_ekran.jpg).*

| | Özet (aksi yazılmadıkça kartta ölçüldü) |
|---|---|
| Doğruluk | **0,9367 mAP@0,5**; 483 görüntü, 3 kaynak (kendi Neo kaydımız, DUT, Anti-UAV300 test bölümleri); %95 güven aralığı 0,915–0,960 |
| Hız | **31,6 kare/sn**, p95 35 ms (jüri betiği, referans imaj, internetsiz, temiz klon); canlı kipte 24–30 kare/sn |
| Hızlandırıcı | Ağın tamamı iki C7x'te, ana işlemciye düşen katman yok; sınıflandırıcı da C7x'te. Ana işlemciye göre çıkarım ~320 kat hızlı |
| Eğitim | Kendi eğitim döngümüz, niceleme farkında eğitimle (QAT) tamamı 8 bit; kuş/drone sınıflandırıcısı sıfırdan |
| Canlıda | Drone videosunda "onaylı drone" %83,6, drone'suz kuş videolarında %1,6–2,0; 0,4 sn rota isabeti %77,8 |
| Yazılım | Python ve onnxruntime yok: Ada/SPARK (1497 kanıtlı koşul) ve Rust, TIDL-RT'yi doğrudan çağırır; 3 kademeli değerlendirme |

- Test görüntülerinin hiçbiri eğitim bölümlerinden alınmadı. Resmi bölmeler arasındaki 12 yakın kopya çıkarılınca
  sonuç 0,9369 (Sonuçlar). Ölçtüğümüz zayıf yanlar tek yerde: [Sınırlar ve bilinen eksikler](#sınırlar-ve-bilinen-eksikler).
- Programlar `libvx_tidl_rt.so`'yu çalışma anında açıp `TIDLRT_create` / `TIDLRT_invoke` çağırır
  (`src/spark/uygulama/src/tidl_rt.adb`, `src/rust/calistir/src/cikarim/tidl.rs`); tespit ve sınıflandırıcı aynı
  süreçte iki TIDL-RT oturumudur.
- Denenen, ölçülen ve bırakılan yollar tarihleriyle: [docs/GELISTIRME_YOLU.md](docs/GELISTIRME_YOLU.md).

## Problem ve kullanım senaryosu

Küçük drone'lar (250 g altı, ör. DJI Neo) 20–30 m uzaklıkta görüntüde birkaç on piksel kaplar; kuş, uçak, lamba
gibi nesnelerle kolayca karışır. Amaç, sabit ya da elde tutulan bir kameradan drone'u gerçek zamanlı bulmak, kilitli
takip etmek ve kısa vadeli rotasını tahmin etmektir (ör. bir kameranın drone'u kadrajda tutması, bir alanın
izlenmesi).

Neden uçta: görüntü buluta gönderilseydi gidiş-dönüş gecikmesi (yüzlerce ms) 0,4 saniyelik rota tahminini
anlamsız kılardı; sahada internet çoğu zaman yoktur; kamera görüntüsü cihazdan çıkmadığı için gizlilik korunur.
Telefon kamerasının kendi gecikmesi (görüntü oluşumundan bilgisayarda çözülmesine) ~175 ms ölçüldü; kart kare başına
buna ~40 ms ekler (kart içi uçtan uca, 41 ms ortalama). Kart dahil toplam ayrıca ölçülmedi.

## Donanım düzeneği

- T3 Gemstone O1 (TI AM67A: 4× Cortex-A53, 2× C7x/MMA, 4 GB), USB-C ile güç.
- Kamera: DJI Osmo Pocket 4, USB-C (UVC web kamerası kipi), 1920×1080 MJPEG 30 kare/sn. Alternatif: Android
  telefon, USB üzerinden 1280×720 H.264 (kendi yazdığımız kamera uygulaması, `src/android/`), kartın Wave5 donanım
  çözücüsü. Telefon akışı 1280×720 olmalı: 1920×1080'de kartın çözücü + ölçekleyici hattı bozuk kare veriyor.
- İsteğe bağlı: canlı görüntünün bir bilgisayara H.264 yayını (kartın Wave5 donanım kodlayıcısı, USB ağı).

![Düzenek, sahada](docs/duzenek_foto.jpg)

*Demo çekimindeki düzenek (20.12.2026, açık alan): kart, karta USB ile bağlı Android telefon (Oppo, tespit kamerası),
kartın güç ve yayın bağlantısı için MacBook, solda DJI Neo. Kare, demo videosunun kendisinden alındı.*

![Düzenek şeması](docs/duzenek.jpg)

## Mimari

Canlı kip hattı, telefon kaynağıyla (`src/spark/uygulama/src/canli.adb`, `canli_hat.adb`):

```mermaid
flowchart TB
  subgraph G["Görüntü girişi"]
    direction LR
    T["Telefon kamerası<br/>H.264, USB"] --> D["Wave5 çözücü<br/>(donanım)"] --> O["Ölçekleyici<br/>(donanım)"]
  end
  subgraph C["Tespit"]
    direction LR
    P["Ön işleme<br/>(A53)"] --> M["YOLOX-s-lite 8 bit<br/>(iki C7x)"] --> N["Sigmoid, kutu çözme,<br/>NMS (A53)"]
  end
  subgraph K["Takip ve doğrulama"]
    direction LR
    I["Süzgeçler, izleyici,<br/>Kalman rota (A53)"] --> S["Sınıflandırıcı<br/>(C7x)"] --> V["3 doğrulama kapısı<br/>(A53)"]
  end
  subgraph Y["Çıkış"]
    direction LR
    H["Gösterge çizimi<br/>(A53)"] --> E["Wave5 kodlayıcı<br/>(donanım)"] --> U["UDP yayın<br/>bilgisayara"]
  end
  G --> C --> K --> Y
```

- İki model aynı süreçten doğrudan TIDL-RT ile çağrılır. Canlı kipte sınıflandırıcı yalnız kilitli hedefe uygulanır.
- Jüri değerlendirmesi "Tespit" satırını kullanır: JPEG çözme (A53) → ön işleme → tespit → çözme ve NMS →
  sınıflandırıcı (skoru ≥ 0,3 olan her aday). İzleyici, kapılar ve rota yalnız canlı kiptedir.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek paket gerekmez. bin/ altındaki programlar kartta derlenmiş tek dosyalardır (Rust ve Ada/SPARK);
# Python bağımlılığı yoktur. Hızlandırıcı kütüphanesi (libvx_tidl_rt) Edge AI paketiyle gelir.
# Yalnız canlı kamera kipi için: sudo apt install libturbojpeg kernel-module-uvcvideo

# Uygulamayı çalıştırma (canlı kamera: tespit + takip + rota, istenirse bilgisayara yayın)
sudo ./bin/drone_ada canli --artifacts model/artifacts --ikinci model/siniflayici --kaynak pocket --cihaz /dev/video2 --yayin 192.168.7.1:5000

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim baykus
```

`degerlendir.sh` üç kademelidir; ilk geçerli sonuç kazanır, hangisinin çalıştığı `sonuc.json` →
`ek_metrikler.kademe` alanına yazılır:

1. `bin/drone_ada` (Ada/SPARK) + TIDL hızlandırıcı, değerlendirme modeli (`model/artifacts`) + ikinci aşama
   sınıflandırıcı (`model/siniflayici`) — asıl yol.
2. `bin/drone` (Rust) + TIDL hızlandırıcı, aynı iki model — Ada programı çalışmazsa.
3. `bin/drone` (Rust) + yalnız ana işlemci (`model/yedek_cpu.onnx`, saf Rust ONNX çalıştırıcısı) — hızlandırıcı
   hiç çalışmazsa. Değerlendirme modeli ana işlemcide süre sınırına sığmadığı için bu kademe küçük yedek modeli
   (YOLOX-nano-lite) kullanır, sınıflandırıcısızdır. Kademe 1 takılırsa (süre sınırı) hızlandırıcıya ikinci kez
   gidilmez.

Sınıflandırıcıyı kapatmak için: `DRONE_IKINCI=yok sudo ./degerlendir.sh` (sonuçlar aşağıda, ikisi de ölçüldü).

## Model

- **Mimari:** iki aşama.
  - **Tespit modeli (değerlendirme ve canlı kip):** YOLOX-s-lite, 8,9 M parametre, "lite" ayarlar (ReLU, 3×3/2
    evrişim kökü, SPP'de yalnız 3×3 maxpool), tek sınıf `drone`, giriş 640×640 (letterbox, BGR, 0–255, uint8).
    Niceleme farkında eğitimle (QAT) tamamı 8 bit; hızlandırıcıda ~40 kare/sn.
  - **İkinci aşama sınıflandırıcı (drone / kuş / diğer):** tespit skoru ≥ 0,3 olan her adayın çevresi kare
    kırpılır (kenar = 2,5 × kutunun uzun kenarı, en az 24 px), 48×48'e indirilir, küçük bir CNN'e (yalnız 3×3
    evrişim + BN + ReLU + maxpool, ~7,6 M çarp-topla) verilir; yeni skor = tespit skoru × p(drone). Amaç kuşu
    drone sanmayı azaltmak. Hızlandırıcıda (C7x, 16 bit) ikinci bir TIDL oturumu olarak çalışır.
  - **Ana işlemci yedeği (kademe 3):** YOLOX-nano-lite, 0,9 M parametre, aynı veri ve tarif.
- **Model biçimi:** ONNX (uint8 giriş, 9 ayrı çıkış, sigmoid'siz) → TIDL derlenmiş dosyalar.
- **Model dosyaları:** `model/artifacts/` + `model/model.onnx` (tespit, kademe 1–2 ve canlı kip),
  `model/siniflayici/` (ikinci aşama, kademe 1–2), `model/yedek_cpu.onnx` (nano, float giriş, kademe 3).
- **Görev türü:** nesne tespiti (+ uygulamada tek hedef takibi ve rota tahmini).
- **Başarım metriği ve gerekçesi:** mAP@0.5 (COCO 101 noktalı ortalama kesinlik, IoU ≥ 0,5). Hedef küçük ve
  kutu sınırları birkaç piksel oynayabildiği için katı IoU eşikleri (0,75 ve üstü) etiket gürültüsünü ölçer;
  0,5 eşiği "drone'u doğru yerde buldu mu" sorusunu doğrudan yanıtlar. Güven eşiğinden bağımsızdır, yanlış alarm
  ve kaçırma dengesini birlikte ölçer. Takip ve rota tahmini doğrudan bu tespitlerin üzerine kurulur.
- **Eğitim verisi:** (hepsi COCO kutularına çevrildi, tek sınıf)
  - DUT Anti-UAV tespit seti (Apache-2.0), eğitim bölümünün yalnız 1920×1080 ve 1280×720 kareleri (5027);
    internetten toplanmış, filigranlı standart dışı kareler çıkarıldı.
  - Halmstad Drone Detection Dataset (CC0), görünür kamera videolarından kareler (5977); açıklama tablosunda
    internet kaynağı (YouTube vb.) gösterilen 49 video çıkarıldı.
  - Anti-UAV300 RGB (MIT), eğitim dizilerinin yarısı (7486 kare, uzak ve küçük drone için).
  - Kendi kaydımız: DJI Neo kapalı alan uçuşları (488 kare, hareketle doğrulanmış otomatik etiket + elle
    denetim), Neo kesitlerinin drone'suz arka planlara yapıştırıldığı 1864 kare (arka planlar: Amazon AOT,
    CDLA-Permissive-1.0, ve kendi kaydımız), kendi drone'suz ofis kareleri (yanlış alarm için negatif örnek).
- **Test verisi:** `test-seti/` 483 görüntü, YOLO biçimi. Hiçbiri eğitim bölümlerinden alınmadı; ağırlık seçiminde
  yalnız bir kez, iki QAT turu arasında kullanıldı (aşağıdaki açıklık notu; yakın kopya denetimi "Sınırlar"da):
  83 kare kendi Neo kaydımız (eğitimde kullanılmayan ayrı bir kayıt), 200 kare DUT Anti-UAV **test** bölümü
  (yalnız 1080p/720p), 200 kare Anti-UAV300 **test** dizileri (91 dizi, eşit aralıklı; 17'sinde drone görünmüyor).
  Seçim belirlenimcidir (`training/test_seti_olustur.py`); her karenin kaynağı ve lisansı `docs/test_seti_kaynaklari.csv`.
- **Eğitim süreci:** Mac (Apple Silicon, PyTorch MPS), kendi eğitim döngümüz (`training/egitim/egit.py`,
  `training/egitim_tarifi.sh [s|nano]`). COCO ön eğitimli YOLOX ağırlıklarından (Megvii, Apache-2.0) DUT + Halmstad
  ile 40 tur, ardından tüm veriyle 15 tur ince ayar (lr 0,004, son 3 tur mozaiksiz). Süre: nano ~3,5 sa, s ~7,5 sa.
  Model seçimi FRED/DUT/Halmstad doğrulama bölümleriyle.
  Önce her veri seti ayrı eğitilip çapraz denendi; birleşimler ve negatif örnek etkisi ayrı deneylerle ölçüldü.
  - **Niceleme farkında eğitim (QAT, `training/egitim/qat.py`):** eğitilmiş s-lite'tan PyTorch FX QAT
    (ağırlık int8 simetrik, aktivasyon uint8), aynı veriyle önce 6 tur (lr 0,0005), sonra 12 tur (lr 0,0003);
    son turun ağırlıkları kullanıldı. Dışa aktarma QDQ (QuantizeLinear/DequantizeLinear) ONNX. Mac'te tur
    başına ~30 dk.
    Açıklık notu: son tur (12) ile doğrulamada en iyi tur (1) bu test setinde de karşılaştırıldı (0,9392 / 0,9338);
    yani bu tek seçimde test seti kullanıldı. İki seçenek arasındaki fark 0,005'tir.
  - **Sınıflandırıcı (`training/egitim/siniflayici.py`, veri `training/araclar/siniflayici_veri.py`):** aynı
    eğitim verisinden drone kırpmaları (6988), Halmstad kuş (1730) ve diğer (1776) kırpmaları, tespit modelinin
    eğitim/negatif karelerdeki yanlış alarm kırpmaları (328); 40 tur. Doğrulamada (Halmstad kuşları) kuşların %94'ünü
    eler, drone'ların %95,5'ini korur; kendi kuş videolarımızda daha zayıftır (Sınırlar). Kendi kuş videolarımız ve test setleri eğitime girmedi.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00 (GitHub Actions, x86; `training/tidl-derleme/`),
  `accuracy_level=0`, `inference_mode=2` (düşük gecikme) ile iki C7x birlikte:
  - s-lite (QAT): önceden nicelenmiş model (`prequantized_model=1`), tamamı 8 bit,
    `advanced_options:quantization_scale_type=4` (asimetrik, 2'nin kuvveti olmayan ölçek). Varsayılan ölçek tipiyle
    QAT modeli 0,878–0,890 veriyordu. QAT'tan önce: düz 8 bit 0,880; elle seçilmiş karma hassasiyet (giriş katmanları ve
    tespit başlığı 16 bit) 0,935 ama 20,4 kare/sn. QAT aynı doğruluğu iki kat hızda verir (sınıflandırıcısız).
  - Sınıflandırıcı: 16 bit, tek C7x.
  - nano: 16 bit, 48 kalibrasyon karesi (8 bitte mAP 0,967 → 0,890 ölçüldü).
  - Giriş uint8: ONNX'e girişte Cast eklenir, TIDL onu içeride eritir; kartta giriş arabelleği 4 kat küçülür
    (nano 34,5 → 40,9 kare/sn, doğruluk aynı). Ada programı ön işlemede doğrudan bayt yazar
    (s-lite 35,3 → 40,0 kare/sn). Sigmoid çıkışta bırakılınca kalibrasyon takıldığı için sigmoid modelden çıkarılıp ana işlemcide uygulanır. TI'ın sapma kalibrasyonu (`accuracy_level=1`) mAP'i düşürdüğü için kapalı.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - C7x/MMA (iki çekirdek): tespit ağının tamamı (uint8→float dönüşümü dahil), tek TIDL alt grafiği (CPU'ya düşen
    katman yok); sınıflandırıcı ağı da C7x'te.
  - Ana işlemci (A53): JPEG çözme, letterbox ön işleme (4 çekirdeğe bölünmüş), sigmoid + kutu çözme + NMS,
    sınıflandırıcı için kırpma ve softmax, takip (Kalman), rota tahmini, çizim. Canlı kipte H.264 çözme/kodlama Wave5 donanım biriminde.
  - Ön işleme, çözme + NMS, mAP, Kalman, izleyici, canlı kipin piksel döngüleri ve doğrulama kuralı SPARK ile
    biçimsel olarak doğrulanmıştır (gnatprove: 1497/1497 doğrulama koşulu; çalışma anı denetimi: taşma, dizi sınırı,
    sıfıra bölme yok) ve Rust sürümüyle bit bit aynı sonucu verir.
- **Hazır model kullanıldıysa:** YOLOX-s ve YOLOX-nano COCO ön eğitimli ağırlıklar (Megvii YOLOX, Apache-2.0) yalnız
  başlangıç noktası olarak; model bu yarışma için eğitildi. Sınıflandırıcı sıfırdan eğitildi.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde, kartta (T3 Gemstone OS Minimal v2026.1 + Edge AI 11.0, internetsiz,
repo temiz kopyadan; kademe 1, Ada/SPARK + iki C7x + sınıflandırıcı, 20.12.2026):

| | Değer |
|---|---|
| mAP@0.5 | 0,9367 |
| FPS | 31,6 |
| Gecikme ortalama / p95 (ms) | 31,7 / 35,0 (ön işleme 5,2 + çıkarım 19,9 + çözme, NMS ve sınıflandırıcı 6,5) |
| Toplam çalışma süresi | 166,4 sn (483 görüntü, JPEG çözme dahil) |

30.11–20.12 arasındaki bütün provalar kademe 1 ve 0,9367 verdi (kartta başka iş yokken 31,4–31,7 kare/sn); sonuç belirlenimcidir.

Kaynak bazında (aynı program ve model, kademe 1, 07.12.2026). Test seti dosya adı önekine göre (`neo_`, `dut_`,
`antiuav_`) üç alt klasöre bölünüp her biri `TEST_SETI=<alt klasör> ./degerlendir.sh` ile ölçüldü:

| Kaynak | Görüntü | mAP@0.5 | FPS |
|---|---|---|---|
| Kendi Neo kaydımız (eğitimde yok) | 83 | 0,9682 | 30,7 |
| DUT Anti-UAV test bölümü | 200 | 0,9055 | 32,5 |
| Anti-UAV300 test dizileri | 200 | 0,9590 | 31,5 |

En düşük sonuç DUT'ta; bu bölüm Neo dışında birçok drone türü ve boyutu içerir. Hedef drone (Neo) üzerinde sonuç
0,968'dir.

**Güven aralığı ve sızıntı denetimi** (20.12.2026). Görüntü düzeyinde bootstrap (10 000 yeniden örnekleme, kartta
hızlandırıcının görüntü başına tahminleri; `training/araclar/guven_araligi.py`). Tahminler aynı model ve
sınıflandırıcıyla Rust programından alındı (kademe 2, mAP 0,9383); Ada sonucu 0,9367 bu aralığın içindedir.

| Küme | Görüntü | mAP@0.5 | %95 güven aralığı |
|---|---|---|---|
| Tüm test seti | 483 | 0,9383 | 0,915 – 0,960 |
| Kendi Neo kaydımız | 83 | 0,9672 | 0,923 – 1,000 |
| DUT test bölümü | 200 | 0,9055 | 0,862 – 0,947 |
| Anti-UAV300 test dizileri | 200 | 0,9637 | 0,933 – 0,986 |

Test kareleri eğitim karelerinin tamamıyla (21 099) karşılaştırıldı (`training/araclar/sizinti_denetimi.py`: algısal
özet, sonra 64×64 piksel farkı ve kutu örtüşmesi). 483 karenin 12'si bir eğitim karesinin yakın kopyası çıktı (DUT 6,
Anti-UAV300 6); biri birebir aynı. Bunlar veri setlerinin resmi eğitim ve test bölümleri arasındadır (DUT'ta aynı
videodan komşu kareler). Bu 12 kare çıkarılınca mAP 0,9383 → 0,9369 (DUT 0,9055 → 0,9013); kopyalar sonucu
şişirmiyor. Test seti jürinin aynı sonucu alabilmesi için değiştirilmedi.

Model ve derleme seçenekleri (aynı test seti, kartta, iki C7x):

| Model / derleme | mAP@0.5 | FPS |
|---|---|---|
| **s-lite QAT 8 bit + sınıflandırıcı (değerlendirme, Ada)** | **0,9367** | 31,6 |
| s-lite QAT 8 bit + sınıflandırıcı (Rust, kademe 2) | 0,9383 | 32,5 |
| s-lite QAT 8 bit, sınıflandırıcısız (`DRONE_IKINCI=yok`) | 0,9392 | 40,0 |
| s-lite QAT, doğrulamada en iyi tur (1) | 0,9338 | 35,0 * |
| s-lite karma hassasiyet (önceki sürümümüz, 16 bit karma) | 0,9349 | 20,4 |
| s-lite tamamı 8 bit, QAT'sız | 0,8801 | 30,6 |
| s-lite 8 bit + kanal başına niceleme ve kırpma (`accuracy_level=9`) | 0,9001 | 35,1 |
| nano 16 bit, uint8 giriş | 0,9096 | 40,9 |
| nano 16 bit, float giriş | 0,9096 | 34,5 |
| nano 8 bit + karma (giriş ve başlık 16 bit) | 0,8984 | 38,5 |
| s-lite / nano, kayan nokta, ana işlemci (aynı kod, tract) | 0,9189 / 0,9173 | 5,0 / 7,8 (Mac) |

\* Ada programının bayt girişli ön işlemesinden önce ölçüldü (aynı düzeltme ~+5 kare/sn getirdi).
Ada ile Rust arasındaki küçük mAP farkı (0,9367 / 0,9383) büyük olasılıkla iki programın JPEG çözücülerinin
farkından gelir (GID / image); ayrıca doğrulanmadı.

Not: kayan noktada s-lite ve nano neredeyse aynıdır (0,919 / 0,917). 8 bit s-lite'ın 0,939'u bunun üstündedir,
çünkü 0,919 QAT öncesi ağırlıktır: QAT, aynı veriyle 18 tur ek eğitimdir. Tur seçimi test setinde yapıldı ama iki
aday tur arasındaki fark (0,005) güven aralığının (±0,02) içindedir. Sonuç belirlenimcidir (aynı dosyalar her
çalıştırmada aynı sayıyı verir).

Hızlandırıcı ve ana işlemci (nano, aynı test seti, kartta):

| Çalıştığı yer | mAP@0.5 | FPS |
|---|---|---|
| Yalnız ana işlemci (A53, kayan nokta, kademe 3) | 0,9173 | 0,6 |
| Tek C7x, 16 bit, float giriş | 0,910 | 28,9 |
| İki C7x, 16 bit, float giriş | 0,9096 | 34,5 |
| İki C7x, 16 bit, uint8 giriş | 0,9096 | 40,9 |

Hızlandırıcı ana işlemciye göre (nano, kartta yalnız CPU 0,6 kare/sn) ~70 kat hızlı. Kademe 3, 483 görüntüyü
866–990 sn'de bitirir (üç ölçüm).

Teslim modeli (s-lite) için aynı karşılaştırma, aynı Rust programı, kartta (20.12.2026; ana işlemci ilk 60 görüntüde,
süre sınırına sığmadığı için):

| Çalıştığı yer | Görüntü başına çıkarım | Uçtan uca kare/sn |
|---|---|---|
| Yalnız ana işlemci (4× A53, kayan nokta, tract) | 6772 ms | 0,1 |
| İki C7x, 8 bit (QAT) + C7x'te sınıflandırıcı | 21,3 ms | 31,0 |

Çıkarımda ~320 kat. Değerlendirme modelinin kademe 3'te kullanılamamasının nedeni budur (483 görüntü ~55 dk).

**Güç, sıcaklık, dayanıklılık** (kartta, fanlı soğutucu takılı; 26.11–01.12.2026):

- Güç (USB-C ölçerle): boşta ~4,2 W, tam yükte (iki C7x + 4 çekirdek dolu) ~5 W. Kartta akım sensörü yoktur.
- Sıcaklık: kutu içinde tam yükte en çok 48 °C (oda ~22 °C), video kodlama da eklenince 49 °C. Canlı kipte
  12 dakikada en çok 52 °C, telefon bağlıyken 55 °C.
- Dayanıklılık (o günkü nano modelle): powerbank'ta art arda 54 değerlendirme (27 Ada + 27 Rust) hatasız, mAP her
  turda aynı, bellek sabit. Tam şarjlı 10.000 mAh powerbank kartı 3 sa 27 dk açık tuttu (~3 sa 20 dk'sı en ağır yükte, 95 tur hatasız).
  Açık kartın fişi çekildiğinde dosya sistemi ve sonuç bozulmadı.

**Neden sınıflandırıcı:** test setinde mAP'i 0,0025 düşürür ve hızı 40'tan 32 kare/sn'ye indirir (hâlâ gerçek
zamanlı). Karşılığında kuşu drone sanmayı dörtte bir ile üçte bir arasında azaltır. Yanlış alarm (drone'suz kendi kuş videolarımız,
eğitimde kullanılmadı, 955 kare, her 5. kare; kartta; en az bir tespiti eşiğin üstünde olan
kare oranı):

| Model | güven ≥ 0,3 | güven ≥ 0,5 |
|---|---|---|
| **s-lite QAT + sınıflandırıcı (değerlendirme)** | **%14,0** | **%6,4** |
| s-lite QAT, sınıflandırıcısız | %19,0 | %10,1 |
| s-lite karma hassasiyet (önceki sürümümüz, 16 bit karma) | %25,0 | %12,9 |
| nano | %39,8 | %23,7 |

Test seti drone görüntülerinden oluştuğu için mAP sınıflandırıcının yararını değil, yalnız maliyetini gösterir;
gerçek kullanımda (açık gökyüzü, kuşlar) asıl sorun yanlış alarmdır.

### Canlı kip: doğrulama katmanları

Canlı kip her karede tespitten sonra şunu yapar: yasaklı bölge süzgeci → çift eşikli izleyici (kilit) → kıpırdamazlık
süzgeci → **doğrulama katmanları**. Kilitli hedef üç kapıdan da geçerse ekranda yeşil "ONAYLI DRONE" olur, geçemezse
sarı "ADAY" olur ve takıldığı kapı yazılır:

1. **Görünüm:** sınıflandırıcının son 15 karedeki p(drone) ortalaması ≥ 0,3.
2. **Süreklilik:** iz en az 0,5 sn yaşında ve son 0,5 sn'nin ≥ %70'inde görüldü.
3. **Yörünge (kanat çırpma):** kutunun ln(en/boy) değeri kareden kareye ortalama ≤ 0,08 oynuyor (son 30 kare).
   Kuşun kanat çırpması silüeti sürekli değiştirir, drone gövdesi daha sabittir.

Kural SPARK ile kanıtlıdır (`src/spark/src/drone_spark-dogrulama`). Eşikler, jüri testinde olmayan ayar verisinde
seçildi: Halmstad doğrulama videoları (10 kuş, 23 drone) ve Anti-UAV300 doğrulama dizileri (26 oturum, 3900 kare).
Açıklık notu: yörünge eşiği önce yalnız Halmstad'da 0,06 seçilmişti. Anti-UAV300 test dizilerinden kliplerle yapılan
bir denemede başka kamerada gerçek drone'u reddettiği görüldü. Ayar, Anti-UAV **doğrulama** dizileri eklenerek yeniden
yapıldı ve 0,08 oldu (kural: kuş onayı ≤ %2 iken drone onayı en yüksek).

Kartta, teslim programı ve 0,08 eşiğiyle, videolar dosyadan canlı kip hattına verilerek (20.12.2026):

| Video (eğitimde yok) | Kare | Kilitli | Onaylı drone |
|---|---|---|---|
| Kendi kuş videomuz 1 (drone yok) | 4142 | %22,3 | %2,0 |
| Kendi kuş videomuz 2 (drone yok) | 629 | %20,7 | %1,6 |
| Halmstad uzun test videosu (drone) | 7115 | %96,2 | %83,6 |

Kuşta kilit kurulur ama onay nadirdir; drone'da kilit ve onay birlikte yüksektir. Saniyede 30 kare (video hızı),
kart içi uçtan uca gecikme ortalama 41 ms, p95 50 ms.

Canlı kip: kameranın kendi gecikmesi ~175 ms (telefon) / ~205 ms (Pocket 4), kart doğrudan bilgisayara bağlı
kameradan ölçüldü. Aynı Halmstad videosunda 0,4 saniyelik rota tahmininin isabeti %77,8 (yerinde kalır %45,5),
0,8 saniyede %37,1 (eski nano modelle %81,1 / %47,8). Kartta ekran
göstergesi dahil 640×360 akışta ~27–30 kare/sn, 1280×720 akışta ~24–28 kare/sn (`--bicim nv12 --nv12-hud 1`: gösterge
doğrudan NV12 kareye çizilir, tam kare RGB'ye çevrilmez; bu olmadan ~18–21 kare/sn). Canlı kipte sınıflandırıcı yalnız doğrulama katmanı 1 (görünüm) için
kullanılır (`--ikinci model/siniflayici`; verilmezse o kapı kapalı, `--dogrulama yok` hepsini kapatır). Takip, uzun
süre kıpırdamayan düşük skorlu nesneleri (lamba, çivi) 30 saniyeliğine yasaklar.

**Ekran göstergesi (HUD):** `--yayin` ile gönderilen görüntüye kartta çizilir (dış kütüphane yok; yazı tipi
`src/spark/uygulama/src/hud_yazi.ads` içine gömülü). Üst şeritte durum rozeti (ARIYOR / KİLİTLİ / DOĞRULANIYOR /
ONAYLI DRONE), kare hızı, TIDL süresi, işlemci sıcaklığı ve saat; ekranda nişangâh, kilitli hedefe köşe parantezi,
son 1 saniyelik iz ve 0,4 / 0,8 saniyelik rota tahmini; sol altta hedef paneli (güven, kilit süresi, boyut, açısal hız,
nişangâha göre konum, üç doğrulama kapısının durumu); alt şeritte canlı ölçülen 0,4 sn rota isabeti ve kare numarası.
Seçenekler: `--hud yok` (sade çizim), `--bit-hizi 6000000` (yayın bit hızı, varsayılan 2,5 Mbps), `--kaynak-adi`,
`--yatay-aci` (derece; açısal değerler için kameranın yatay görüş açısı). Verilmezse görüş açısı üretici verisinden
hesaplanır, ölçülmedi: telefon (Xiaomi 14T Pro ana kamera, 23 mm eşdeğer, 16:9) 74°, Pocket 4 (20 mm eşdeğer) 84°.
Telefonda yakınlaştırma z kullanılırsa `--yatay-aci` = 2·atan(tan(37°) / z) verilmelidir (ör. z = 2 → 41°).

## Geliştirme yolu

Kararlar ve dayandıkları ölçümler; bırakılan yollar da kayıtlıdır:

- **Veri:** veri setleri önce ayrı ayrı eğitildi; her model yalnız kendi kamerasında çalıştı. Görülmemiş kamerada
  (Anti-UAV300) en iyi birleşim DUT + Halmstad oldu (0,699). FRED eklenince 0,399'a düştü ve çıkarıldı.
- **Negatif örnek:** kuş ve uçak negatifleri yanlış alarmı neredeyse sıfırladı ama görülmemiş kamerada sonucu da
  düşürdü (0,699 → 0,577), reddedildi. Kendi Neo kayıtlarımız Neo sonucunu 0,467'den 0,957'ye çıkardı.
- **Niceleme:** QAT ilk denemede kartta 0,890'da kaldı. İki neden bulundu (koddaki ortak ölçek hatası, TIDL ölçek
  tipi); düzeltilince karma hassasiyetin doğruluğu 1,7 kat hızda geldi (bayt girişli ön işlemeyle 2 kat).
- **Kuş:** yalnız eğitimle çözülemedi. Sınıflandırıcı ve canlıda üç kapı eklendi; asıl ayırıcı kanat kapısı çıktı.
- **Bırakılanlar:** m-lite, otomatik karma hassasiyet, test anında ayna, çok kollu rota, 120 kare/sn kamera,
  kanat kapısına kutu boyuna göre pay (kartta kuş yanlış onayını %2,0'dan %3,9'a çıkardı, drone onayı %83,6 → %83,8).

Tarih, ölçü ve kararlarıyla tam günlük: [docs/GELISTIRME_YOLU.md](docs/GELISTIRME_YOLU.md).

## Sınırlar ve bilinen eksikler

- **Karışık drone türleri:** en düşük sonuç DUT'ta (0,9055). Kaçanlar ağaç ya da bina önündeki küçük
  drone'lardır (1920 px karede 30–50 px, model girişinde 10–17 px).
- **Neo test kaydı** eğitim kayıtlarıyla aynı kapalı ortamda çekildi (aynı oda, ışık, kamera); 0,968 bu yüzden
  iyimserdir. Açık havada Neo ile etiketli ölçümümüz yok.
- **Uzak mesafe:** Pocket 4, 1080p, yakınlaştırmasız: Neo 20 m'de ~8 px, 30 m'de ~5 px kalır (hesap). 20–30 m için
  yakınlaştırma gerekir.
- **Kuş:** drone'suz kuş videolarımızda karelerin %14,0'ında hâlâ tespit var. Sınıflandırıcı kendi kuşlarımıza
  çoğunlukla "drone" der (kilitlenen kuşlarda p(drone) ortancası 0,89): tek karede skoru çarparak alarmı azaltır ama
  görünüm kapısı kuşu elemez. Kuşu asıl eleyen süreklilik ve kanat kapılarıdır; canlıda kuş videolarında onay %1,6–2,0.
- **Kapılar başka kamerada ve küçük hedefte:** ayar verisindeki Anti-UAV300 doğrulama dizilerinde drone onayı
  %79,4; ayarda kullanılmayan Anti-UAV300 test kliplerinde (10 klip, 1500 kare) kartta takip %61,8, onay %29,9.
  Kutu çok küçükse (model girişinde ~17×11 px) kanat kapısı gerçek drone'u "ADAY"da bırakabilir: ekrandan çekilen
  bir denemede 900 karenin 192'si onaylı, 535'i aday kaldı. Eşiğe kutu boyuna göre pay denendi; kartta kuş yanlış
  onayını artırdığı için bırakıldı (Geliştirme yolu).
- **Canlı kip:** 1280×720'de ortalama 24,4 kare/sn; darboğaz ana işlemci (%83 dolu). Telefon 120 kare/sn verince
  kare hızı artmadı. Telefon 1080p akışındaki bozuk karenin kök nedeni araştırılmadı.
- **Tek hedef, sabit kamera varsayımı:** izleyici tek hedef tutar, kamera hareketi telafi edilmez. Canlı kip
  görüntünün %15'inden büyük kutuları atar; çok yakın drone kilitlenmez.
- **Rota:** 0,4 sn ufukta isabet %77,8, 0,8 sn'de %37,1 (Halmstad videosu, teslim modeli). Eski nano model aynı
  videoda %81,1 veriyordu; farkın nedeni doğrulanmadı. Açısal değerler ölçülmemiş görüş açısına dayanır.
- **Test seti:** eğitilmiş ağırlıklar doğrulama setleriyle seçildi (istisna: QAT turu). Derleme seçenekleri ise
  yukarıdaki tabloda görüldüğü gibi aynı test setinde karşılaştırıldı. Resmi bölmeler arasında 12 yakın kopya kare
  var (yukarıda; çıkarılınca −0,0014). Sabit kameralı Anti-UAV300'de test dizileri eğitim dizileriyle aynı arka planı
  paylaşabilir.
- **Çalıştırma:** telefon akarken canlı program SIGKILL ile öldürülürse H.264 çözücü kilitlenir, kart güç döngüsü
  ister. Minimal v2026.3 imajında C7x çekirdekleri kalkmadı; referans v2026.1'de sorun yok.

## Demo videosu

**https://youtu.be/neNx35ItGFg** (liste dışı, 51 saniye, 20.12.2026)

- **Kurgusuz tek çekim:** kesme, montaj, hızlandırma yok; ekranın sağ üstündeki kart saati 14:52:52'den 14:53:42'ye
  kesintisiz akar. Görüntüye yalnız Türkçe açıklama altyazısı eklendi, ses kaldırıldı.
- **Düzenek:** kart, karta USB ile doğrudan bağlı Android telefon (Oppo, tespit kamerası, 1280×720 H.264), karta güç
  veren ve kartın gönderdiği H.264 yayını gösteren MacBook. Tespit, takip, 3 doğrulama kapısı, rota tahmini ve ekran
  göstergesi kartta (`araclar/saha.sh demo`). Çekim, düzeneği ve MacBook ekranını bir başka telefonla dışarıdan alır.
- **Yer:** açık alan; bu yer ve bu uçuş eğitim, doğrulama ve test verisinde yok.
- **Videoda görülenler:** DJI Neo kalkar, KİLİTLİ · DOĞRULANIYOR (sarı), ardından KİLİTLİ · ONAYLI DRONE (yeşil),
  turuncu rota tahmini (0,4 ve 0,8 sn). Göstergede 23–27 kare/sn, TIDL 21–23 ms, kart 37–39 °C. Hedef görüntüde
  yaklaşık 20 piksel; 41–45. saniyelerde kısa kopmalar olur, takip hedefi yeniden yakalayıp yeniden doğrular.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Bu yarışma için sıfırdan yazılan ya da eğitilenler:

- **Eğitim:** Apple Silicon'da çalışan kendi eğitim döngümüz (`training/egitim/egit.py`), veri setlerinin ayrı ayrı
  eğitilip çapraz ölçülmesi, Halmstad etiketleri için kendi MATLAB dosya okuyucumuz (`training/araclar/mat5.py`).
- **Niceleme farkında eğitim:** `training/egitim/qat.py` (TIDL'in okuduğu QDQ ONNX'i üretir) ve derleme hattı
  (`training/tidl-derleme/`).
- **İkinci aşama sınıflandırıcı:** verisi, ağı ve eğitimi; hazır ağırlık kullanılmadı.
- **Çıkarım programları:** aynı işi yapan iki program, Ada/SPARK (`src/spark/`, çekirdeği SPARK ile kanıtlı) ve Rust
  (`src/rust/`). TIDL-RT'yi doğrudan çağırırlar; ön işleme, çözme + NMS, mAP, izleyici ve Kalman kendi kodumuzdur.
- **Canlı kip:** çift eşikli izleyici, kıpırdamazlık süzgeci, üç doğrulama kapısı, rota isabet ölçümü, ekran göstergesi.
- **Android kamera uygulaması:** `src/android/kamera/` (saf Java, dış bağımlılık yok; H.264, USB üzerinden).
- **Test ve veri:** kendi Neo, kuş ve ofis kayıtlarımız, test setini kuran belirlenimci betik, üç kademeli
  değerlendirme betiği.

## Kullanılan yapay zekâ araçları

Claude Code (Anthropic): kod yazımı (Rust, Ada/SPARK, Python eğitim betikleri, Android kamera uygulaması),
TIDL derleme sorunlarının ayıklanması, deney tasarımı ve ölçümlerin raporlanması. Veri toplama, etiket denetimi,
donanım kurulumu ve kararlar takım tarafından yapıldı.

## Takım ve lisans

- **Takım:** Baykuş (bireysel katılım). Baykuş karanlıkta görür, sessizce izler ve küçük bir hareketi uzaktan
  fark eder; gökyüzündeki küçük bir drone'u yakalamaya çalışan bir sistem için seçildi.
- **Takım Kaptanı:** [ernerdl](https://github.com/ernerdl)
- **Üyeler:** [ernerdl](https://github.com/ernerdl) (bireysel katılım)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Model: YOLOX (Megvii, Apache-2.0) ön eğitimli ağırlıklar.
  - Veri: DUT Anti-UAV (Apache-2.0), Halmstad Drone Detection Dataset (CC0), Anti-UAV300 (MIT), Amazon AOT
    (CDLA-Permissive-1.0, yalnız arka plan). Test setindeki DUT ve Anti-UAV kareleri kendi lisanslarıyla dağıtılır.
  - Kütüphaneler: tract (Apache-2.0/MIT), image, serde_json, anyhow, libloading (MIT/Apache-2.0) — Rust;
    GID (MIT) — Ada JPEG/PNG; GNAT çalışma zamanı (GPL + çalışma zamanı istisnası); PyTorch (BSD), pycocotools
    (BSD) — eğitim; TI edgeai-tidl-tools ve TIDL-RT (TI lisansı, kartın Edge AI paketiyle gelir); GStreamer
    (LGPL) ve libturbojpeg (BSD), çalışma anında dinamik olarak açılır.
  - Yazı tipi: DejaVu Sans Mono Bold (Bitstream Vera lisansı; DejaVu değişiklikleri kamu malı), canlı kip ekran
    göstergesinde gömülü glif tablosu olarak.
