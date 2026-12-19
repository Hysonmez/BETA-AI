# TAMGA: Hava Savunma İçin Uç Cihazda Gerçek Zamanlı Dron Tespiti

Kamera görüntüsündeki dronları T3 Gemstone O1 üzerinde, internetsiz ve gerçek zamanlı olarak tespit edip işaretleyen (tamga vuran) bir uç yapay zekâ uygulaması. Model kartın C7x hızlandırıcısında 8 bit (TIDL) çalışır.

## Problem ve kullanım senaryosu

Küçük dronlar (birkaç yüz gram – birkaç kilogram) alçak irtifada, yavaş ve küçük göründükleri için radarla zor yakalanır; elektro-optik kamera ucuz ve pasif bir tamamlayıcıdır. Kamera görüntüsünde gökyüzündeki dronu kuş, uçak ve helikopterden ayırıp işaretlemek gerekir.

Uçta çalışmanın gerekçeleri:
- **Bağlantısız çalışma:** sahada (sınır, tesis çevresi, tatbikat alanı) internet ya da güvenilir veri bağlantısı olmayabilir; karıştırma altında bağlantı kesilebilir.
- **Gecikme:** tespitin onlarca milisaniyede gelmesi gerekir; görüntüyü buluta gönderip yanıt beklemek bunu karşılamaz.
- **Gizlilik ve bant genişliği:** ham video dışarı çıkmaz, yalnız tespit kutuları paylaşılır.
- **Güç ve boyut:** küçük, düşük güçlü bir kart; direğe, araca ya da taşınabilir bir gözetleme düzeneğine takılabilir.

## Donanım düzeneği

Kart, yarışmanın uzak erişim düzeneğinde (Ağ geçidi + SSH) kullanıldı; karta fiziksel kamera takılmadı. Kamera görüntüsü şu yoldan gelir:

- **Kamera:** demoda bilgisayara bağlı bir **USB kamera**. İstemci telefon kamerasını (Android, IP Webcam uygulaması, MJPEG/HTTP) ve video dosyasını da kaynak olarak alır.
- **Bilgisayar (`src/istemci.py`):** kareyi 640 piksel genişliğe indirip JPEG olarak **SSH tüneli** (`ssh -L 19000:127.0.0.1:19000`) üzerinden karta yollar, dönen kutuları canlı çizer. Canlı kaynakta hep en yeni kare yollanır, gecikme birikmez.
- **Kart (`src/alici.py`):** yalnız `127.0.0.1`'de dinler, kareyi çözer, modeli C7x'te çalıştırır, kutuları JSON olarak geri yollar. Çıkarımın tamamı kartta yapılır; bilgisayar yalnız görüntü taşır ve çizer.

Bu düzenin (uzak karta kamera yerine SSH tüneliyle canlı görüntü) şartnamedeki çevre birimi / veri kaynağı şartını karşıladığı forumda yarışma ekibince doğrulandı ([konu 1088](https://community.t3gemstone.org/t/uzak-kartta-kamera-yerine-ag-uzerinden-canli-goruntu-akisi-ve-edge-ai-paketi-kurulumu/1088)).

Ölçülen canlı başarım (telefon ekranındaki dron, uzak kart o1-08, tek ölçek): **15,6 FPS**, kartta ağ 17,2 ms, karenin yola çıkışından kutuların dönüşüne kadar ortanca ~105 ms (internet üzerinden).

**İki ölçek (`--iki-olcek`, canlı uygulamada isteğe bağlı):** kare bir de 2 kat tuvalin sol üstünde (karenin ortalama rengiyle dolgulu, yani nesneler yarı boyutta) çalıştırılır; bu ikinci geçişten yalnız uzun kenarı model girişinde ≥ 100 px olan kutular alınır, ardından NMS. Kameraya yakın, kadrajda büyük görünen dronları yakalamak içindir (bkz. Bilinen sınırlamalar). İkinci geçişin girişi ara görüntü kurmadan doğrudan hazırlanır. Kartta (o1-08, 640 piksellik JPEG): tek ölçek **20,6 FPS** (kart içinde 47 ms), iki ölçek **14,0 FPS** (70 ms; ağın iki geçişi 34 ms). Jüri ölçümü (`degerlendir.py`) tek ölçektir.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek paket yok. Gereken her şey (onnxruntime-tidl 1.15, numpy 1.26.4, OpenCV 4.5.4)
# referans ortamdaki t3-gem-o1-edgeai paketiyle gelir; requirements.txt ve apt.txt boştur.
# Model dosyaları model/ altında hazırdır (indirme yok).
sudo apt-get install -y t3-gem-o1-edgeai     # referans ortamda zaten kurulu
pip install -r requirements.txt               # boş

# Uygulamayı çalıştırma (kartta; TIDL /dev/mem eriştiği için sudo gerekir)
sudo python3 src/alici.py --model-dizini model --port 19000 --iki-olcek   # eşik model_bilgisi.json'dan (0,40)
# bilgisayarda: önce tünel, sonra istemci (telefon, video dosyası, klasör ya da web kamerası)
ssh -p 2222 -N -L 19000:127.0.0.1:19000 <kullanıcı>@<kart>
python istemci.py 0                                   # USB/web kamerası; ya da: python istemci.py http://<telefon-ip>:8080/video

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim tamga
```

## Model

- **Mimari:** TI `yolox_nano_lite` (ReLU'lu, TIDL'e tamamen uyan YOLOX-nano), giriş 640×640, tek sınıf `dron`. Daha büyük `yolox_s_lite` de eğitilip kartta denendi; 8 bit nicemlemede belirgin kayıp verdiği (mAP@0,5 0,545 → 0,477) ve 3 kat yavaş olduğu için seçilmedi (bkz. Sonuçlar).
- **Model biçimi:** ONNX (opset 17) + TIDL derleme çıktısı (`model/artifacts/`). Giriş BGR 0–255, oran korunarak sol-üst letterbox (dolgu 114); çıkış `dets [1,N,5]` (x1,y1,x2,y2,skor) + `labels [1,N]`; kod çözme ve NMS modelin içinde (TIDL OD meta-mimari, `CODE_TYPE_YOLO_X`).
- **Model dosyaları:** `model/` altında: `model.onnx` (9 MB), `model.prototxt` (TIDL nesne tespiti meta-mimarisi), `model_bilgisi.json` (ön işleme ve eşikler), `artifacts/` (AM67A için TIDL derleme çıktısı). İndirme gerekmez.
- **Görev türü:** nesne tespiti (tek sınıf)
- **Başarım metriği ve gerekçesi:** **mAP@0.5**. Nesne tespitinde yerleşik ölçüt; hem kaçırılan dronları hem yanlış alarmları skor sırasına göre cezalandırır. Uzaktaki dronlar 10–30 piksel olduğundan daha sıkı IoU eşikleri (0,75) etiket kutusundaki birkaç piksellik farkı aşırı cezalandırır. `sonuc.json`'da ek olarak mAP@0.5:0.95, uygulama eşiğinde (0,40) precision/recall ve **dronsuz karelerde yanlış alarm oranı** (hava savunmada pratik önemi olan ölçüt) raporlanır.
- **Eğitim verisi (son aşama, 115.900 görüntü, %16,9'u dronsuz):** COCO biçiminde kutu etiketleri.
  - **Seraphim Drone Detection Dataset** (Hugging Face `mintartem/seraphim-drone-detection-dataset`, CC BY 4.0): 23 açık setin birleşimi, 81.983 dronlu görüntü.
  - **Open Images V7** (Google; görüntüler CC BY 2.0): 9.851 **dronsuz** görüntü (kuş, uçak, helikopter, bulutlu ya da boş gökyüzü). Dron, insan ve çizim etiketli görüntüler ile başlığında "drone" geçenler elendi. Görüntü başına yazar ve lisans listesi: [`training/ATIF.csv`](training/ATIF.csv) (eğitimde kullanılan 14.351 Open Images görüntüsü, yakın plan ek dahil; e-posta içeren alanlar maskelendi).
  - **Sentetik küçük dron** (8.630): Seraphim'den kırpılan dronlar (8–40 piksel), Open Images gökyüzü görüntülerine yumuşak kenarla yapıştırıldı; parlaklık uyumu, bulanıklık ve JPEG sıkıştırma uygulandı.
  - **Amazon Airborne Object Tracking (AOT)** (CDLA-Permissive-1.0): 3.081 dronsuz kırpım (uzak uçak, helikopter, kuş) + aynı zeminlere Seraphim dronları yapıştırılmış 2.846 sentetik kare.
  - **Halmstad Drone Detection Dataset** (Svanström vd., Zenodo 5500576, CC0) **yalnız eğitim bloğu**: 5.009 kare (2.799 dronlu). Bölme video blokları üzerinden yapıldı (bkz. Test verisi); test videolarından hiçbir kare eğitime girmedi.
  - **Open Images V7 yakın plan** (CC BY 2.0): 3.500 kuş (nesne kadrajın ≥ %30'u) + 1.000 uçak (%30–80), **dronsuz**; yalnız son aşamada (v6). Yazarlar [`training/ATIF.csv`](training/ATIF.csv) içinde.
- **Doğrulama (kayıt ve model seçimi), testten önce sabitlendi:**
  - **Halmstad doğrulama bloğu:** 579 kare, eğitim ve test videolarından ayrı bloklar.
  - **`ortak2`:** 1.207 kare (800 dronlu): DUT Anti-UAV val/test bölmelerinden 800 dronlu kare (DUT eğitimde kullanılmadı) + eğitimde olmayan 407 dronsuz Open Images karesi. Modelin Halmstad dışındaki dronları unutmadığını denetler.
  - **AOT dronsuz doğrulama:** 457 kare, eğitimdekilerden ayrı uçuşlar.
- **Test verisi:** `test-seti/` = Halmstad görünür ışık videolarından **257 kare** (174 dronlu + 83 dronsuz: uçak, kuş, helikopter; 640×512), YOLO biçimi ([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)). Halmstad videoları **video blokları hâlinde** eğitim / doğrulama / test olarak ayrıldı; komşu videolar aynı sahneyi paylaştığı için blok sınırları elle (SIFT eşleşmesiyle) denetlendi. Bölme ve test seti özeti `training/halmstad_bolme/` altında. Test etiketlerinde, kaynak `.mat` okuyucusundaki bir karelik kayma düzeltildi (takım kaptanı ve danışmanın onayıyla, yeni modelin test sonucu görülmeden).
- **Eğitim süreci:** TI'ın COCO ön-eğitimli `yolox_nano_lite_416x416` ağırlığından dört aşamalı **ince ayar**, TI `edgeai-mmdetection` (mmdet 3.3, PyTorch 2.4) ile (1. aşama RTX 4060 dizüstü GPU'da, sonraki aşamalar Google Colab GPU'sunda):
  1. Seraphim üzerinde 640 girişle 1 tur.
  2. Seraphim + dronsuz Open Images + sentetik küçük dron ile 9 tur (yığın 16, lr 0,0025 kosinüs, mosaic + RandomAffine ölçek 0,25–1,5, son 2 tur mosaic'siz).
  3. **v5:** yakın plan eki hariç yukarıdaki veriyle (111.400 görüntü, %13,6 dronsuz) 3 tur (lr 5e-4 → 5e-5 kosinüs, son tur mosaic'siz).
  4. **Son aşama (v6, teslim edilen model):** v5'in 3. turundan, yakın plan kuş/uçak ekiyle 2 tur (lr 2e-4 → 2e-5 kosinüs, son tur mosaic'siz). Seçilen: 2. tur, EMA ağırlığı. Ayar dosyaları `training/` altında.
- **Geliştirme geçmişi (dürüstlük notu):** 2. aşama modeli Halmstad'da çok zayıftı (eski 500 karelik testte mAP@0,5 **0,038**; kuş ve uçaklarda yoğun yanlış alarm). Bu yüzden Halmstad'ı video bloklarına bölüp eğitim bloğunu eğitime kattık. İlk deneme (v4) dronsuz görüntü payını %36'ya çıkardı; Halmstad'da iyileşti ama başka sahnelerdeki dronların %95'ini kaçırdı (`ortak2` float mAP@0,5 0,248; 0,5 eşiğinde yakalama 0,05). Bunun üzerine dronsuz payı %13,6'ya indirilerek v5 eğitildi. Ağırlık ortalaması (eski + v4) da denendi ve seçim kuralına girdi. v5 seçildikten sonra, **testten önce**, kartta canlı provada yakın plan kuş ve uçağa yanlış alarm görüldü; v5'in eğitimindeki Open Images kuşlarının hepsinin küçük (kadrajın < %30'u) olduğu anlaşıldı ve yakın plan ekiyle v6 eğitildi.
- **Model ve eşik seçimi (test açılmadan, takım kaptanı ve danışmanın onayıyla sabitlendi):** adaylar 8 bit (TIDL) ölçüldü; `ortak2` mAP@0,5 < 0,45 olan elendi; kalanlardan Halmstad doğrulama mAP@0,5'i en yüksek olan seçildi. Fark 0,02'den azsa AOT yanlış alarmı düşük olan seçilecekti; beraberlik çıkmadı. Uygulama eşiği: 0,20–0,50 arasında (0,05 adım) AOT dronsuz yanlış alarmı ≤ %10 **ve** `ortak2` dronsuz yanlış alarmı ≤ %5 olan en düşük eşik. Kural yazıldığında 2. tur modelinin 8 bit ve 3. turun float sonuçları biliniyordu; 3. turun 8 bit sonucu ve test bilinmiyordu.

  | aday (8 bit) | `ortak2` mAP@0,5 | Halmstad doğ. mAP@0,5 | eşik | AOT / `ortak2` yanlış alarm | |
  |---|---:|---:|---:|---|---|
  | **v5, 3. tur (EMA)** | **0,521** | **0,549** | **0,30** | %6,3 / %4,9 (20/407 kare; 0,25'te 22/407) | seçildi (sonra v6 ile değişti) |
  | v5, 3. tur (ham) | 0,528 | 0,453 | | | |
  | v5, 2. tur (EMA) | 0,513 | 0,430 | 0,35 | %6,8 / %4,2 | |
  | ağırlık ortalaması a=0,6 / 0,65 | 0,520 / 0,511 | 0,292 / 0,299 | 0,50 | %9,0 / %1,2 · %8,5 / %1,2 | |
  | ağırlık ortalaması a=0,7 | 0,435 | 0,524 | | | elendi |
  | 2. aşama modeli (eski) | 0,558 | 0,018 | 0,50 | %12,0 / %3,2 (sınırı sağlamıyor) | |

  **v6 değiştirme kuralı (v5 seçildikten sonra, test açılmadan, takım kaptanı ve danışmanın onayıyla):** v6 turu, kendi eşiğinde (yukarıdaki eşik kuralı) dördünü birlikte sağlarsa v5'in yerine geçer: (1) `ortak2` mAP@0,5 ≥ 0,45, (2) Halmstad doğ. ≥ v5 − 0,05, (3) ayrı bir **yakın plan doğrulama** setinde (Open Images, 400 kuş + 200 uçak, eğitimle fotoğrafçı ortak değil) alarm veren kare sayısı v5'in en fazla yarısı (v5: 49/600), (4) `ortak2` yakalaması v5'inkinden (0,424) en fazla 0,05 düşük. Birden çok tur sağlarsa Halmstad'ı yüksek olan.

  | v6 adayı (8 bit) | `ortak2` | Halmstad doğ. | eşik | yakın plan alarm | `ortak2` R | sonuç |
  |---|---:|---:|---:|---:|---:|---|
  | **v6, 2. tur (EMA)** | **0,542** | **0,528** | **0,40** | **20/600** | 0,432 | **dördü ✓ → seçildi** |
  | v6, 2. tur (ham) | 0,554 | 0,505 | 0,35 | 18/600 | 0,456 | dördü ✓ (Halmstad daha düşük) |
  | v6, 1. tur (ham) | 0,559 | 0,466 | 0,40 | 36/600 | 0,457 | (2), (3) ✗ |
  | v6, 1. tur (EMA) | 0,558 | 0,454 | 0,45 | 21/600 | 0,430 | (2) ✗ |
  | *v5, 3. tur (EMA), karşılaştırma* | 0,521 | 0,549 | 0,30 | 49/600 | 0,424 | |

  2. tur EMA ile ham arasındaki Halmstad farkı (0,023) gözlenen 8 bit oynamasından küçüktür; "daha iyi" değil, **önceden yazılan kural bunu seçti**. v5'e göre kazanç yakın plan alarmında (49 → 20/600) ve `ortak2`'de (0,521 → 0,542); bedeli Halmstad doğrulamada hafif düşüş (0,549 → 0,528) ve AOT dronsuz alarmında artış (%6,3 → %8,8, eşik 0,40). `ortak2` dronsuz alarm %3,2.

  v4 ile v5'in 1. turları float'ta `ortak2` < 0,45 çıktığı (0,248; 0,414 / 0,424) için `ortak2`'de 8 bit ölçülmedi (v4 yalnız kart denemesi için derlenmişti); v5'in 2. tur ham ağırlığı da derlenmedi, yerine 3. tur geçti. Aynı ayarla derlenen modeller arasında 8 bit dönüşümü sonucu ±0,1'e kadar oynatabildiği için seçim yalnız 8 bit ölçümüyle yapıldı.
- **Hızlandırıcıya derleme:** TI `edgeai-tidl-tools` 11_00_00_00 (AM67A), `c7x_firmware_version` 11_00_00_00; ONNX Runtime `TIDLCompilationProvider`. **Karma hassasiyet:** ağ 8 bit, tespit başının üç çıkışı 16 bit (`advanced_options:output_feature_16bit_names_list`). Kalibrasyon: **yalnız eğitim tarafından** 24 kare × 12 tur (12 Halmstad eğitim bloğu karesi, 12 ayrı video; 6 AOT sentetik dronlu; 6 AOT dronsuz eğitim karesi; liste `training/secim/kalibrasyon_kareleri.txt`); bütün adaylarda aynı kareler. Kod çözme ve NMS de hızlandırıcıda (OD meta-mimari, `CODE_TYPE_YOLO_X`, eşik 0,01). Derleme betikleri `training/` altında.
- **Hızlandırıcıda / CPU'da çalışan kısım:** ağın 305 düğümünün **tamamı** tek alt grafik olarak C7x'te çalışır (kartta doğrulandı). CPU'da yalnız JPEG çözme, yeniden boyutlandırma/dolgu ve kutuların özgün ölçeğe çevrilmesi kalır. Önemli ayar: TIDL çıkarım oturumu ONNX Runtime grafik eniyilemesi **kapalı** (`ORT_DISABLE_ALL`) açılmalı, yoksa oturum açılırken çöker.
- **Hazır model kullanıldıysa:** başlangıç ağırlığı TI `edgeai-modelzoo` COCO `yolox_nano_lite_416x416` (TI; `edgeai-modelzoo` depo lisansı BSD-3-Clause).

## Sonuçlar

`test-seti/` (257 kare: 174 dronlu, 83 dronsuz), teslim edilen model (`v6`, ONNX sha256 `1010cf35…`, eşik 0,40), **tek ölçüm** (19 Ara 2026; model ve eşik bu ölçümden önce sabitlendi ve sonra değiştirilmedi). Ölçüm, `degerlendir.py` ile aynı kodla TIDL PC emülasyonunda (`tidl_tools` 11_00_00_00) yapıldı; emülasyonun kartla 4 basamağa kadar aynı sonuç verdiği daha önce kartta doğrulandı. Jüri koşucusu (`olcum/calistir.py`) kartta uçtan uca denendi (test seti yerine başka bir örnekle).

| | Değer |
|---|---|
| **mAP@0,5 (8 bit, TIDL PC emülasyonu)** | **0,715** |
| mAP@0,5 (float, yalnız 8 bit kaybını göstermek için) | 0,706 |
| mAP@0,75 / mAP@0,5:0,95 (8 bit) | 0,069 / 0,258 |
| Precision / recall @ eşik 0,40 | 0,73 / 0,77 |
| Dronsuz karede yanlış alarm @ 0,40 | %36 (83 karenin 30'u: uçak 16/34, kuş 7/26, helikopter 7/23) |
| FPS (kartta canlı akış, 640 piksel kare) | **21,5** (iki ölçekli canlı mod: 14,0) |
| Gecikme ortalama / p95 (kartta ağ) | 17,2 / 17,3 ms |

- mAP@0,75 düşük (0,069): tespitler dronun yerini buluyor ama kutu sınırları etiketle sıkı örtüşmüyor (IoU 0,5'te eşleşen tespitlerin çoğu 0,75'te eşleşmiyor). Olası nedenler (ayrıca ölçülmedi): küçük nesnelerde birkaç piksellik farkın IoU'yu çok düşürmesi ve etiket çizim stili.
- Dronsuz karelerdeki yüksek alarm, doğrulamada gördüğümüz zayıflıkla aynı (bkz. Bilinen sınırlamalar): uzaktaki küçük uçaklar dronla karışıyor.
- **0,715'in anlamı:** test videoları eğitimde ve doğrulamada yok (video bloğu bölmesi, isim listesiyle denetlendi), ama aynı veri setinden; eğitimde Halmstad'ın başka videoları var. Yani bu sonuç bambaşka bir sahnedeki başarımı göstermez. Başka sahneler için `ortak2` (DUT + Open Images, 1.207 kare) değerine bakın: 8 bit mAP@0,5 **0,542**, 0,40'ta yakalama 0,43. Not: `ortak2` model seçiminde kullanıldı, bağımsız bir test değildir.
- Karşılaştırma: projenin başındaki model (Halmstad eğitime katılmadan) eski, 500 karelik Halmstad testinde mAP@0,5 **0,038** almıştı. Bu sonuç başka bir test bölmesinde ve düzeltilmemiş etiketlerle ölçüldüğü için 0,715 ile doğrudan karşılaştırılmamalı; yalnız neden Halmstad'ı eğitime kattığımızı açıklar.

**Hızlandırıcı ↔ yalnız CPU** (teslim edilen v6 modeli, kart o1-08, test setinden bağımsız 50 karelik DUT/Open Images örneği; `degerlendir.py --saglayici tidl|cpu`):

| | C7x (TIDL, 8 bit + 16 bit baş) | yalnız CPU (ONNX Runtime, float32) |
|---|---:|---:|
| Ağ süresi (ort.) | **17,2 ms** | 762 ms |
| Canlı akış (JPEG çözme + ön işleme + ağ + kutular) | **21,5 FPS** (46 ms) | 1,2 FPS (807 ms) |
| mAP@0,5 (50 kare) | 0,560 | 0,543 |

Hızlandırıcı ağı **44 kat**, uçtan uca akışı **18 kat** hızlandırıyor; canlı akışta kalan sürenin çoğu CPU'daki JPEG çözme ve ön işleme. Not: `sonuc.json`'daki `fps` (≈ 6,5), diskten tam boy JPEG okuma ve ölçeklemeyi de içeren uçtan uca değerdir (`uctan_uca_gecikme_ort_ms`); canlı akışta kare zaten 640 pikselde gelir. 8 bit nicemleme skorları oynatıyor: bu 50 karede 8 bit biraz önde, daha büyük doğrulama setlerinde ise kayıp var (`ortak2` 0,552 → 0,542, Halmstad doğrulama 0,585 → 0,528). Kaybı azaltmak için tespit başının üç çıkışı 16 bit tutuldu.

### Bilinen sınırlamalar

- **Uzak uçaklar:** kadrajda birkaç piksellik uçak dronla karışıyor. Halmstad doğrulamada dronsuz uçak karelerinin %69'unda alarm (eşik 0,40; kuş %13, helikopter %16). AOT'ta (uçuş bazında ayrılmış) uçak %10, kuş %6, helikopter %10. Test seti Halmstad'dan olduğu için testte de dronsuz karelerde alarm yüksek çıkabilir.
- **Kadrajda büyük ve alttan görünen dron:** demo için denenen bir klipte (Mixkit #44644, dron alttan, bulutların önünde, büyük) model tek ölçekte dronu hiç bulmadı; kare küçültülünce buluyor. Seçim setlerimizde (`ortak2`, Halmstad) 96 pikselden büyük dron olmadığı için bu durum seçimde ölçülmedi. Canlı uygulamadaki `--iki-olcek` bu klipte 25 karenin 21'ini yakalıyor (kartal ve uçak kliplerinde yanlış alarm 0).
- **Çekim koşuluna duyarlılık:** sonuç, aynı sahnede görüntünün nasıl kaydedildiğine göre çok değişiyor; bkz. Demo videosu bölümündeki "kaynak / kamera" tablosu. Koyu mavi gökyüzünde uzaklaşan dron klibinde (Mixkit #44645) model dosyadan verilen karelerde dronu 0,40 eşiğinde hiç bulmadı, aynı klibi USB kamera ekrandan çekince hep buldu. Doğrulama deneyinde (float) renk doygunluğunu 2,5 katına çıkarmak Halmstad'da mAP@0,5'i 0,585'ten 0,266'ya düşürdü, `ortak2`'de belirgin etki yapmadı. Doygunluk tek başına klibi açıklamıyor: doygunluğu 0,4 katına indirmek 18 karenin yalnız 1'ini kurtardı. Pozlama ve karşıtlık farkı da etkili olabilir (ayrıca denenmedi).
- **Ekrandan çekimde yanlış alarm:** kartal klibinde dosyadan verilen karelerde alarm yokken, kamera ekranı çektiğinde karelerin %39'unda alarm var. Yakın plan doğrulama setinde (dosyadan) alarm 20/600 (kuş 12/400, uçak 8/200).
- **8 bit oynaması:** aynı ayarla derlenen modellerde 8 bit dönüşümü sonucu ±0,1'e kadar değiştirebiliyor; küçük farklar (≤ 0,02–0,03) anlamlı sayılmamalı.

## Demo videosu

[YouTube: tamga – T3 Gemstone Challenge Edge AI – Dron Tespiti](https://youtu.be/38Ipwt0s06U) (liste dışı, 85 saniye)

85 saniyelik tek çekim; kesinti ve kurgu yok. Sekiz klip bir monitörde oynatıldı, USB kamera bu monitörü çekti, kareler SSH tüneliyle uzak T3 Gemstone O1 kartına gitti. Tespitlerin tamamı kartın C7x hızlandırıcısında yapıldı (`--iki-olcek`, eşik 0,40; ekranda 10–13 FPS). Solda oynatılan kaynak video, sağda kamera görüntüsü ve karttan dönen kutular görünür. Gerçek bir dron uçurulmadı.

Videodaki 2.546 karenin sayımı (ilk geçiş; klip geçişlerinin çevresindeki 0,8 sn dışarıda):

| klip (Mixkit) | içerik | kutulu kare, kamera (videodaki sonuç) | aynı klip dosyadan, tek ölçek, float |
|---|---|---:|---:|
| #44645 | uzaklaşan dron, mavi gökyüzü | %100 | 0/18 |
| #44735 | uzaklaşan dron | **%28** | 4/15 |
| #3361 | uçak penceresinden şehir, gece (**dron yok**) | %12 yanlış alarm | 0/14 |
| #44641 | dron, ağaçlar arası | %100 | 9/14 |
| #581 | dron, şehir | %88 | 11/18 |
| #1706 | kartal (**dron yok**) | **%39 yanlış alarm** | 0/14 |
| #579 | dron, bina önü | %95 | 2/18 |
| #44644 | yakın dron, alttan | %100 | 0/18 (tek ölçek; iki ölçek bu durum için) |

- **Bu tablo bir başarım ölçümü değildir.** Klipler elle seçildi ve yalnız kutunun çizilip çizilmediği sayıldı; kutunun yeri ölçülmedi. #581'in son iki saniyesinde kutu dronun yalnız ortasını sarıyor. Başarım için Sonuçlar bölümündeki test değerine bakın.
- Kamera ile dosya arasındaki fark büyük: ekrandan çekim bazı dronları bulmayı kolaylaştırıyor, kartalda ise yanlış alarm üretiyor. "Dosyadan" sütunu, videonun sol panelinden yarım saniyede bir alınan karelerle PC'de ölçüldü.
- **Klipler eğitimde yok:** kareler, eğitimdeki Seraphim ve Open Images görüntüleri ile DUT görüntüleriyle (toplam yaklaşık 109 bin) parmak izi üzerinden karşılaştırıldı; her klibin Seraphim ve DUT içindeki en benzer altı görüntüsüne gözle de bakıldı. Aynı sahne bulunmadı. AOT ve Halmstad başka kaynaklardan gelir; bu denetime AOT girmedi.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

**Kim ne yaptı:**
- **dwifk0 (takım kaptanı):** proje kurgusu; değerlendirme betiği (`degerlendir.py`); TIDL derleme ve karma hassasiyet; v4–v6 eğitimleri (Colab); 8 bit aday ölçümleri ve seçim betikleri; kart testleri; iki ölçekli canlı mod; README ve demo.
- **Buğra Öztürk (danışman):** 2. aşama eğitimi (v2-nano); ek dronsuz veri (AOT kırpımları, AOT sentetik kareler, yakın plan Open Images kuş/uçak eki ve ayrı yakın plan doğrulama seti) ile atıf listeleri; Halmstad video bloğu bölmesinin sahne denetimi; test etiketlerindeki bir karelik kaymanın bulunması ve `.mat` etiket okuyucusu; v5 tarifi; float doğrulama ölçümleri (`ortak2`); kamera akış istemcisi ve kart alıcısının ilk sürümü; seçim kurallarının önerilmesi ve her adımda bağımsız kontrolü.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde Claude (Anthropic) yoğun olarak kullanıldı: kodun ve belgelerin büyük kısmı, veri hazırlama ve ölçümler Claude ile yapıldı. Uygulama ve jüri akışı kart üzerinde denendi; model seçimi ve teslim kararları takıma aittir.

## Takım ve lisans

- **Takım:** tamga (bireysel katılım, danışmanlı)
- **Takım Kaptanı:** dwifk0
- **Üyeler:** dwifk0
- **Danışman:** Buğra Öztürk
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Başlangıç ağırlığı: TI `edgeai-modelzoo` `yolox_nano_lite_416x416` (COCO), Texas Instruments.
  - Eğitim kodu: TI `edgeai-tensorlab` / `edgeai-mmdetection` (T3 çatalı; BSD-3-Clause, Texas Instruments) ← OpenMMLab mmdetection (Apache-2.0).
  - Derleme ve çıkarım: TI `edgeai-tidl-tools` 11_00_00_00, `onnxruntime-tidl` 1.15 (ONNX Runtime, MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause).
  - Veri: Seraphim Drone Detection Dataset (CC BY 4.0), Open Images V7 (görüntüler CC BY 2.0, etiketler CC BY 4.0), Amazon Airborne Object Tracking (CDLA-Permissive-1.0), Halmstad Drone Detection Dataset (Svanström vd., CC0), DUT Anti-UAV (açık lisansı bilinmiyor; yalnız doğrulamada kullanıldı, dağıtılmıyor). Demo klipleri: Mixkit (Mixkit Stock Video Free License; depoda yok, yalnız demo videosunda ekrandan oynatıldı).
