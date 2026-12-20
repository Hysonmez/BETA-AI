# Analog Saat Okuyucu: T3 Gemstone O1 üzerinde ibreli saat okuma

Duvar saati, masa saati ya da kol saati fotoğrafındaki saati (ör. `10:37`) okuyan, sıfırdan eğittiğimiz
1,5 milyon parametreli bir evrişimli sinir ağı. Model tamamen kart üzerinde, TIDL hızlandırıcısında
(C7x DSP + MMA) çalışır; 24 katmanın 24'ü de hızlandırıcıya aktarılır, CPU'da katman kalmaz.

## Problem ve kullanım senaryosu

İbreli saati okumak insan için kolay olsa da bilgisayarla görü için hâlâ zor bir problemdir. Model iki
ibreyi kadrandan ve birbirinden ayırmalı, açılarını doğru tahmin etmeli ve akrebin konumunu yelkovana
göre yorumlamalıdır (ör. 2:55'te akrep neredeyse 3'ün üzerindedir). Üstelik saat tasarımları çok
çeşitlidir: Roma rakamlı, rakamsız, ajur (kadransız), kare, metal görünümlü, kronograf alt kadranlı
kol saatleri vb. Güncel büyük görsel-dil modellerinin bile bu işte zorlandığı bilinmektedir
(bkz. TickTockVQA, Choi vd. 2026).

Kullanım senaryoları:

- **Erişilebilirlik:** Görme engelli bir kişinin, kamerayı duvardaki ya da kolundaki saate tutarak
  saati sesli öğrenmesi.
- **Endüstriyel ve eski göstergeler:** İbreli sayaç ve göstergelerin (basınç, sıcaklık, eski tip saatler)
  kamerayla okunup sayısallaştırılması; saat okuma, açılı gösterge okumanın genel bir örneğidir.
- **Robotik ve eğitim:** Bir robotun ya da eğitim kitinin ortamdaki saati okuması.

**Neden uçta (kart üzerinde)?** Bu senaryolarda kamera sürekli açıktır ve görüntüde ev ya da iş yeri
ortamı bulunur; görüntüyü buluta göndermek mahremiyet sorunu yaratır. Uçta çalışan bir okuyucu
internet bağlantısı olmayan yerlerde (fabrika sahası, saha göstergeleri) de çalışır, ağ gecikmesi
yoktur ve sunucu maliyeti gerektirmez. Model küçük (6 MB, 8-bit derlenmiş hali yaklaşık 3 MB) ve hızlı
olduğu için O1 gibi düşük güçlü bir kartta gerçek zamanlı çalışabilir.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S; 2× C7x DSP + MMA derin öğrenme hızlandırıcısı).
- **Kamera:** Logitech C310 USB web kamerası (UVC), doğrudan kartın USB-A girişine takılı; 640×480 MJPEG, 30 kare/sn.
- **Bağlantı:** Kamera → O1 (USB). Görüntü alma, ön işleme, model çıkarımı (TIDL) ve sonucun görüntüye
  çizilmesi tamamen kartta yapılır (`src/kamera_uygulamasi.py`). Kart Type-C ile beslenir (bilgisayar ya da
  şarj adaptörü). Sonuç, kartın yayınladığı web sayfasından (`http://<kart-ip>:8080`) aynı ağdaki herhangi
  bir cihazla izlenir; bilgisayar yalnızca ekran olarak kullanılır, işlem yapmaz. Uygulama bir systemd
  servisiyle kart açılışında kendiliğinden başlar.
- **Kamera sürücüsü:** OS Minimal imajında USB kamera sürücüsü (`uvcvideo`) kurulu gelmiyor. Kartın resmî
  paket deposundaki `kernel-module-uvcvideo-6.12.24-ti` paketi (bağımlılıkları `kernel-module-uvc-…`,
  `kernel-module-videobuf2-vmalloc-…`) kurularak eklendi. Bu yalnızca canlı kamera uygulaması için
  gereklidir; `degerlendir.sh` kamera kullanmaz, bu yüzden `apt.txt`'ye eklenmedi.

![Düzenek](docs/duzenek.jpg)

*Çalışma düzeneği: sağda kutusunun içinde T3 Gemstone O1, ona USB ile bağlı Logitech C310 kamera ve
kameranın gördüğü saat; kart Type-C ile beslenir. Önde test için kullanılan kol saatleri. Dizüstü
bilgisayar geliştirme ve kartın yayınladığı sonuç sayfasını izlemek için kullanılır; okuma kartta yapılır.*

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

Çalıştırma için gereken her şey repodadır: ONNX modeli (`model/saat.onnx`) ve hızlandırıcı için önceden
derlenmiş TIDL dosyaları (`model/artifacts/`). Kartta derleme yapılmaz, dışarıdan dosya indirilmez.
Kullanılan paketler (`onnxruntime` + TIDLExecutionProvider, `numpy`, `opencv`) referans ortamda hazır
gelir; bu yüzden `requirements.txt` ve `apt.txt` boştur (yalnızca açıklama satırları içerir).

```bash
# Kurulum (ek paket yok; requirements.txt boş olduğu için komut bir şey kurmaz)
pip install -r takimlar/son-kargaburunlar/requirements.txt

# Uygulamayı çalıştırma: karta takılı USB kameradan canlı saat okuma (TIDL hızlandırıcısıyla)
cd takimlar/son-kargaburunlar
sudo bash -c "source /opt/t3-edgeai-env; python3 src/kamera_uygulamasi.py --port 8080"
# İzleme: http://<kart-ip>:8080 (canlı görüntü), http://<kart-ip>:8080/gecmis (okuma kayıtları)
# Açılışta kendiliğinden başlatmak için (bir kez): sudo bash kamera-servisi/kur.sh

# Alternatif: fotoğraf alan HTTP sunucusu (geliştirme/test için)
sudo bash -c "source /opt/t3-edgeai-env; python3 src/canli_sunucu.py --port 8000"
# Tek fotoğraf göndermek için (aynı ağdaki bir bilgisayardan):
# curl --data-binary @saat.jpg -H "Content-Type: image/jpeg" http://<kart-ip>:8000/oku

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim son-kargaburunlar
```

`degerlendir.sh`, `src/degerlendir.py`'yi çalıştırır: `test-seti/ornekler/` altındaki her fotoğrafı
okur, `$CIKTI_DIZINI/sonuc.json` ve fotoğraf başına tahminleri içeren `tahminler.csv` dosyasını yazar.
Karşılaştırma için aynı betik `--cpu` seçeneğiyle hızlandırıcı olmadan da çalıştırılabilir:

```bash
cd takimlar/son-kargaburunlar/src
sudo bash -c "source /opt/t3-edgeai-env; python3 degerlendir.py --test-seti ../test-seti --sonuc /tmp/cpu/sonuc.json --cpu"
```

### Kod yapısı

| Dosya | Görevi |
|---|---|
| `src/saat_okuyucu.py` | `SaatOkuyucu` sınıfı: ONNX Runtime oturumunu TIDLExecutionProvider ile açar (TIDL yoksa CPU'ya düşer), görüntüyü okur. |
| `src/degerlendir.py` | `test-seti/` üzerinde değerlendirme; metrik, FPS, gecikme, tür bazında doğruluk. |
| `src/kamera_uygulamasi.py` | Karta takılı USB kameradan canlı okuma; sonucu görüntüye çizip web sayfası olarak yayınlar, okumaları kaydeder. |
| `kamera-servisi/` | Kamera uygulamasını kart açılışında başlatan systemd servisi ve kurulum betiği. |
| `src/canli_sunucu.py` | Kartta çalışan HTTP sunucusu (`GET /modeller`, `POST /oku`); fotoğrafla test için. |
| `training/ortak.py` | Eğitim, derleme ve kartın paylaştığı ön işleme ve saat çözme kodu (yalnızca numpy + OpenCV). |
| `training/sentetik_saat.py` | Sentetik saat görüntüsü üretici (`SaatUretici`). |
| `training/egit.py` | Model tanımı, eğitim ve ONNX'e aktarma. |
| `training/disa_aktar.py` | Kayıtlı ağırlıkları ONNX'e çevirir. |
| `training/derle.py` | ONNX modelini edgeai-tidl-tools ile TIDL'e derler; float ve 8-bit sonuçlarını karşılaştırır. |
| `training/foto_dene.py` | Eğitilmiş modeli etiketli fotoğraflarda dener (geliştirme aracı). |

## Model

- **Mimari:** Bu proje için tasarladığımız ve **sıfırdan (rastgele ağırlıklarla) eğittiğimiz** evrişimli
  ağ `SifirdanSaatAgi` ("sifirdan-genis" yapılandırması, `training/egit.py`). Hazır/önceden eğitilmiş
  ağırlık kullanılmamıştır. Yapı: 3×3 Conv (adım 2) + 4 blok (her blokta iki 3×3 Conv + BatchNorm + ReLU,
  ilk Conv adım 2), kanal genişlikleri 32-48-96-160-256, küresel ortalama havuzlama, 256→128→4 tam
  bağlantılı baş. Yaklaşık **1,52 M parametre**. Yalnızca TIDL'in tam desteklediği işlemler (Conv,
  BatchNorm, ReLU, ortalama havuzlama, Gemm) bilinçli olarak seçilmiştir.
  - **Girdi:** 1×3×224×224, RGB, 0–255 aralığında float32. ImageNet ortalama/sapma normalizasyonu modelin
    içindedir (ilk katman), bu yüzden kartta ayrı normalizasyon yapılmaz.
  - **Ön işleme:** görüntünün ortasından kare kırpma → 224×224'e küçültme → BGR'den RGB'ye
    (`training/ortak.py` → `on_isle`; eğitim, derleme ve kartta aynı fonksiyon kullanılır).
  - **Çıktı:** 4 değer: akrep açısının sin/cos'u ve yelkovan açısının sin/cos'u. Açıyı doğrudan
    tahmin etmek yerine sin/cos kullanmak, 359°→0° geçişindeki süreksizliği ortadan kaldırır.
  - **Saatin çözülmesi** (`ortak.acilardan_dakika`): dakika yelkovan açısından okunur; saat ise akrep
    açısından yelkovanın etkisi düşülerek en yakın tam saate yuvarlanır. Böylece akrebin küçük açı
    hataları (ör. 2:55'te akrebin 3'e çok yakın olması) yanlış saate yol açmaz.
- **Model biçimi:** ONNX (opset 11) + TIDL derlenmiş dosyaları (`model/artifacts/`).
- **Model dosyaları:** `model/saat.onnx` (6,1 MB) ve `model/artifacts/` (repoda; dış bağlantı yoktur).
- **Görev türü:** Regresyon (görüntüden saat; 12:00'dan itibaren geçen dakika, 0–720).
- **Başarım metriği ve gerekçesi:** **`dogruluk_5dk_tolerans`**: okunan saatin gerçek saate en fazla
  5 dakika uzak olduğu görüntülerin oranı.
  - **Neden 5 dakika?** İnsanlar ibreli saati günlük hayatta çoğunlukla 5 dakikalık çentiklere göre okur
    ("üçü yirmi geçiyor"); birçok saatte dakika çentiği yoktur ya da fotoğrafta seçilemez. Fotoğraftaki
    perspektif, yelkovanın kalınlığı ve parallaks da 1–2 dakikalık belirsizlik yaratır. Bu yüzden 5 dakika,
    "saati doğru okudu" demek için insan düzeyinde ve kullanım senaryosu (erişilebilirlik, gösterge okuma)
    için anlamlı bir eşiktir. Daha katı ve daha gevşek eşikler de ek metrik olarak raporlanır.
  - **Neden dairesel hata?** Saat döngüseldir: 11:58 ile 12:02 arasındaki fark 716 değil 4 dakikadır.
    Hata, 720 dakikalık (12 saat) döngüde en kısa fark olarak hesaplanır (`ortak.dairesel_hata`).
    12 saatlik döngü kullanılır çünkü ibreli saatte sabah/akşam ayrımı yoktur.
  - **Neden ortalama hata ana metrik değil?** Saat okumada hatalar iki türlüdür: küçük açı hataları
    (1–3 dk) ve akrebin bir saat yanlış okunması (≈60 dk). Ortalama mutlak hata ikinci türden birkaç
    örnekle çok büyür ve "kaç saati doğru okuduk" sorusuna cevap vermez; eşikli doğruluk ise doğrudan
    kullanıcı deneyimini ölçer. Ortalama hata yine de ek metrik olarak verilir.
  - **Ek metrikler** (`sonuc.json` → `ek_metrikler`): ortalama ve medyan mutlak hata (dk), 1 ve 15 dakika
    toleranslı doğruluk, saat türüne göre (dosya adının `_` öncesi) 5 dk doğruluğu, uçtan uca süre.
- **Eğitim verisi:** Üç kaynağın her adımda karıştırıldığı bir akış:
  1. **Sentetik saatler (yaklaşık %50):** `training/sentetik_saat.py` her adımda rastgele tasarımlı bir
     saat çizer ve rastgele bir saate ayarlar; etiket kendiliğinden doğrudur. Çeşitlilik: yuvarlak ve kare
     duvar saatleri, ajur (kadransız) saatler, Arap/Roma/yazı rakamları ya da yalnızca çentikler, metal
     görünüm, farklı ibre biçimleri; kol saatlerinde kordon/bilezik, kasa, kurma kolu, çerçeve, kronograf
     alt kadranları, tarih penceresi, fosforlu ibreler ve saati tutan el. Kamera etkileri: perspektif,
     dönme, ölçek, ışık, bulanıklık, gürültü, JPEG sıkıştırma.
  2. **Gerçek saat kesitleri (%35):** HuggingFace'teki
     [TickTockVQA-segmented](https://huggingface.co/datasets/monica-sekoyan/TickTockVQA-segmented) veri
     setinin yalnızca **CC BY 4.0** lisanslı alt kümesi (kaynakları CC12M, Visual Genome, COCO 2017,
     Open Images). ImageNet, SBU ve ClockMovies kaynaklı görüntüler lisans nedeniyle, 64 pikselden küçük
     kesitler de okunamayacağı için alınmadı. 5.245 kesit, yapay zekâ ajanları ve takım tarafından tek tek
     incelendi; 372'si çıkarıldı (208 mahremiyet, yani kişi/yüz içeren; 87 okunamaz; 12 saat değil;
     21 etiket sorunu). Kalan 4.873 kesitten 300'ü doğrulamaya ayrıldı, **4.573'ü eğitimde** kullanıldı.
     Etiket biçimi: saat ve dakika (veri setinin kendi etiketleri; incelemede yanlış bulunanlar çıkarıldı).
     Eğitimde ölçek/kaydırmalı kırpma, küçük dönme, renk/parlaklık, bulanıklık, gürültü ve JPEG artırması
     uygulandı.
  3. **Takımın kendi fotoğrafları (%15):** Takımın kendi saatlerinin telefonla çekilmiş **100 fotoğrafı**;
     etiketler çekim sırasında saat okunarak elle yazıldı. Fotoğraflarda kişi bulunmaz.

  Veri setini repoda paylaşmıyoruz (TickTockVQA kesitleri kaynağından indirilebilir).
- **Test verisi:** **94 fotoğraf**, iki kaynaktan:
  - **Wikimedia Commons (83):** duvar 21, masa/çalar 22, kule/dış mekân 22, kol 18 (1 cep saati ve
    2 akıllı saatin analog kadranı dahil). Yalnızca açık lisanslı dosyalar alındı (64 CC BY-SA, 11 CC BY,
    6 kamu malı, 2 CC0; NC/ND lisanslılar alınmadı). Saat çevresinden kare kırpıldı, uzun kenar ≤1024 px,
    yeniden kodlandı (EXIF yok). Yüz, kişi adı ya da telefon numarası içeren görüntüler alınmadı.
  - **Takımın telefon çekimleri (11):** eğitimde hiç kullanılmamış 5 farklı saatin (4 duvar saati, 1 kol
    saati) 19.12.2026'da çekilmiş fotoğrafları (`telefon-duvar_*`, `telefon-kol_*`). Etiketler, model
    sonuçlarına bakılmadan görüntüden okunarak yazıldı.
  - Her dosyanın kaynağı, yazarı, lisansı ve yapılan düzenleme [`test-seti/kaynaklar.csv`](test-seti/kaynaklar.csv)
    dosyasındadır. Wikimedia görüntüleri repo lisansına (MIT) değil **kendi lisanslarına** tabidir.
  - Biçim: Regresyon test seti biçimi ([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)):
    `test-seti/etiketler.csv` (`dosya_adi,deger`; `deger` = 12:00'dan itibaren dakika, 0–719) ve
    görüntüler `test-seti/ornekler/` altında. Dosya adının `_` öncesi saat türünü belirtir
    (ör. `duvar_001.jpg`); tür bazında doğruluk buna göre raporlanır.
  - Eğitim verisinden ayrılma: Wikimedia görüntüleri 6.303 eğitim, doğrulama ve eski test görüntüsüyle
    karşılaştırıldı; TickTockVQA eğitim kümesindekiyle aynı fiziksel saati gösteren 2 görüntü çıkarıldı.
    Telefon çekimlerindeki saatlerin hiçbiri eğitimdeki takım fotoğraflarında yer almaz. Daha önce test
    seti olarak hazırlanan 112 telefon fotoğrafı eğitime/doğrulamaya aktarıldığı için test setinden
    tamamen çıkarılmıştır. Sentetik görüntü kullanılmadı.
  - Bilinen zayıflıklar: Test etiketlerini yapay zekâ aracı (Claude Code) görüntülere bakarak okudu; Wikimedia etiketlerinde yalnızca modelin
    yanıldığı görüntüler ikinci kez kontrol edildi (3 etiket düzeltildi, 3 belirsiz görüntü çıkarıldı),
    bu skoru bir miktar yukarı çekmiş olabilir. Telefon çekimlerinin hepsi 4:50–5:02 arasını gösterir.
- **Eğitim süreci:** Model tamamen sıfırdan eğitildi (ince ayar yok). Ortam: Windows dizüstü bilgisayar,
  NVIDIA RTX 5070 Laptop GPU, PyTorch. **20.000 adım**, yaklaşık **75 dakika**. Ayarlar: toplu boyut 128,
  AdamW (öğrenme oranı 2e-3, ağırlık azaltma 1e-4), OneCycle öğrenme oranı zamanlaması, karışık duyarlık
  (AMP). Kayıp: sin/cos hedeflerine ağırlıklı ortalama kare hata (yelkovan bileşenleri 1,5 kat ağırlıklı,
  çünkü dakika hatası doğrudan metriğe yansır). Doğrulamada en iyi sonucu veren ağırlıklar saklandı.
  ```bash
  cd training
  python egit.py --mimari sifirdan-genis --adim 20000 --cikti calismalar/sifirdan-genis \
      --ek-gercek <ticktock-kesitleri> --ek-oran 0.35 --kararlar <kararlar.json> --disla <dogrulama-idleri.json> \
      --ek-telefon <telefon-fotograflari> --telefon-oran 0.15 --gercek <dogrulama-kumesi>
  ```
- **Hızlandırıcıya derleme:** `training/derle.py`, x86 Ubuntu 22.04 (WSL2) üzerinde
  **edgeai-tidl-tools 11_00_06_00** ile, SOC `am67a` için. Ayarlar: `tensor_bits: 8` (8-bit nicemleme),
  64 kalibrasyon karesi (32 sentetik + 32 gerçek doğrulama görüntüsü) ve 5 kalibrasyon yinelemesi,
  `advanced_options:c7x_firmware_version: "11_00_00_00"` (kartta yüklü C7x firmware sürümü; resmî forum
  yanıtına göre, community.t3gemstone.org/t/984). Derlemeden sonra aynı doğrulama kümesi bilgisayarda hem
  float (CPU) hem 8-bit TIDL benzetiminde çalıştırılıp hata karşılaştırılır.
  ```bash
  source ~/tidl-ortam.sh
  python derle.py --onnx calismalar/sifirdan-genis/saat.onnx --cikti ../model --gercek <dogrulama-kumesi>
  ```
- **Hızlandırıcıda / CPU'da çalışan kısım:** Ağın tamamı tek bir TIDL alt grafiği olarak hızlandırıcıda
  (C7x DSP + MMA) çalışır (`model/artifacts/allowedNode.txt`: 24 düğüm, `onnxrtMetaData.txt`: 1 alt graf).

  | Kısım | Düğümler | Nerede |
  |---|---|---|
  | Normalizasyon | Sub (ImageNet ortalaması; ölçek çarpımı ayrı düğüm değil, dışa aktarımda ilk Conv ile birleşti) | TIDL |
  | Evrişim gövdesi | 9 × Conv (BatchNorm katlanmış) + 9 × ReLU | TIDL |
  | Havuzlama | GlobalAveragePool + Flatten | TIDL |
  | Baş | Gemm + ReLU + Gemm | TIDL |
  | **Toplam** | **24 / 24 düğüm (%100)** | **CPU'da model katmanı yok** |

  CPU'da yalnızca modelin dışındaki işler çalışır: JPEG çözme, ortadan kare kırpma ve 224×224'e
  küçültme (OpenCV), modelin 4 çıktısından saatin çözülmesi (`atan2` + yuvarlama, numpy).
- **Hazır model kullanıldıysa:** Teslim edilen modelde hazır model ya da önceden eğitilmiş ağırlık
  **kullanılmadı**. Karşılaştırma amacıyla denediğimiz (teslim edilmeyen) RegNetX-400MF modeli torchvision'ın
  ImageNet ağırlıklarından (BSD-3-Clause) başlatılmıştı; ayrıntı Sonuçlar bölümündedir.

## Sonuçlar

[`olcum/calistir.py`](../../olcum/) ile `test-seti/` üzerinde elde edilen sonuçlar (`sonuc.json`):

Kartta `sudo python3 olcum/calistir.py --takim son-kargaburunlar` ile ölçüldü (19.12.2026, durum: `basarili`):

| | Değer |
|---|---|
| `dogruluk_5dk_tolerans` | **0,7128** (94 görüntüden 67'si) |
| FPS (yalnız model çıkarımı) | **262,7** |
| Gecikme ortalama / p95 (ms) | **3,81 / 3,93** |
| Medyan mutlak hata (dk) | 1,18 |
| Ortalama mutlak hata (dk) | 28,37 |
| 1 dk / 15 dk toleranslı doğruluk | %43,6 / %73,4 |
| Uçtan uca süre (ön işleme + çıkarım, ms) | 29,0 |

Saat türüne göre 5 dk doğruluğu: duvar %76,2 · masa %77,3 · kule %77,3 · kol %61,1 · telefon-duvar %50
(10 görüntü) · telefon-kol 1/1. Telefon çekimlerinde model iki saatte zorlandı: desenli kadranı, cam
yansıması ve kırmızı saniye ibresi olan bir duvar saatinin 3 fotoğrafının hepsini, süslü çerçeveli bir
başka duvar saatinin de 3 fotoğrafından 2'sini (biri 7 dk hatayla) tolerans dışında okudu.

`fps` ve gecikme yalnızca model çıkarımını (`session.run`) ölçer; ilk 3 çalıştırma ısınma olarak
ölçüme katılmaz. `uctan_uca_ort_ms` ön işleme (kırpma, küçültme) ve çıkarımı birlikte ölçer. Canlı kamera
uygulaması kartta 640×480 görüntüyle saniyede ~15 kare işler (görüntü alma, çıkarım, çizim ve JPEG
yayını dahil; tek bir işlemci çekirdeği kullanır).

### Doğrulama sonuçları (geliştirme sırasında)

Doğrulama kümesi 312 görüntüdür: eğitimden ayrılmış 300 TickTockVQA kesiti + eğitimde hiç kullanılmamış
bir takım kol saatinin 12 fotoğrafı. (Not: doğrulama görüntülerinin bir kısmı 8-bit nicemlemenin
kalibrasyonunda da kullanıldı; bu yalnızca nicemleme aralıklarını etkiler, ağırlıklar bu görüntülerle
eğitilmedi.)

| | Float (CPU, ONNX Runtime) | 8-bit TIDL |
|---|---|---|
| 5 dk toleranslı doğruluk | **%60,6** | **%59,6** |
| Medyan mutlak hata | 1,8 dk | |

8-bit nicemleme doğrulukta yalnızca yaklaşık 1 puanlık kayba yol açtı.

Saat türüne göre 5 dk doğruluğu (float):

| Tür | Doğruluk |
|---|---|
| Duvar saati | %70 |
| Direk / sokak saati | %70 |
| Çalar / masa saati | %67 |
| Grafik (çizim) saat | %67 |
| Kule saati | %65 |
| Kol saati (internet görüntüleri) | %36 |
| Takımın beyaz kol saati (12 fotoğraf) | %25 |

### Hızlandırıcı ve CPU karşılaştırması

Aynı test setinde, aynı kartta (`degerlendir.py` ve `degerlendir.py --cpu`):

| | TIDL (C7x + MMA, 8-bit) | Yalnız CPU (Cortex-A53, float) |
|---|---|---|
| Gecikme ortalama / p95 | **3,81 / 3,93 ms** | 70,69 / 75,38 ms |
| FPS (model çıkarımı) | **262,7** | 14,1 |
| Uçtan uca (ön işleme + çıkarım) | **29,0 ms** | 95,8 ms |
| 5 dk doğruluk | %71,3 | %72,3 |
| Medyan hata | 1,18 dk | 1,21 dk |

Hızlandırıcı model çıkarımını **18,5 kat** hızlandırır. Doğruluk farkı (1 görüntü) 8-bit nicemlemeden
kaynaklanır.

### Karşılaştırılan diğer model (teslim edilmedi)

| Model | Başlangıç | 5 dk doğruluk (float / TIDL) | ONNX boyutu |
|---|---|---|---|
| **SifirdanSaatAgi (teslim)** | rastgele ağırlık | %60,6 / %59,6 | 6,1 MB |
| RegNetX-400MF | torchvision ImageNet ağırlıkları, ince ayar | %65 / %64 | 20 MB |

Aynı veriyle ince ayar yapılan RegNetX-400MF yaklaşık 4 puan daha iyi okudu. Yine de sıfırdan eğittiğimiz
modeli seçtik: **3,3 kat daha küçük, yaklaşık 2 kat daha hızlı**, doğruluk farkı küçük ve model tamamen
takımın kendi çalışmasıdır (hazır ağırlık yok).

### Sınırlamalar

- **Kol saatleri zayıf** (%25–36). Kol saati fotoğrafta küçük ve çoğu zaman ortada olmayan bir alan
  kaplar; ortadan kare kırpma sonrası 224×224'te ibreler birkaç piksele iner. Gelecek çalışma: önce
  saati bulan bir tespit modeli, ardından bu kesiti okuyan iki aşamalı yapı.
- **Akrep belirsizliği:** Saat başına yakın zamanlarda (ör. 2:58 / 3:02) akrep bir saat yanlış okunabilir;
  bu durumda hata ≈60 dk olur.
- **Alışılmadık kadranlar:** Ayna görüntüsü (ters dönen) saatler, tek ibreli ya da ibreleri çok benzer
  saatler, 24 saatlik kadranlar desteklenmez.
- Model saatin fotoğrafın ortasında ve kareyi büyük ölçüde kaplayacak şekilde çekildiğini varsayar.

## Demo videosu

**Video:** https://youtu.be/X2WN6RrjQoQ

Videoda karta takılı USB kamerayla kart üzerinde çalışan `src/kamera_uygulamasi.py` gösterilir: kart
kameradan aldığı her kareyi hızlandırıcıda okur, tahmin edilen ibreleri ve saati görüntünün üzerine çizer
ve bu görüntüyü web sayfası olarak yayınlar. Dizüstü bilgisayar kartı besler, sonuçları ve örnek saatleri
gösterir; çıkarım yapmaz. Ekran düzeni:

- **Sol üst:** kartın yayınladığı canlı sayfa (kameranın gördüğü kare, tahmin edilen ibreler, saat, süre, FPS).
- **Sol alt:** karta bağlı terminal; kartın saniyede bir yazdığı okumalar.
- **Sağ:** USB kameranın doğrultulduğu saat görselleri.

Kameraya ekrandan gösterilen saatler:

- çekim sırasında **rastgele zaman ve kadran üreten** bir web sayfası (bilgisayarda çizilmiş saatler),
- Paint'te çizilmiş saatler,
- telefonda açılmış bir kol saati fotoğrafı,
- `test-seti/` içindeki gerçek saat fotoğraflarından örnekler.

Test setindeki fotoğraflar eğitimde kullanılmadı. Rastgele üretilen saatlerin zamanı önceden belli değildir;
bu, okumanın ezberlenmiş örneklere dayanmadığını gösterir. Videoda fiziksel bir saat okutulmadı, saatler
ekrandan gösterildi.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Sentetik saat üretici, model mimarisi, eğitim, veri inceleme,
TIDL derleme ve kart üzerindeki uygulama bu yarışma süresinde yapılmıştır.

## Kullanılan yapay zekâ araçları

- **Claude Code (Anthropic):** kod yazımı (sentetik veri üretici, eğitim, derleme ve değerlendirme
  betikleri, canlı sunucu), TickTockVQA kesitlerinin ön incelemesi (mahremiyet, okunabilirlik, etiket
  hatası), test setinin derlenmesi ve etiketlerinin okunması, belgelerin (bu README dahil) hazırlanması.
- Kararları (problem seçimi, model seçimi, hangi verinin kullanılacağı) takım verdi; telefon fotoğraflarını
  takım çekti, eğitimdekileri takım etiketledi; yapay zekânın veri inceleme önerileri takım tarafından gözden geçirildi.

## Takım ve lisans

- **Takım:** Son KargaBurunlar
- **Takım Kaptanı:** merenkay
- **Üyeler:** ASKENAR, erbasberat6-oss, keremarshall07
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

  | Ad | Kaynak | Lisans | Kullanım |
  |---|---|---|---|
  | TickTockVQA-segmented (CC BY 4.0 alt kümesi) | [huggingface.co/datasets/monica-sekoyan/TickTockVQA-segmented](https://huggingface.co/datasets/monica-sekoyan/TickTockVQA-segmented) | CC BY 4.0 | Eğitim ve doğrulama verisi |
  | PyTorch | pytorch.org | BSD-3-Clause | Eğitim (bilgisayarda) |
  | torchvision (RegNetX-400MF ImageNet ağırlıkları) | pytorch.org/vision | BSD-3-Clause | Yalnızca teslim edilmeyen karşılaştırma modelinde |
  | ONNX, onnx-simplifier | onnx.ai, github.com/daquexian/onnx-simplifier | Apache-2.0 | ONNX'e aktarma |
  | ONNX Runtime (TIDLExecutionProvider dahil) | onnxruntime.ai, TI | MIT | Kartta çıkarım |
  | edgeai-tidl-tools 11_00_06_00 | github.com/TexasInstruments/edgeai-tidl-tools | BSD-3-Clause | TIDL derleme |
  | NumPy | numpy.org | BSD-3-Clause | Ön/son işleme |
  | OpenCV | opencv.org | Apache-2.0 | Görüntü okuma ve ön işleme |
  | Wikimedia Commons görüntüleri (83 dosya) | commons.wikimedia.org; dosya bazında [`test-seti/kaynaklar.csv`](test-seti/kaynaklar.csv) | CC BY-SA / CC BY / CC0 / kamu malı (dosyaya göre) | Test seti |
  | uvcvideo çekirdek modülü | packages.t3gemstone.org (t3-gem-o1 bsp) | GPL-2.0 | Kartta USB kamera sürücüsü |

### Atıf

Gerçek saat görüntüleri TickTockVQA veri setinden alınmıştır (CC BY 4.0). Görüntüler kırpılmış ve
yeniden boyutlandırılmıştır; mahremiyet, okunabilirlik ve etiket sorunları nedeniyle bir kısmı
çıkarılmıştır. Veri setinin özgün görüntüleri kendi kaynaklarının (CC12M, Visual Genome, COCO 2017,
Open Images) lisans koşullarına tabidir.

> Choi vd., "TickTockVQA", 2026. arXiv:2603.08011. https://arxiv.org/abs/2603.08011
