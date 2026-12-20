# Gallipoli-Gemstone · Tek kameradan metrik derinlik ve haritalama

Bir kara aracının yalnızca RGB kamerayla çevresinin metrik derinliğini çıkarmasını sağlayan, kendi ortamımızın
verisiyle ince ayarlanmış ve T3 Gemstone O1'in hızlandırıcısında çalışan FastDepth modeli; bu derinlikten engel
haritası üreten yazılımla birlikte.

| | Orijinal FastDepth | **Gallipoli Fine-Tune** |
|---|---|---|
| Ortalama göreli hata (AbsRel, düşük iyi) | 0,482 | **0,171** |
| Ortalama mutlak hata | 1,84 m | **0,50 m** |
| RMSE | 2,12 m | **0,70 m** |
| δ1 (yüksek iyi) | 0,109 | **0,800** |

Kartta model süresi kare başına yaklaşık 17,2 ms; 84 katmanın tamamı hızlandırıcıda. Ölçüm ayrıntıları ve
sınırlar [Sonuçlar](#sonuçlar) bölümünde.

## Problem ve kullanım senaryosu

Bina içinde dolaşan düşük maliyetli bir kara aracının engelleri görmesi ve harita çıkarabilmesi için çevresindeki
mesafeleri metre cinsinden bilmesi gerekir. Derinlik kameraları ve LiDAR bu bilgiyi doğrudan verir ama pahalıdır.
Ucuz bir RGB kamera ve 4 TOPS'luk bir kart yeterli olursa sistemin maliyeti ciddi ölçüde düşer.

Tek kameradan derinlik tahmininin iki temel zorluğu var:

- **Ölçek belirsizliği:** Tek görüntüde bir nesnenin küçük mü yoksa uzak mı olduğu ayırt edilemez. Model ölçeği
  eğitim verisinden öğrenir; farklı ortamda bu ölçek kayar.
- **Alan farkı:** Hazır veri setleriyle eğitilen modeller kendi ortamımızın ışığına, malzemesine ve sahne düzenine
  iyi genellemeyebilir.

Çözümümüz, hedef ortamdan alınan kısa bir kayıtla (yaklaşık 1.500 kare) ince ayar yapmak.

Hesabın kart üzerinde (uçta) yapılmasının gerekçeleri:

- **Gecikme:** Araç hareket ederken engel bilgisi beklenemez; görüntüyü sunucuya gönderip sonucu beklemek gecikmeyi
  ağın durumuna bırakır.
- **Bağlantı:** Bina içinde, koridorda ve bodrumda kablosuz ağ güvenilir değildir. Sistem internetsiz çalışır.
- **Gizlilik:** Ham görüntü cihazdan çıkmaz.

## Donanım düzeneği

| Bileşen | Model | Görevi |
|---|---|---|
| Hesaplama kartı | T3 Gemstone O1 (TI AM67A, C7x DSP + MMA, 4 TOPS) | Derinlik modelini çalıştırma |
| Kamera | Intel RealSense D435i (USB 3) | RGB girdi. Derinliği yalnızca eğitim verisi ve doğrulama referansı olarak kullanılır |
| Eğitim bilgisayarı | Dizüstü, NVIDIA RTX 3050 6 GB | İnce ayar ve TIDL derlemesi |

Model çalışırken D435i'nin derinliğini **görmez**; yalnızca RGB görüntüyü alır. RGB ve referans derinlik aynı
cihazdan, aynı anda ve hizalı geldiği için karşılaştırma piksel piksel yapılabilir.

Kamera kayıtları ekibin düzeneğiyle alınmıştır. Karta yarışmanın sağladığı uzaktan erişimle bağlanılmış, kayıtlar
karta aktarılarak çıkarım kartta yapılmıştır.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır. Model ve TIDL derlemesi repodadır;
ayrıca bir indirme gerekmez.

```bash
# Kurulum (kartta, takım klasöründe)
pip install -r requirements.txt

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim gallipoli-gemstone
```

Diğer komutlar (kartta takım klasöründen; TIDL root yetkisi ve `/opt/t3-edgeai-env` ortamını ister):

```bash
# Saf çıkarım hızı: hızlandırıcı ve yalnız CPU
python3 -m src.hiz_testi
python3 -m src.hiz_testi --cpu

# Kayıtlı RGB-D klasörüyle demo: RGB | model derinliği | D435i referansı | engel haritası
python3 -m src.canli --kayit kayitlar/seq01 --video demo.mp4 --cikti cikti/seq01

# Canlı D435i ile kayıt ve demo (ek paket ister)
pip install -r requirements-demo.txt
python3 -m src.kaydet --cikti kayitlar --sure 60 --her 3
python3 -m src.canli --video demo.mp4 --cikti cikti/canli
```

`requirements.txt` içinde numpy ve onnxruntime **bilerek yok**: referans ortamın TIDL destekli onnxruntime'ı
kullanılır; PyPI sürümü kurulsa onu gölgeler ve hızlandırıcı kullanılamazdı.

Bilgisayarda (Python 3.10, TIDL olmadan, CPU ile) deneme:

```bash
python3.10 -m venv .venv && . .venv/bin/activate
pip install -r requirements-gelistirme.txt
python3 -m pytest src/testler
CIKTI_DIZINI=/tmp/gg-cikti bash degerlendir.sh
```

| Yol | Görev |
|---|---|
| `src/derinlik.py` | Model oturumu (TIDL, yoksa CPU), ön/son işleme, derinlik metrikleri |
| `src/degerlendir.py` | `degerlendir.sh`'ın çağırdığı değerlendirme; `sonuc.json` |
| `src/hiz_testi.py` | Saf çıkarım hızı |
| `src/odometri.py`, `src/fuzyon.py` | ORB + PnP odometri; 5 cm voksel harita ve 2B engel haritası |
| `src/canli.py`, `src/kaydet.py` | Demo ve D435i kaydı (değerlendirmede kullanılmaz) |
| `training/README.md` | İnce ayar ve TIDL derleme adımları |
| `docs/kararlar.md` | Tasarım kararları ve varsayımlar |

## Model

- **Mimari:** FastDepth (MobileNet kodlayıcı, derinlemesine ayrılabilir evrişimli hafif kod çözücü), giriş 224×224.
  Katmanlar: Conv 38, Clip 27, Relu 11, Resize 5, Add 3.
- **Model biçimi:** ONNX, opset 11. Giriş [1, 3, 224, 224] float32 RGB, 0-1 aralığında; çıkış metre cinsinden derinlik.
  Görüntü ortadan 4:3 kırpılıp 224×224'e küçültülür (eğitimdeki işlemin aynısı).
- **Model dosyaları:** `model/fastdepth_gallipoli_ft.onnx` (5,4 MB) ve `model/tidl_artifacts/` (TIDL derlemesi).
- **Görev türü:** Tek görüntüden metrik derinlik tahmini (piksel bazında regresyon).
- **Başarım metriği ve gerekçesi:** **AbsRel**: her pikselde |tahmin − gerçek| / gerçek, sonra ortalama. 0,17 ortalama
  %17 hata demektir. Engelden kaçınmada 1 m'deki 30 cm'lik hata, 5 m'deki aynı hatadan çok daha önemlidir; göreli hata
  bunu yansıtır. RMSE ve MAE metre cinsinden hatayı, δ1 tahminin gerçeğe 1,25 kat içinde kaldığı piksel oranını verir.
  Ölçek düzeltmesi (medyan hizalama) **yapılmaz**; modelin doğrudan metrik çıktısı ölçülür. Yalnızca 0,15-6 m
  arasında geçerli referans pikselleri sayılır.
- **Eğitim verisi:**

  | | 1. aşama: genel iç mekân | 2. aşama: hedef ortam |
  |---|---|---|
  | Başlangıç | Orijinal FastDepth (NYU Depth v2 ile eğitilmiş) | 1. aşamanın çıktısı |
  | Veri | OpenLORIS-Scene: ofis, kafe, ev, koridor; 16 dizi, 12.267 kare | Kendi laboratuvarımızdan 2 D435i kaydı, 1.466 kare |
  | Doğrulama | Eğitimde olmayan 3 OpenLORIS dizisi, 2.620 kare | Laboratuvar ve koridor kayıtları, 373 kare |

  Etiket, D435i'nin RGB'ye hizalanmış derinliğidir; elle etiketleme yoktur. OpenLORIS verisi repoda dağıtılmaz.
- **Test verisi:** **GEÇİCİ:** 8 yapay sahne (640×480) vardır; yalnızca değerlendirme hattını denemek içindir ve modelin başarımını
  göstermez.
  Biçim: `girdi/<ad>.png` (8 bit RGB) ve aynı boyutta `hedef/<ad>.png` (16 bit, milimetre, 0 = ölçüm yok).
  Derinlik için standart bir biçim olmadığından
  [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)
  içindeki "Görüntü iyileştirme" düzeni kullanıldı.
- **Eğitim süreci:** Yalnızca ince ayar yapıldı. Kayıp: geçerli pikseller üzerinde logaritmik derinliğin L1 farkı; Adam,
  karışık hassasiyet. Öğrenme oranı 1. aşamada 1×10⁻⁴, 2. aşamada 5×10⁻⁵. 2. aşama 10 epoch, RTX 3050'de epoch başına
  yaklaşık 7 saniye. Adımlar: [training/README.md](training/README.md).
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00 ile x86 bilgisayarda, **16 bit**. 8 bit denemesinde derleyici
  2 saati aşkın süre `TIDL_convert8bitLayersTo16Bit` adımında takıldı; 16 bit saniyeler içinde bitti.
- **Hızlandırıcıda / CPU'da çalışan kısım:**

  | Modül | Nerede |
  |---|---|
  | FastDepth'in tamamı (84/84 katman, tek alt grafik) | **C7x-MMA (TIDL)** |
  | Kırpma, küçültme, ölçekleme; çıktının büyütülmesi | A53 CPU (OpenCV/numpy) |
  | Odometri, voksel füzyonu, engel haritası | A53 CPU (OpenCV/numpy) |

  TIDL yoksa model CPU'da çalışır; kullanılan sağlayıcı `sonuc.json` içinde `ek_metrikler.tidl` (1/0) olarak yazılır.
- **Hazır model kullanıldıysa:** FastDepth (Wofk ve diğ., ICRA 2019, MIT lisansı). ONNX sürümü PINTO_model_zoo #146'dan
  alındı (MIT lisansı) ve yukarıdaki iki aşamada ince ayarlandı.

## Sonuçlar

### Kartta hız

| | Değer |
|---|---|
| Model süresi (TIDL, 16 bit) | yaklaşık 17,2 ms (yaklaşık 58 FPS) |
| Uçtan uca video işleme (okuma, ön/son işleme, çizim dahil) | yaklaşık 6 FPS |

Aradaki fark kartın CPU'sunda Python ile yapılan işlemlerden gelir.
Yalnız CPU ile hız karşılaştırması ölçülmedi; `python3 -m src.hiz_testi --cpu` ile alınabilir.

### Doğruluk

Laboratuvar ve koridorda çekilen, eğitime girmeyen iki kaydın 373 karesinde, bilgisayardaki ONNX modeliyle ölçüldü.
"İdeal ölçek", her kare için kusursuz bir ölçek düzeltmesi yapılsaydı elde edilecek sonuçtur.

| Model | AbsRel | RMSE (m) | δ1 | RMSE, ideal ölçek (m) | δ1, ideal ölçek |
|---|---|---|---|---|---|
| Orijinal FastDepth | 0,482 | 2,116 | 0,109 | 1,135 | 0,632 |
| **Gallipoli Fine-Tune** | **0,171** | **0,704** | **0,800** | 0,677 | 0,846 |

İnce ayarlı modelin ham hâli, orijinal modelin ideal ölçekli hâlinden de iyi: ince ayar yalnızca ölçeği değil,
sahnenin yapısını da daha doğru öğretti. Ölçek çarpanının (gerçek ÷ tahmin) medyanı orijinal modelde yaklaşık
1,6-1,8 iken Gallipoli Fine-Tune'da 1,01.

Demo sürüşünün kaydında (554 kare) iyileşme daha küçük ama aynı yönde:

| Model | AbsRel | RMSE (m) | δ1 |
|---|---|---|---|
| Orijinal FastDepth | 0,382 | 1,80 | 0,19 |
| **Gallipoli Fine-Tune** | **0,245** | **1,26** | **0,57** |

![Koridor örneği: RGB, iki modelin tahmini, D435i ve hata haritaları](docs/ornek_koridor_1.jpg)

![Camlı bölme örneği](docs/ornek_koridor_2.jpg)

![Demo sürüşünden örnek](docs/ornek_demo.jpg)

Bir test kaydında hatanın zamana göre değişimi ("ft4", Gallipoli Fine-Tune'un çalışma adıdır):

![Kare kare RMSE, mutlak hata ve ölçek çarpanı](docs/kare_kare_hata.jpg)

### Sınırlar

- **1 m'den yakın:** İki modelde de hata çok yüksek (AbsRel 1,0-1,3). Engelden kaçınma için en kritik aralık bu;
  ileride 8×8 bölgeli bir ToF sensörü eklemeyi planlıyoruz.
- **Cam ve karanlık:** Model camı duvar gibi görüyor; çok karanlık karelerde uzaklık hatalı.
- **Aynı bina:** Test ve eğitim kayıtları farklı ama aynı binada alındı. Başka bir binada genelleme ölçülmedi.
- **Epoch seçimi:** 2. aşamada en iyi epoch test kayıtlarındaki sonuca göre seçildi; sonuç bir miktar iyimser olabilir.
  Son epoch ile en iyi epoch neredeyse aynıydı (0,166 / 0,165).
- **16 bit derlemenin doğruluğa etkisi** 373 karelik kayıtta henüz ölçülmedi.
- **Haritalama:** Odometri ve harita kodu yapay bir sahnede, bilinen pozlarla test edildi. Model derinliğiyle üretilen
  haritanın doğruluğu gerçek ortamda ve kartta henüz ölçülmedi.

## Demo videosu

[YouTube: Gallipoli-Gemstone demo videosu](https://www.youtube.com/watch?v=DWm7Y80xoY0)

Videonun ilk 8 saniyesinde ölçüm sonuçlarımızdan dört görsel (aşağıdaki [Sonuçlar](#sonuçlar) bölümündekiler) yer alır.
Ardından gelen demo sürüşünün panellerinde RGB görüntü, kartta çalışan iki modelin (Gallipoli Fine-Tune, videodaki adıyla "ft4", ve orijinal FastDepth)
tahmini, D435i'nin ölçtüğü referans derinlik ve aracın dış çekimi yan yana görülür. Panellerdeki ~58 FPS yalnızca model
süresidir; uçtan uca işleme yaklaşık 6 FPS'tir. Demo sürüşünün kareleri eğitimde kullanılmadı, ancak kayıt eğitim
verisiyle aynı binada alındı.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

Yarışma süresinde yapılanlar: FastDepth'in iki aşamalı ince ayarı ve hedef ortam verisinin toplanması, modelin 16 bit
TIDL ile O1'in hızlandırıcısına uyarlanması, D435i referansıyla ölçüm ve hata analizi, değerlendirme, odometri ve
haritalama yazılımı.

## Kullanılan yapay zekâ araçları

- **Claude Code (Anthropic):** `src/` altındaki değerlendirme, derinlik çıkarımı, odometri, harita, kayıt ve demo
  kodlarının ve birim testlerinin yazımı; bu README'nin ve `docs/` belgelerinin, ekibin ölçüm raporundan derlenmesi.
- Başka bir yapay zekâ aracı kullanılmadı.

## Takım ve lisans

- **Takım:** gallipoli-gemstone
- **Takım Kaptanı:** EyupEfeAslan2
- **Üyeler:** EyupEfeAslan2, fridayali
- **Danışman:** var
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

  | Ad | Kullanım | Lisans | Bağlantı |
  |---|---|---|---|
  | FastDepth | Temel model | MIT | https://github.com/dwofk/fast-depth |
  | PINTO_model_zoo #146 | FastDepth'in ONNX sürümü | MIT | https://github.com/PINTO0309/PINTO_model_zoo |
  | NYU Depth Dataset V2 | Orijinal FastDepth'in eğitim verisi (biz kullanmadık) | Açık bir lisans belirtilmemiş | https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html |
  | OpenLORIS-Scene | 1. aşama ince ayar verisi; repoda dağıtılmaz | CC BY-ND 4.0 | https://lifelong-robotic-vision.github.io/dataset/scene |
  | onnx2torch | ONNX modelin PyTorch'a çevrilmesi (eğitimde) | Apache 2.0 | https://github.com/ENOT-AutoDL/onnx2torch |
  | PyTorch | İnce ayar (eğitimde) | BSD 3-Clause | https://github.com/pytorch/pytorch |
  | TI edgeai-tidl-tools | TIDL derlemesi | TI Text File License (yalnızca TI cihazlarıyla kullanım) | https://github.com/TexasInstruments/edgeai-tidl-tools |
  | ONNX Runtime (TI sürümü dahil) | Çıkarım | MIT | https://github.com/microsoft/onnxruntime |
  | OpenCV (opencv-python-headless) | Görüntü işleme, odometri | Apache 2.0 | https://github.com/opencv/opencv-python |
  | NumPy | Sayısal hesap | BSD 3-Clause | https://numpy.org |
  | Intel RealSense SDK (pyrealsense2) | D435i kaydı; `src/kaydet.py` ve `src/canli.py` `align-depth2color.py` örneğine dayanır | Apache 2.0 | https://github.com/realsenseai/librealsense |
  | onnx, pytest | Testler (yalnızca geliştirme) | Apache 2.0, MIT | https://github.com/onnx/onnx, https://pytest.org |

FastDepth: D. Wofk, F. Ma, T.-J. Yang, S. Karaman, V. Sze, "FastDepth: Fast Monocular Depth Estimation on Embedded
Systems", ICRA 2019. OpenLORIS-Scene: X. Shi ve diğ., ICRA 2020.
