# Enkaz Altında İnsan ve Arama Kurtarma Ekibi Tespiti (T3 Gemstone O1)

Kart kamerasından alınan görüntüde enkaz altındaki insanları ve mavi kıyafetli arama kurtarma ekibini gerçek zamanlı tespit eden, sıfırdan eğitilmiş YOLOX-s-lite modeli; çıkarımın tamamı T3 Gemstone O1'in TIDL hızlandırıcısında yapılır.

## Problem ve kullanım senaryosu

Deprem gibi afetlerden sonra enkaz altında kalan insanları hızlı bulmak hayat kurtarır. Model, enkaz
sahnesinde görünen insanı (tamamı ya da yalnızca bir kolu, bacağı, başı görünse de) ve mavi üniformalı
arama kurtarma ekibini ayırt eder. Böylece ekipler kendi üyelerini "kazazede" olarak saymadan,
henüz ulaşılmamış kişileri işaretleyebilir.

Çözümün uçta (kart üzerinde) çalışmasının gerekçesi: afet bölgesinde internet ve mobil ağ çoğu zaman
yoktur ya da çok yavaştır; görüntüyü buluta göndermek hem gecikme hem bağlantı riski yaratır. Kart küçük
ve az güç harcar, bir robota, dronea ya da el tipi bir cihaza takılıp internetsiz çalışabilir. Görüntüler
cihazdan çıkmadığı için kişisel veri de dışarı aktarılmaz.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S), soğutucu ile
- **Kamera:** IMX219 kamera modülü, MIPI CSI bağlantısı (`/dev/video-imx219-cam0`, kartın ISP'si ile)
- **Sahne:** Boyalı köpükten yapılmış gri/kırmızı enkaz maketi, insan figürleri ve mavi arama kurtarma figürleri
- Görüntü, isteğe bağlı olarak USB ağı üzerinden tarayıcıdan izlenir (yalnızca izleme; çıkarım kartta yapılır).

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (requirements.txt, apt.txt, varsa model dosyalarının indirilmesi ve kurulum.sh)
# Ek paket, indirme ya da derleme adımı yok: requirements.txt ve apt.txt boş, model/indir.txt ve
# kurulum.sh yok. Derlenmiş TIDL modeli model/ klasöründe hazır.
git clone https://github.com/aligencer450-prog/challenge-01.git
cd challenge-01
pip install -r takimlar/neuacena/requirements.txt

# Uygulamayı çalıştırma (canlı CSI kamera; root ve Edge AI ortamı gerekir)
sudo su
source /opt/t3-edgeai-env
/opt/edgeai-gst-apps/scripts/setup_cameras.sh        # her açılışta bir kez
cd takimlar/neuacena
python3 src/kart_calistir.py --model model --csi imx219 --yayin 8080
# tarayıcıdan izleme: http://<kartın-adresi>:8080   (Ctrl+C ile durur)
# test resimleriyle hız ölçümü: python3 src/kart_calistir.py --model model --resimler test-seti/goruntuler --adet 63

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim neuacena
```

`degerlendir.sh`, `src/degerlendir.py`'yi çalıştırır: modeli TIDL ile `test-seti/` üzerinde çalıştırır,
`$CIKTI_DIZINI/sonuc.json` (metrikler) ve `$CIKTI_DIZINI/tahminler.json` (tüm tespitler) yazar.

## Model

- **Mimari:** YOLOX-s-lite (TI'ın gömülü sistemler için ReLU'lu "lite" YOLOX-s'i), giriş boyutu 640×640, 3 sınıf
- **Model biçimi:** ONNX (IR 9, opset 17) + TIDL için derlenmiş ağ dosyaları (`model/artifacts/`)
- **Model dosyaları:** [`model/`](model/) altında, repo içinde (`model.onnx` 35 MB, `artifacts/subgraph_0_tidl_net.bin` 10,7 MB). `indir.txt` kullanılmıyor.
- **Görev türü:** Nesne tespiti. Kullanılan sınıflar: `arama_kurtarma`, `insan`. Model eğitimde 3 sınıfla (`0 araba`, `1 arama_kurtarma`, `2 insan`) eğitildi; proje araç tespitini kullanmadığı için `araba` çıktısı çıkarımda (hem değerlendirmede hem canlı uygulamada) atılır, model yeniden eğitilmedi.
- **Başarım metriği ve gerekçesi:** Ana metrik **mAP@0.5** (COCO kurallarıyla, 101 noktalı). Görev çok sınıflı nesne tespiti; mAP hem kutunun yerini hem sınıfı birlikte ölçer ve her sınıfı ayrı ortaladığı için sınıf dengesizliğinden (143 arama_kurtarma ve 38 insan kutusu) etkilenmez. IoU eşiği olarak 0.5'in seçilme nedeni: arama kurtarmada asıl önemli olan kişinin bulunması ve doğru sınıflanmasıdır; kısmen gömülü figürlerin kutu sınırları belirsiz olduğu için daha sıkı IoU eşikleri kullanımdaki başarıyı yansıtmaz. Kutu hassasiyetini de görmek için **mAP@0.5:0.95** ek metrik olarak raporlanır. Ayrıca skor ≥ 0.3'te precision/recall, sınıf bazında AP@0.5, FPS ve gecikme `sonuc.json`'a yazılır. mAP hesabı `src/degerlendir.py` içinde kartta ek paket gerektirmeden yapılır; aynı tahminlerde `pycocotools` ile aynı sonucu verdiği doğrulandı.
- **Eğitim verisi:** Roboflow'da hazırlanıp COCO biçiminde dışa aktarılan "SONUN AREFESİ" seti (Roboflow lisansı: Platform Dataset License 1.0). Görseller, Roboflow Universe'teki kullanıma açık setlerden alınan maket/oyuncak figür görüntüleri ile takımın kendi çektiği ve düzenlediği fotoğrafların birleşimidir. İçerik: enkaz maketlerinde insan figürleri, mavi boyalı arama kurtarma figürleri, mavi oyuncak araç ve hiç nesne içermeyen enkaz arka planları. Görüntülerde gerçek kişi yoktur. Eğitim setinde `araba` sınıfı da vardı (aşağıda); bu sınıf teslimde kullanılmaz.

  | Bölüm | Görsel | insan | arama_kurtarma | araba | boş (arka plan) |
  |---|---|---|---|---|---|
  | train | 1542 | 1305 | 626 | 193 | 99 |
  | valid | 262 | 248 | 95 | 8 | 29 |

  Görsel boyutları çoğunlukla 1280×720. Etiketleme Roboflow'da sınırlayıcı kutu (bbox) olarak yapıldı. Takım, eğitimden önce Python ile parlaklık, toz/pus, kısmi görünürlük (yalnız bacak/kol/baş) ve mavi boyama artırımları üretti. Veri seti paylaşılmamaktadır.
- **Test verisi:** [`test-seti/`](test-seti/) — 63 görsel, 181 kutu (arama_kurtarma 143, insan 38), `siniflar.txt`: `0 arama_kurtarma`, `1 insan`, [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)'ndeki nesne tespiti biçiminde (`siniflar.txt`, `goruntuler/*.jpg`, `etiketler/*.txt` YOLO biçimi). Roboflow'da ayrı bir proje ("SON") olarak hazırlanan, eğitim ve doğrulama setleriyle ortak dosyası olmayan görsellerdir. `insan` sınıfının test görselleri bilerek farklı bir alandan seçildi (eğitimde olmayan figür türleri, yakın çekim parçalar, heykel ve maket sahneleri); bu yüzden insan AP'si düşüktür ve modelin genelleme sınırını dürüstçe gösterir. Görsellerde gerçek kişi ya da kişisel veri yoktur. `training/coco_to_testseti.py` ile oluşturuldu; aynı kaynaktaki yalnız araç içeren 9 görsel ve araç kutuları çıkarıldı.
- **Eğitim süreci:** Sıfırdan eğitim, önceden eğitilmiş ağırlık kullanılmadı (`load_from = None`). TI edgeai-tensorlab r11.0 / edgeai-mmdetection, PyTorch 2.7.1 + CUDA 12.8, mmcv 2.2.0, Windows 11 + WSL2 Ubuntu 22.04, NVIDIA RTX 5070 Laptop (8 GB). 150 epoch (son 15 epoch mozaiksiz), batch 8, lr 0.002, AMP; yaklaşık 1 saat 40 dakika. Renk tonu (hue) artırımı kapalı, çünkü arama kurtarma ekibini insandan ayıran ipucu mavi renk. Son epoch (150) kullanıldı. Doğrulama setinde mAP@0.5 0,988, mAP@0.5:0.95 0,839. Betikler ve ayar dosyası [`training/`](training/) altında.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools `11_00_06_00` (Edge AI SDK 11.0 ile uyumlu), `SOC=am67a`, x86 (WSL2 Ubuntu 22.04) üzerinde ONNX Runtime TIDL derleyicisiyle. 8 bit niceleme, algılama başındaki 9 Conv katmanı 16 bit; 25 eğitim görseliyle 25 tekrar kalibrasyon; YOLOX meta mimarisi (`meta_arch_type 6`, `model.prototxt`, skor eşiği 0.05, NMS 0.65). Betik: `training/tidl_derle.py`.
- **Hızlandırıcıda / CPU'da çalışan kısım:** ONNX grafiğinin 269 düğümünün **tamamı tek bir TIDL alt grafiğinde (subgraph_0)**, C7x/MMA hızlandırıcısında çalışır; kutu çözme ve NMS dahil (`model/artifacts/allowedNode.txt`). CPU'da yalnızca resmin okunması, 640'a oranlı küçültme + dolgu (ön işleme) ve sonuçların ölçeklenip mAP'in hesaplanması kalır.
- **Hazır model kullanıldıysa:** Hazır ağırlık kullanılmadı. Mimari tanımı TI edgeai-mmdetection'dan (Apache-2.0 / OpenMMLab mmdetection, Apache-2.0).

## Sonuçlar

`test-seti/` üzerinde (63 görsel, 2 sınıf: arama_kurtarma, insan).

| | Değer |
|---|---|
| mAP@0.5 | 0,594 (float ONNX) · ≈0,61 (TIDL 8 bit, sınıf AP'lerinden) |
| mAP@0.5:0.95 | 0,431 (float ONNX) |
| FPS (kartta, TIDL) | 21,4 (yalnız model) · 18,3 (okuma + ön işleme dahil uçtan uca) |
| Gecikme ortalama (ms, kartta, TIDL) | 46,7 (yalnız model) |

Sınıf bazında AP@0.5: arama_kurtarma 0,995 · insan 0,193 (float ONNX); TIDL 8 bit ile arama_kurtarma 0,996 ·
insan 0,226. `insan` sınıfının düşük olmasının nedeni test görsellerinin bilerek eğitimde olmayan figür
türlerinden seçilmesidir (bkz. Test verisi); arama kurtarma ekibi neredeyse hatasız bulunur.

Hız değerleri kartta TIDL hızlandırıcısıyla ölçüldü. Sınıf AP'leri derlenen TIDL ağının x86 emülasyonuyla
(kartla aynı sayısal sonucu verir) ölçüldü; 8 bit niceleme mAP@0.5'i düşürmedi. Kesin değerler
`olcum/calistir.py` çıktısındaki `sonuc.json`'dadır.

## Demo videosu

YouTube: https://www.youtube.com/watch?v=_kCfvE_fpYg (aynı bağlantı başvuru formunda da paylaşılmaktadır).

Video, kartın, kameranın ve köpük enkaz
düzeneğinin canlı ve kesintisiz çalışmasını gösterir. Demo sahnesi eğitim ve test görsellerinden ayrı
bir oturumda, farklı bir düzenekte çekildi; eğitim ya da test için demo videosundan kare alınmadı.
Demoda yalnızca `arama_kurtarma` ve `insan` gösterilir; modelin `araba` çıktısı atılır.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): veri seti denetimi, eğitim/derleme adımlarının planlanması, betiklerin
(`src/`, `training/`) ve bu README'nin yazımında yardımcı olarak kullanıldı. Veri toplama, etiketleme,
eğitim, kartta deneme ve demo çekimi takım tarafından yapıldı.

## Takım ve lisans

- **Takım:** NeüAcena
- **Takım Kaptanı:** aligencer450-prog
- **Üyeler:** aligencer450-prog, atahanbgc, necatiozturk-sketch, emreogz1312, cenkokaracolak-ai
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

  | Ad | Kullanım | Lisans |
  |---|---|---|
  | [TI edgeai-tensorlab](https://github.com/TexasInstruments/edgeai-tensorlab) (edgeai-mmdetection, edgeai-mmdeploy, torchmodelopt) r11.0 | YOLOX-s-lite mimarisi, eğitim, ONNX dışa aktarma | Apache-2.0 / BSD-3-Clause (alt projelerin LICENSE dosyaları) |
  | [OpenMMLab mmdetection 3.3.0](https://github.com/open-mmlab/mmdetection), mmcv 2.2.0, mmengine 0.10.7 | eğitim altyapısı | Apache-2.0 |
  | [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | model mimarisi (fikir) | Apache-2.0 |
  | [TI edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools) 11_00_06_00 | TIDL derleme | BSD-3-Clause (TI) |
  | PyTorch 2.7.1 | eğitim | BSD-3-Clause |
  | ONNX / ONNX Runtime (TI TIDL sürümü, t3-onnxruntime) | çıkarım | Apache-2.0 / MIT |
  | OpenCV | görüntü okuma, kamera | Apache-2.0 |
  | NumPy | hesaplama | BSD-3-Clause |
  | Roboflow Universe açık setleri + takımın kendi fotoğrafları (Roboflow projesi "SONUN AREFESİ") | eğitim verisi | Platform Dataset License 1.0 (Roboflow); kaynak setlerin kendi lisansları |
