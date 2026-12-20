# SkyGuard-RL · Uçta İHA ve Kuş Tespiti

T3 Gemstone O1 üzerinde, kamera görüntüsünde ve video dosyalarında İHA (drone) ve kuşları tespit edip takip eden YOLOv8n tabanlı bir sistem. Model kartın C7x hızlandırıcısında TIDL ile 8 bit çalışır: test setinde 33,6 kare/sn, model süresi 12,4 ms. Ayrıntılar **Sonuçlar** bölümündedir.

## Problem ve kullanım senaryosu

Havalimanı, enerji tesisi, cezaevi ve askeri bölge çevresinde izinsiz İHA uçuşları ciddi bir güvenlik riskidir. Gökyüzünde küçük bir İHA'yı kuştan ayırmak hem insan gözü hem de basit hareket algılayıcılar için zordur; kuşlar sürekli yanlış alarm üretir. SkyGuard-RL, kameradan gelen her karede İHA'ları ve kuşları ayrı sınıflar olarak tespit eder, her nesneyi kimlik vererek takip eder ve İHA görüldüğünde uyarı verir. Uzaktaki hedef tek karede birkaç düzine pikseldir ve görünüşü belirsizdir; bu yüzden karar, nesnenin **nasıl hareket ettiğiyle** de desteklenir: kuş kanat çırpar ve havada duramaz, İHA ise katı gövdelidir, havada asılı kalabilir, yerinde iner-çıkar ve sağa-sola kayıp aniden geri döner.

Uçta çalışmanın gerekçesi:

- **Gecikme:** Uyarının saniyeler değil milisaniyeler içinde üretilmesi gerekir; görüntüyü buluta göndermek gecikmeyi ve bağlantı kopmasına karşı kırılganlığı artırır.
- **Bağlantısız sahalar:** Kırsal tesis sınırları ve sınır hatlarında güvenilir internet yoktur.
- **Gizlilik ve bant genişliği:** Sürekli video akışı yerine yalnızca tespit sonucu (alarm, kutu) iletilir.
- **Maliyet ve güç:** Bir kamera + O1 kartı, düşük güçle çok noktaya dağıtılabilen bir algılayıcı düğümüdür.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S, 2× C7x DSP + MMA, 4 GB RAM)
- **Kamera:** Logitech HD Pro Webcam C920 (USB UVC, kartta `/dev/video2`, 1280×720). Kod Raspberry Pi Camera v2'yi (IMX219, MIPI CSI, `tiovxisp` ile) de destekler.
- **Bağlantı:** Kart bilgisayara USB ile bağlanır (`192.168.7.2`); sonuç görüntüsü tarayıcıdan MJPEG olarak izlenir (`http://192.168.7.2:8080/`).
- Uygulama, kayıtlı video dosyasını da kaynak olarak kabul eder (geliştirme ve tekrar üretilebilir deneme için).

![Düzenek: T3 Gemstone O1, USB kamera ve bilgisayar](docs/duzenek.jpg)

Logitech C920 USB kamerayla (`/dev/video2`, 1280 × 720) canlı çalışma sırasında web arayüzü:

![Web arayüzü: C920 canlı görüntüsünde İHA tespiti](docs/arayuz-kamera.png)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek paket gerekmez (numpy, OpenCV ve TIDL'li onnxruntime Edge AI paketiyle gelir).
# Model ve derlenmiş TIDL dosyaları repodadır (model/). Root olmadan çalıştırılırsa
# TIDL açılamaz ve kod kendiliğinden CPU'ya geçer.
git clone https://github.com/dilaOzby/challenge-01.git && cd challenge-01

# Canlı uygulama (root gerekir: TIDL hızlandırıcısı)
sudo su
source /opt/t3-edgeai-env
python3 takimlar/skyguard-rl/src/skyguard/canli.py --kaynak usb          # USB kamera
python3 takimlar/skyguard-rl/src/skyguard/canli.py --kaynak imx219       # MIPI CSI kamera
python3 takimlar/skyguard-rl/src/skyguard/canli.py --kaynak ucus.mp4 --kaydet cikti.mp4   # video dosyası
python3 takimlar/skyguard-rl/src/skyguard/canli.py --kaynak kus.mp4 --hizli --ozellik-csv kus.csv   # hareket özelliklerini ölç
# --takipsiz: takibi kapatıp yalnız tek kare tespiti gösterir
# Görüntü: tarayıcıda http://192.168.7.2:8080/

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim skyguard-rl
```

Modeli yeniden eğitmek ve derlemek için (Google Colab, A100). Teslim edilen ReLU'lu model şu adımlarla üretilir:

1. `python3 training/veri_hazirla.py --kaynak <ham veri> --cikis <veri>`: ana veri setinin sınıf ve kutu düzeltmeleri.
2. `training/SkyGuard_Egitim.ipynb`: 1. aşama, COCO ön-eğitimli `yolov8n.pt`'den ince ayar (640 piksel, 100 epoch); çıktı `runs/skyguard/weights/best.pt`.
3. `python3 training/ince_ayar_owl.py --videolar <kendi videolarımız> --veri <veri> --baslangic runs/skyguard/weights/best.pt`: 2. aşama, kare çıkarma, OWLv2 ile otomatik etiketleme ve kendi videolarımızla ince ayar; çıktı `runs/skyguard_ince/weights/best.pt` (SiLU'lu öğretmen model).
4. `python3 training/egit_relu.py --veri <veri> --videolar <kendi videolarımız> --ogretmen runs/skyguard_ince/weights/best.pt`: 3. aşama, ReLU ile yeniden eğitim (416 piksel, 60 epoch).
5. `python3 training/onnx_kes.py --pt runs/skyguard_relu/weights/best.pt --cikis model --boyut 416`: tespit başlığından kesme ve TIDL'e uygun hale getirme.
6. `python3 training/tidl_derle.py --model model --kalibrasyon <kareler> --kare 40 --yineleme 12 --bit 8`: AM67A için 8 bit TIDL derlemesi (`c7x_firmware_version 11_00_00_00`, `add_data_convert_ops` kapalı).

Not: `ince_ayar_owl.py` ve `egit_relu.py`, Colab'da çalıştırdığımız adımları tek betikte toplar; betikler bu haliyle baştan sona yeniden çalıştırılmadı.

## Model

- **Mimari:** YOLOv8n (3,0 M parametre), bütün etkinleştirmeleri ReLU (özgün SiLU yerine, bkz. Sonuçlar › Hızlandırıcı), giriş 416×416 RGB. Tespit başlığının son evrişimlerinden kesilmiştir: model 3 ölçek × (64 kanallı DFL kutu çıktısı + 2 kanallı sınıf çıktısı) = 6 tensör üretir.
- **Model biçimi:** ONNX + TIDL derlenmiş dosyaları (`model/artifacts/`)
- **Model dosyaları:** `model/` altında (`skyguard_yolov8n_kesik.onnx`, `artifacts/`, `siniflar.txt`, `model_bilgi.json`)
- **Görev türü:** Nesne tespiti, 2 sınıf: `drone`, `bird`
- **Başarım metriği ve gerekçesi:** **mAP@0.5.** Görevin iki ayrı başarısızlık türü vardır: İHA'yı kaçırmak (güvenlik açığı) ve kuşu İHA sanmak (yanlış alarm). mAP, her sınıf için kesinlik-geri çağırma eğrisinin tamamını özetler; böylece tek bir skor eşiğine bağlı kalmadan iki hatayı birlikte ölçer ve sınıf ortalaması sayesinde az örnekli sınıfı ezdirmez. Gökyüzündeki hedefler çoğu zaman birkaç düzine piksel büyüklüğündedir; bu boyutta kutu sınırlarındaki birkaç piksellik etiket belirsizliği yüksek IoU eşiklerini anlamsız biçimde cezalandırır, bu nedenle ana metrik IoU 0,5'tir. Ek olarak mAP@0.5:0.95, 0,25 eşiğindeki kesinlik/geri çağırma ve sınıf bazlı AP de `sonuc.json`'a yazılır.
- **Eğitim verisi (ana veri seti):** "YOLO-based Segmented Dataset for Drone vs. Bird Detection for Deep and Machine Learning Algorithms" (Srivastav, Shandilya, Datta, Yemets, Nagar; Mendeley Data, DOI 10.17632/6ghdz52pd7, CC BY 4.0). 42 farklı drone ve kuş videosundan çıkarılmış 20.925 görüntü (640×640 JPEG), YOLO biçiminde kutu etiketleri; train (18.323) / valid (1.740) / test (889) bölümleri. Veri setinin etiket dosyalarında iki sorun vardır ve `training/veri_hazirla.py` ile düzeltilmiştir: (1) kuş görüntülerinin büyük çoğunluğu da `0` sınıf numarasıyla etiketlenmiştir; sınıf, veri setinin dosya adı düzeninden (`B…` = kuş, `D…` = drone) alınır; (2) satırların yaklaşık %45'i kutu değil segmentasyon çokgenidir; çokgenler onları kapsayan kutuya çevrilir. Arşivdeki iki kopyadan büyük olanı (18.323 eğitim görüntüsü) kullanılır. Sonuç: eğitimde 23.710 kuş ve 35.227 drone kutusu.
- **Eğitim verisi (kendi videolarımız):** Takımın çektiği 16 İHA videosu. 14'ü eğitimde kullanıldı; 2'si (`IMG_6615*`, `bb170510*`) genelleme denemesi için ayrıldı ve eğitime girmedi. Kareler otomatik olarak sözde etiketlendi: 2. aşamada video başına en fazla ~60 kare (en az 0,5 sn arayla) OWLv2 ile (`training/ince_ayar_owl.py`), 3. aşamada 0,3 sn arayla alınan kareler SiLU'lu öğretmen modelle (`training/egit_relu.py`). Bu videolarda **yalnız İHA** vardır, kuş yoktur; bütün kutular `drone` sınıfındadır.
- **Test verisi:** `test-seti/`, veri setinin eğitim ve doğrulamada hiç kullanılmayan **test** bölümünden sınıf dengeli seçilmiş 300 görüntüdür (`training/test_seti_hazirla.py`, tohum 42). Biçim: Test Seti Biçimleri › Nesne tespiti (YOLO etiketleri). Veri seti video karelerinden oluştuğu için test bölümü eğitimle benzer sahneler içerebilir; bu nedenle modelin genelleme yeteneği ayrıca eğitimde hiç görülmemiş yeni videolar ve canlı kamera ile demo videosunda gösterilir.
- **Eğitim süreci:** Google Colab Pro, NVIDIA A100. Üç aşama:
  1. **Ana veri setinde ince ayar:** COCO ön-eğitimli `yolov8n.pt` ağırlıklarından ince ayar; 640×640, 100 epoch, batch 64, kosinüs öğrenme hızı, mozaik artırımı (son 10 epoch kapalı), erken durdurma (sabır 25), tohum 0. Betikler: `training/SkyGuard_Egitim.ipynb`, `training/veri_hazirla.py`.
  2. **Kendi videolarımızda ince ayar:** 1. aşama modeli, OWLv2 ile otomatik etiketlenen kendi videolarımızın kareleriyle ince ayarlandı: 640 piksel, 25 epoch, lr0 0,002; ana veri setinden 7.000 eğitim ve 800 doğrulama görüntüsü, kendi kareler 4 kez tekrarlandı. Çıktı, 3. aşamanın öğretmen modeli ve başlangıç ağırlığıdır. Betik: `training/ince_ayar_owl.py`.
  3. **ReLU ile yeniden eğitim (`training/egit_relu.py`):** Bütün Conv etkinleştirmeleri ReLU yapıldı ve ağ, 2. aşama modelinin ağırlıklarından başlatılarak yeniden eğitildi. Ayarlar: 416 piksel, 60 epoch (sabır 15), batch 96, lr0 0,004, kosinüs öğrenme hızı. Veri: ana veri setinden 7.000 eğitim ve 800 doğrulama görüntüsü, ayrıca öğretmen modelle sözde etiketlenen kendi video karelerimiz. Bu kareler eğitimde 4 kez tekrarlandı; %12'si doğrulamaya ayrıldı. Neden ReLU kullanıldığı **Sonuçlar › Hızlandırıcı** bölümünde açıklanıyor.
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_00_00 (kartın Edge AI SDK 11.0 sürümüyle aynı), `TIDLCompilationProvider` ile 8 bit nicemleme, `c7x_firmware_version 11_00_00_00`, `add_data_convert_ops` kapalı, `quantization_scale_type` 0 (TIDL varsayılanı); 40 kalibrasyon karesi, 12 kalibrasyon yinelemesi, `accuracy_level=1`. Model önce `training/onnx_kes.py` ile kesilir ve TIDL'e uygun hale getirilir: SPPF'deki 5×5 adım 1 MaxPool'lar (C7x'te desteklenmiyor) art arda iki 3×3 MaxPool'a, C2f bloklarındaki Split düğümleri (TIDL 11.0 içe aktarıcısında `tidl_optimizeNet` hatası veriyor) eşdeğer Slice düğümlerine çevrilir ve graf yeniden çıkarılıp tüm ara tensör boyutları çıkarsanır. Bu düzenlemeler sayısal olarak birebir eşdeğerdir; kesik modelin kesilmemiş modelle aynı kutu ve skorları verdiği betikte doğrulanır. Derleme: `training/tidl_derle.py`.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **TIDL (C7x DSP + MMA), 8 bit:** Omurga (Conv + ReLU, C2f blokları, Slice/Concat), SPPF (MaxPool), boyun (Resize, Concat) ve tespit başlığının bütün evrişimleri. Kesik ağın 155 düğümünün tamamı tek bir TIDL alt grafiği olarak C7x'te çalışır (kartta doğrulandı).
  - **CPU (Arm Cortex-A53), NumPy/OpenCV:** Letterbox ile yeniden boyutlandırma ve normalizasyon, DFL kod çözümü (16 kutulu softmax + beklenen değer), çapa noktalarından kutu koordinatlarına dönüşüm, sigmoid, NMS (`cv2.dnn.NMSBoxes`), kutuların özgün görüntü boyutuna dönüştürülmesi ve canlı uygulamada takip ile hareket analizi.
  - **Gerekçe:** YOLOv8'in standart ONNX çıktısı kutu koordinatlarını (0–640) ve sınıf olasılıklarını (0–1) tek tensörde birleştirir. Bu tensör 8 bit nicemlendiğinde ölçek kutu koordinatlarına göre seçilir ve sınıf skorları neredeyse tamamen bozulur. Kesim noktası seçimi bu sorunu ortadan kaldırır ve hızlandırıcıyı parçalayan Reshape/Softmax/Transpose katmanlarını CPU'ya bırakır.
- **Takip ve hareket temelli ayrım (`src/skyguard/takip.py`, CPU, eğitim gerektirmez):**
  - **Takip:** Her tespit, sabit hız tahminiyle öngörülen kutularla IoU ve merkez yakınlığı üzerinden eşleştirilir; küçük ve hızlı hedeflerde ardışık kutular örtüşmese bile iz kopmaz. Görülmeyen iz 1 sn sonra silinir. Takip modunda NMS sınıf bağımsızdır; aynı nesneye hem İHA hem kuş kutusu çıkmaz.
  - **Hareket özellikleri** (izin son 3 sn'si, hızlar "gövde boyu/sn" cinsinden, yani hedefin uzaklığından bağımsız): havada asılı geçen süre oranı; kutunun en/boy oranındaki hızlı salınım ve bunun 2–15 Hz bandındaki baskın frekansı (kanat çırpma); 0,6 sn içinde hız vektörünün ters dönmesi (ani geri dönüş); hareketin dikey bileşen oranı (yerinde iniş-çıkış).
  - **Karar:** Dedektörün iz boyunca skorla ağırlıklı ortalanmış İHA olasılığının logiti ile hareket kanıtı toplanır. Hareket kanıtı ±3 logit ile sınırlıdır: dedektör kararsızken (0,4–0,6) belirleyici olur, dedektör çok eminken kararı tersine çeviremez. Her izin yanında kararın gerekçesi yazılır (ör. `kanat 7Hz`, `havada asili`, `ani donus`).
  - **Sınırlar:** Eşikler elle belirlenmiştir ve etiketli video üzerinde ölçülmemiştir. Süzülen (kanat çırpmayan) yırtıcı kuşlar ve havada duran kerkenez gibi türler yanılabilir. Analiz sabit kamera varsayar. `test-seti/` tek tek görüntülerden oluştuğu için resmi mAP ölçümü bu katmanı içermez; katmanın etkisi demo videosunda gösterilir. Eşikler `model/hareket_ayar.json` ile değiştirilebilir; `canli.py --ozellik-csv` her izin ölçülen değerlerini yazar.
  - **Sınama:** `tests/test_takip.py`, kararsız dedektör çıktısıyla (İHA için 0,45, kuş için 0,55) sentetik kuş ve İHA izlerinde farklı FPS, gürültü ve %20'ye kadar kaçırılan kare koşullarında kimliklerin korunduğunu ve iki sınıfın doğru ayrıldığını doğrular.
- **Hazır model kullanıldıysa:** Ultralytics YOLOv8n COCO ön-eğitimli ağırlıkları başlangıç noktası olarak kullanıldı (Ultralytics, AGPL-3.0). Kart üzerindeki çıkarım kodu Ultralytics kütüphanesini kullanmaz; yalnızca onnxruntime, NumPy ve OpenCV ile yazılmıştır.

## Sonuçlar

Teslim edilen `model/` ile `test-seti/` (300 görüntü) üzerinde T3 Gemstone O1'de alınan sonuçlar. Ölçümler `degerlendir.sh` ile aynı kod olan `src/skyguard/degerlendir.py` ile root olarak yapıldı. Yalnız CPU sütunu `--cpu` seçeneğiyle alındı.

| | **C7x (TIDL, 8 bit), teslim** | Aynı model, yalnız CPU (float32) | Önceki model: SiLU, 640, CPU |
|---|---:|---:|---:|
| mAP@0.5 | **0,8979** | 0,9102 | 0,8687 |
| İHA / kuş AP@0.5 | 0,8438 / 0,9519 | 0,8562 / 0,9642 | 0,821 / 0,9164 |
| mAP@0.5:0.95 | 0,5378 | 0,5456 | 0,5081 |
| Kesinlik / geri çağırma (skor ≥ 0,25) | 0,8887 / 0,879 | 0,9027 / 0,9049 | 0,8295 / 0,8002 |
| Model süresi (ort.) | **12,4 ms** | 372 ms | ~1.000 ms |
| Uçtan uca gecikme ort. / p95 (ön + model + son işleme) | **29,8 / 34,8 ms** | 395 / 413 ms | 1.027 / 1.511 ms |
| FPS | **33,6** | 2,53 | 0,97 |
| `tidl_kullanildi` | 1.0 | 0.0 | 0.0 |

- **Hızlanma:** C7x modeli CPU'ya göre 30 kat, uçtan uca akışı 13 kat hızlandırıyor.
- **Kalan süre:** Kalan yaklaşık 17 ms CPU'daki ön işleme (letterbox, normalizasyon) ile son işlemeden (DFL, NMS) geliyor.
- **Nicemleme kaybı:** 8 bit nicemleme mAP@0.5'i 0,012 düşürüyor.
- **Önceki model:** Önceki teslim adayı SiLU'lu 640 piksellik modeldi. C7x'te açılamadığı için yalnız CPU'da ölçüldü.

Colab'daki CPU ve TIDL emülasyonu sonuçları (önceki model) `docs/colab_sonuc_cpu.json` ve `docs/colab_sonuc_tidl_emu.json` dosyalarındadır.

### Hızlandırıcı

- **SiLU'lu YOLOv8n C7x'te açılmadı.** Ağın 212 düğümünün tamamı tek alt grafikte hızlandırıcıya atanıyordu. Ancak root olarak oturum açılırken C7x ağı başlatamadı. ARM tarafında `TIVX_CMD_NODE_CREATE failed ... kernel com.ti.tidl` hatası, C7x uzak günlüğünde (`/opt/vx_app_arm_remote_log.out`) `tivxAlgiVisionCreate: Calling ialg.algInit failed with status = 6` hatası görüldü. Hata her seferinde tespit başlığının bir çıkış evrişiminde raporlandı. Kartta 8 bit olarak denenen dört SiLU derlemesi de temiz açılışta aynı hatayı verdi:
  - ilk derleme,
  - `quantization_scale_type: 4` ile derleme,
  - `c7x_firmware_version 11_00_00_00` ile 416 piksellik derleme,
  - ONNX Runtime graf eniyilemesi kapalı oturumla yeniden deneme.
- **ReLU'lu yeniden eğitim sorunu çözdü.** Bütün etkinleştirmeleri ReLU olan YOLOv8n 416 piksel, 8 bit derlendi ve ilk denemede C7x'te açıldı. Aynı bulgu TSO Gökvatan takımının teslim belgesinde de geçiyor (referans repoda PR #21): SiLU'lu YOLOv8n 8 bitte C7x'i kilitliyordu, ReLU ile yeniden eğitilince çalıştı. Kesin nedeni TIDL tarafında ayrıca incelemedik.
- **Çıktı sırası.** TIDL çıktıları ONNX'teki sırayla değil, alt grafiğin kendi sırasıyla döndürüyor. `Dedektor` bu yüzden çıktıları adlarına göre değil gerçek şekillerine göre (64 kanal kutu, 2 kanal sınıf, ızgara boyutu) eşler.
- **Otomatik seçim.** `Dedektor` TIDL oturumunu ONNX Runtime graf eniyilemesi kapalı açar ve bir yoklama karesi çalıştırır. Oturum açılmazsa, çıkarım hata verirse ya da çıktıda sayı olmayan değer varsa CPU'ya geçer ve bunu `sonuc.json`'daki `tidl_kullanildi` alanına yazar. `degerlendir.sh` ve web arayüzü bu seçimi kendiliğinden kullanır.

## Demo videosu

**Video:** https://youtu.be/sjjTliUD9ck

Videoda kart, kamera düzeneği ve tarayıcıdaki canlı tespit görüntüsü kesintisiz olarak gösterilir. Kameraya veri setinde bulunmayan yeni İHA ve kuş görüntüleri gösterilerek test verisinin başarımda avantaj yaratmadığı ortaya konur.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Bu süreçte veri setinin sınıf düzenine çevrilmesi, YOLOv8n ince ayarı ve C7x'te çalışması için ReLU ile yeniden eğitilmesi, TIDL'e uygun kesim noktasının belirlenmesi ve sayısal doğrulaması, AM67A için 8 bit derleme, CPU tarafındaki DFL kod çözümü ve NMS'in Ultralytics'ten bağımsız olarak yazılması, mAP hesabı kamera/video kaynaklı canlı uygulama ve hareket temelli İHA/kuş ayrımı yapan takip katmanı geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic) ve ChatGPT (OpenAI): kod yazımı, TIDL derleme akışının hazırlanması ve dokümantasyon için.

## Takım ve lisans

- **Takım:** SkyGuard-RL (Amasya Üniversitesi Milli Teknoloji Atölyesi)
- **Takım Kaptanı:** dilaOzby
- **Üyeler:** dilaOzby, sefa28k
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Ultralytics YOLOv8n mimarisi ve COCO ön-eğitimli ağırlıkları, yalnızca eğitimde, AGPL-3.0 (github.com/ultralytics/ultralytics)
  - Drone vs. Bird veri seti, Srivastav ve ark., Mendeley Data, CC BY 4.0 (doi.org/10.17632/6ghdz52pd7)
  - TI edgeai-tidl-tools ve onnxruntime-tidl, BSD-3-Clause / MIT (github.com/TexasInstruments/edgeai-tidl-tools)
  - ONNX Runtime, MIT; OpenCV, Apache-2.0; NumPy, BSD-3-Clause

## Web arayüzü

Takım klasöründe `./arayuz.sh` komutunu çalıştırın. Kart 0.0.0.0:8080 adresini dinler. USB bağlantılı bilgisayarda [SkyGuard-RL](http://192.168.7.2:8080/) sayfasını açın. Tarayıcı kodu, stiller ve yazı tipleri karttan gelir. [Donanım keşfi](DONANIM.md) sensörleri, okuma hızlarını ve erişim durumunu açıklar.

1. Kartta kayıtlı bir video seçip **Oynat** düğmesine basın. Kamera bağladıysanız **Kamera** sekmesini açın. **Video yükle** ile 2 GB'a kadar MP4, AVI veya MOV dosyaları seçebilirsiniz.
2. **Takip ve hareket analizi** onaylanan izlerin numarasını, konum geçmişini, sınıfını ve güvenini gösterir. Hareket gerekçeleri yeterli sayıda gözlem oluşunca görünür. Olay günlüğü ilk İHA bildirimini ve iz sona erdiğinde süreyi gösterir.
3. **Tüm kareleri işle** seçeneği her kareyi işlemci hızında işler. CPU ile başlangıçta açıktır. Kapattığınızda kaynak hızını korumak için kareler atlanabilir. Düşük işlem hızında takip onayı ve kanat çırpma ölçümü için ardışık kareler gerekir.
4. **Kaydı başlat** ile işlenmiş video ve kare bazlı CSV oluşturulur. **Kaydı bitir** ile veya kaynak kapandığında dosyalar indirmeye açılır. Kayıtlar `arayuz/kayitlar/`, yüklemeler `arayuz/yuklenen/` altındadır. Kayıt yalnız işlenen kareleri içerir.

### Kartta ölçülen performans

**Teslim edilen model (C7x):** Arayüz root ile başlatıldığında (`sudo ./arayuz.sh`) çıkarım birimi TIDL olur. 1280 × 720 H.264 videoda, takip ve tarayıcı yayını açıkken arayüzün gösterdiği işleme hızı yaklaşık 14 kare/sn, model süresi 12,3 ms oldu (tek gözlem). Bu hızda sınırı model değil, CPU'daki video çözme, çizim ve JPEG kodlama belirler.

Video dosyaları ayrı bir iş parçacığında önden çözülür. Böylece çözme ile çıkarım aynı anda yürür ve gerçek zamanı korumak için kare atlamak ucuzlar. H.265 dosyalar GStreamer `avdec_h265` (4 iş parçacığı) ile çözülür. Kartın Wave5 çözücüsü 10 bit H.265'i açamıyor; OpenCV'nin çözücüsü 1280 × 720 H.265'te 5,6 kare/sn verirken bu yol 13,8 kare/sn veriyor. H.264 dosyalar OpenCV ile yaklaşık 29 kare/sn çözülür.

Aşağıdaki tablolar ve video ölçümleri önceki, CPU'da çalışan modellere aittir ve tarihsel karşılaştırma için tutuluyor.

| CPU testi, ilk hazır model | Sonuç |
|---|---:|
| mAP@0.5 | 0,9159 |
| İHA / kuş AP@0.5 | 0,8548 / 0,9769 |
| mAP@0.5:0.95 | 0,6425 |
| Ön işleme + model + son işleme | 0,95 FPS |
| Ortalama / p95 gecikme | 1.053,33 / 1.076,90 ms |

Video karşılaştırmasında `~/Videos/ihavideo.mp4` (576 × 1024), güven eşiği 0,35, IoU 0,50, takip açık, kayıt kapalı kullanıldı. İlk dört kare ısınmaya ayrıldı. Sonraki 30 karede okuma, tespit ve takibin duvar saatiyle toplam süresi ölçüldü. Arayüz açıkken bir MJPEG ve bir SSE istemcisi kartın yerel HTTP sunucusuna bağlıydı. JPEG kodlaması ve çizim ayrı bir iş parçacığında yürütüldü.

| Video koşulu | 30 kare (sn) | FPS |
|---|---:|---:|
| Arayüz kapalı | 31,782 | 0,944 |
| Arayüz açık | 33,676 | 0,891 |

Bu CPU ölçümünde yayın açıkken işleme hızı %5,6 düştü. İlk karşılaştırmada arayüz kapalı ve açık hızlar sırasıyla 0,945 ve 0,872 FPS idi. Gereksiz kare kopyası kaldırılıp yayın iş parçacığının önceliği düşürüldükten sonra tabloda verilen ölçüm ters sırayla yapıldı. TIDL için hız karşılaştırması henüz alınamadı.

Aynı konumdaki iki sabit test görüntüsünü art arda gösteren bir klipte takipçi sahne geçişinden sonra önceki izi sürdürdü. Birbirinden bağımsız sahneleri değerlendirirken ayrı kaynak olarak açın. Tek kare tespiti için takibi kapatabilirsiniz.

### Hazır2 modelinin Gemstone üzerindeki hızı

`Test28.mov` (720 × 1280, OpenCV kaynak hızı 29,9 kare/sn), güven eşiği 0,15, IoU 0,50, takip açık, tüm kareler işleniyor, kayıt kapalı. İlk kareler ısınmaya ayrıldı ve 12 kare aralığı ölçüldü. Açık yayında bir MJPEG ve bir SSE istemcisi vardı. Önceki performans tablosu eski modele aittir.

| Ölçüm koşulu | Önceki FPS | Güncel FPS |
|---|---:|---:|
| Doğrudan okuma, tespit ve takip (HTTP kapalı) | — | 0,861 |
| HTTP açık, yayın istemcisi yok | 0,772 | 0,817 |
| MJPEG ve SSE açık | 0,733 | 0,756 |

Yayın açıkken medyan model süresi 1.032 ms, takip süresi 0,53 ms. DFL kutu çözümü artık yalnız güven eşiğini geçen adaylara uygulanıyor. Son işleme medyanı 59,98 ms'den 3,93 ms'ye düştü. Aynı videodaki 16 karede, dört güven eşiğinde ve NMS'nin iki çalışma biçiminde kutular ile skorlar eşleşti.

`Test28.mov` H.265 Main 10 biçiminde. Kartta Wave5 ile denenen doğrudan GStreamer okuması bu dosyayı açamadı. Yazılım çözümü ayrı ölçümde yaklaşık 180 ms/kare sürdü. Karttaki H.264 örnek video Wave5 ile açıldı. Bu bölümdeki ölçümler 640 × 640 SiLU modelin CPU'da çalıştığı döneme aittir.

### Sınamalar

Takım klasöründe `python3 tests/test_takip.py` ve `python3 tests/test_arayuz.py` komutlarını çalıştırın. Arayüz sınamaları geçici dosyalar ve yerel bir HTTP sunucusu kullanır. `python3 tests/test_cekirdek.py` ayrıca ONNX grafiği üretmek için `onnx` ister. Kartta test için geçici dizinde 1.16.2 kullanıldı. Arayüz ve değerlendirme bu ek paketi gerektirmez.
