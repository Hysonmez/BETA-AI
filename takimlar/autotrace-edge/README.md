# AutoTrace Edge: Dron Görüntüsünden Uçta İnsan Tespiti

Yukarıdan bakan (dron) kamera görüntüsündeki insanları T3-GEM-O1 kartının TIDL hızlandırıcısında, internet bağlantısı olmadan, gerçek zamanlı tespit eden uygulama.

## Problem ve kullanım senaryosu

Arama kurtarma, afet sonrası alan taraması ve kalabalık izleme görevlerinde dron, geniş bir alanı kısa sürede tarar; ancak görüntüyü yer istasyonuna ya da buluta aktarmak bant genişliği, gecikme ve bağlantı sorunları doğurur. Afet bölgelerinde mobil şebeke çoğu zaman çalışmaz. Tespitin dron üzerinde taşınabilecek bir kartta (uçta) yapılması; bağlantı olmadan çalışmayı, yalnızca tespit sonucunun (konum, sayı) iletilmesini ve görüntünün cihaz dışına çıkmamasını (kişisel verinin korunması) sağlar.

## Donanım düzeneği

- **Kart:** T3-GEM-O1 (TI AM67A; C7x/MMA hızlandırıcı). Takımın kendi kartı olmadığından ölçüm ve demo T3 uzak erişim kartlarında yapıldı (Minimal imaj + `t3-gem-o1-edgeai` 11.0). Fiziksel kartın zorunlu olmadığı ve uzak erişim kartıyla çekilen demonun kabul edildiği forumda resmî geliştirici tarafından belirtildi.
- **Görüntü kaynağı:** Uzak erişim kartlarında kamera bağlı değildir. Girdi karta iki yoldan verilir:
  - **Dron videosu:** Eğitimde ve testte kullanılmamış bir VisDrone2019-VID dizisi `training/demo_girdisi_hazirla.py` ile 1280×720, 6 FPS videoya çevrilir, `scp` ile karta kopyalanır ve `src/canli.py --video demo.mp4 --gercek-zaman` ile kameradan geliyormuş gibi işlenir: video kendi hızında akar, çıkarım sürerken geçen kareler atlanır.
  - **Telefon kamerası:** Telefonun MJPEG yayını SSH ters tüneliyle (`ssh -R 8081:<telefon-ip>:8080 ...`) karta aktarılır ve `src/canli.py --kamera http://localhost:8081/video` ile işlenir. Her çıkarımda en güncel kare kullanılır.
- **Çıktı:** Kart, tespit kutularını çizdiği görüntüyü `--yayin 8080` ile yayınlar. Bilgisayarda SSH port yönlendirmesiyle (`ssh -L 8080:localhost:8080 ...`) tarayıcıdan izlenir. Çıkarımın tamamı kartta yapılır, bilgisayar yalnızca görüntüyü gösterir.
- **Dron üzerinde kullanım (öngörülen):** `src/canli.py` USB/UVC (`--kamera 0`) ve MIPI CSI (GStreamer hattı, `--kamera "v4l2src ... ! appsink"`) kameraları da açar; kamera aşağı bakacak şekilde gövdeye sabitlenir. Uzak kartlarda kamera bulunmadığından bu yol kartta denenmedi.

![Düzenek](docs/duzenek.png)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. Model dosyaları ve TIDL derleme çıktısı (`model/`) repodadır; ek indirme ya da derleme gerekmez.

```bash
# Kurulum
sudo apt install t3-gem-o1-edgeai git
pip install -r takimlar/autotrace-edge/requirements.txt

# Uygulamayı çalıştırma (kameradan canlı tespit; sonuç http://<kart-ip>:8080 adresinde izlenir)
sudo su
source /opt/t3-edgeai-env
python3 takimlar/autotrace-edge/src/canli.py --kamera 0 --yayin 8080
# Kamerasız kartta: video dosyası (kamera gibi, kendi hızında) ya da telefonun MJPEG yayını (SSH ters tüneliyle)
python3 takimlar/autotrace-edge/src/canli.py --video demo.mp4 --gercek-zaman --dongu --yayin 8080
python3 takimlar/autotrace-edge/src/canli.py --kamera http://localhost:8081/video --yayin 8080

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim autotrace-edge

# Yalnız CPU ile karşılaştırma (hızlandırıcı kapalı)
cd takimlar/autotrace-edge && AUTOTRACE_CPU=1 bash degerlendir.sh
```

## Model

- **Mimari:** YOLOX-nano-lite (TI edgeai-mmdetection), giriş boyutu 416×416. Dron görüntüsündeki küçük insanlar için görüntü (en uzun kenar 1280) %15 örtüşmeli 3×2 parçaya bölünür; her parça ayrı çıkarımdan geçer, kutular birleştirilip NMS uygulanır.
- **Model biçimi:** ONNX + TIDL derleme çıktısı (AM67A, 8 bit, Edge AI SDK 11.0), ONNX Runtime `TIDLExecutionProvider` ile çalışır
- **Model dosyaları:** `model/` altında
- **Görev türü:** nesne tespiti (tek sınıf: insan)
- **Başarım metriği ve gerekçesi:** mAP@0.5 (IoU ≥ 0.5, COCO tarzı 101 noktalı AP). Hem kaçırılan insanları (duyarlılık) hem yanlış alarmları (kesinlik) tüm eşik değerlerinde birlikte ölçer; dron görüntüsündeki küçük nesnelerde kutu sınırlarının belirsiz olması nedeniyle 0.5 IoU eşiği, nesne tespiti literatüründe (VisDrone, PASCAL VOC) yaygın ve uygun bir ölçüttür. Ek olarak 0.3 skor eşiğinde kesinlik, duyarlılık ve F1 raporlanır.
- **Eğitim verisi:** [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) train bölümü (6.471 görüntü) ve doğrulama için val bölümü (548 görüntü); farklı şehirlerde farklı dronlarla çekilmiş, elle etiketlenmiş kutular. Yalnızca `pedestrian` ve `people` sınıfları tek bir "insan" sınıfında birleştirildi; "yok sayılan bölgeler" griyle örtüldü. Görüntüler en uzun kenarı 1280 olacak şekilde küçültülüp çıkarımdaki gibi 3×2 parçaya bölündü (insan içeren 21.577 eğitim, 2.373 doğrulama parçası); etiketler COCO JSON'a çevrildi (`training/visdrone_coco_donustur.py`). Lisans: CC BY-NC-SA 3.0 (ticari olmayan kullanım).
- **Test verisi:** `test-seti/` altında VisDrone2019-DET **test-dev** bölümünden sabit tohumla (2026) seçilmiş 150 görüntü; en uzun kenar 1280 piksele küçültüldü, YOLO biçiminde etiketler (`training/test_seti_hazirla.py`). Test-dev bölümü eğitimde ve doğrulamada kullanılmadı; ayrım VisDrone'un resmî bölmelerine dayanır.
- **Eğitim süreci:** COCO üzerinde ön eğitimli YOLOX-nano-lite ağırlıklarından başlanarak VisDrone insan alt kümesinde ince ayar yapıldı; TI edgeai-modelmaker (edgeai-tensorlab r11.0) ile. Ortam: Ubuntu 22.04 (WSL2), NVIDIA RTX 4060 Laptop (8 GB), PyTorch 2.4 + CUDA 12.4. 30 epoch, batch 16, öğrenme hızı 0.002, toplam yaklaşık 4 saat. Yapılandırma: `training/config_visdrone_person.yaml`.
- **Hızlandırıcıya derleme:** edgeai-modelmaker içindeki edgeai-benchmark / edgeai-tidl-tools (11.0) ile AM67A hedefi için 8 bit nicemleme ve derleme; kalibrasyon için eğitim verisinden 25 görüntü.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Omurga, boyun, tespit başlığı ve YOLOX son işleme katmanı (TIDL "meta architecture" tip 6: kutu çözme + NMS) C7x/MMA hızlandırıcısında çalışır. CPU'da yalnızca görüntü okuma, parçalara bölme, oran korumalı yeniden boyutlandırma, insan sınıfı/eşik süzgeci, kutuların orijinal çözünürlüğe ölçeklenmesi ve parçalar arası NMS yapılır.
- **Hazır model kullanıldıysa:** Başlangıç ağırlıkları TI edgeai-modelzoo `od-8200` (yolox_nano_lite_416x416_20220214, COCO), BSD 3-Clause.

## Sonuçlar

Kartta ölçüm, T3-GEM-O1 uzak erişim kartları, 20.12.2026, `test-seti/` 150 görüntü, 3×2 parçalama. TIDL sütunu `sudo python3 olcum/calistir.py --takim autotrace-edge` çıktısıdır (kart o1-08, Minimal imaj + `t3-gem-o1-edgeai` 11.0, internetsiz, durum `basarili`). CPU sütunu aynı test setinde `AUTOTRACE_CPU=1 bash degerlendir.sh` ile ölçülmüştür (kart o1-06, ONNX Runtime CPU).

| | TIDL (kart, 8 bit) | Yalnız CPU (kart) |
|---|---|---|
| mAP@0.5 (test-seti, 150 görüntü) | **0.276** | 0.353 |
| Precision / Recall (@0.3) | 0.48 / 0.31 | 0.61 / 0.34 |
| FPS | **6.04** | 0.42 |
| Gecikme ortalama / p95 (ms) | 166 / 184 | 2402 / 2509 |

TIDL hızlandırıcısı CPU'ya göre yaklaşık 14.5 kat hız sağlar. 8 bit nicemleme (25 kalibrasyon karesi) mAP@0.5'te 0.077 puanlık kayba yol açar; kalibrasyon karesi sayısının artırılması ya da 16 bit derleme bu farkı azaltabilir.

Aşağıdaki tablo kart öncesi geliştirme bilgisayarında (CPU, ONNX Runtime) ölçülmüştür; FPS kartı yansıtmaz.

| Model | Parçalama | mAP@0.5 | Precision / Recall (@0.3) |
|---|---|---|---|
| COCO ön eğitimli (ince ayarsız) | 1×1 | 0.036 | 0.60 / 0.02 |
| COCO ön eğitimli (ince ayarsız) | 2×2 | 0.091 | 0.67 / 0.07 |
| COCO ön eğitimli (ince ayarsız) | 3×2 | 0.127 | 0.63 / 0.10 |
| COCO ön eğitimli (ince ayarsız) | 4×3 | 0.142 | 0.59 / 0.12 |
| **VisDrone ince ayarlı** | **3×2** | **0.348** | 0.60 / 0.34 |

Parçalama küçük insanların görünürlüğünü artırır (1×1 → 3×2: 3.5 kat); VisDrone ince ayarı aynı parçalamada mAP@0.5'i 0.127'den 0.348'e çıkarır. 4×3, 3×2'ye göre az kazanç için iki kat çıkarım gerektirdiğinden 3×2 seçildi.

## Demo videosu

**Bağlantı:** https://youtu.be/ycgkdcrYlyA (liste dışı)

T3 uzak erişim kartında (o1-06) kesintisiz ve kurgusuz canlı çalışma çekimi; görüntüye yalnızca Türkçe açıklama altyazısı eklendi. Solda kartın terminali görünür: SSH ile o1-06 kartına bağlanma, kart kimliği (`T3 Gemstone O1 Obsidian`), modelin 271 düğümünün tamamının TIDL'e aktarıldığı satır, `sağlayıcı: TIDL` ve saniyelik FPS ile çıkarım süresi. Sağda tarayıcıda kartın SSH tüneliyle yayınladığı tespit görüntüsü ve canlı ölçümler (sağlayıcı, FPS, insan sayısı) yer alır. Kendi kartımız olmadığından T3 uzak erişim kartı kullanıldı. Kartlarda kamera, takımımızda dron bulunmadığından girdi olarak eğitimde ve testte kullanılmayan gerçek bir dron çekimi (VisDrone2019-VID val) verildi; video `--gercek-zaman` ile kamera gibi kendi hızında akar. Test seti görüntüleri videoda kullanılmadı, bu yüzden videodaki çalışma test setindeki sonuca avantaj sağlamaz.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): veri hazırlama, değerlendirme ve canlı uygulama betiklerinin taslağının yazılması, şartname kontrol listesinin çıkarılması, demo araçlarının (canlı uygulamanın video/ağ akışı desteği, `training/demo_girdisi_hazirla.py`) ve düzenek şemasının hazırlanması. Üretilen kod takım tarafından incelenip kartta denendi.

## Takım ve lisans

- **Takım:** AutoTrace Edge
- **Takım Kaptanı:** @zeynepsyyldrmm
- **Üyeler:** @omerilleez
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - VisDrone2019-DET (AISKYEYE, Tianjin Üniversitesi): CC BY-NC-SA 3.0. `test-seti/` altındaki görüntüler bu veri setinden türetilmiştir ve aynı lisansa tabidir. Demo videosunun girdisi VisDrone2019-VID'den alınmıştır (aynı kaynak ve lisans); repoda yer almaz.
  - TI edgeai-modelzoo YOLOX-nano-lite ağırlıkları ve edgeai-tensorlab (edgeai-mmdetection, edgeai-modelmaker): BSD 3-Clause.
  - YOLOX (Megvii): Apache 2.0. ONNX Runtime: MIT. OpenCV: Apache 2.0. NumPy: BSD 3-Clause.
