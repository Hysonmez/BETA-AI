# Havadan Havaya İHA Takibi: Kaybettiği Hedefi Yeniden Bulan Hibrit Takipçi

Kartın C7x/MMA hızlandırıcısında çalışan bir İHA dedektörüyle işlemcide çalışan bir takipçiyi birleştiren sistem. Takipçi hedefi kaybettiğinde sistem bunu fark eder, hedefi tüm karede yeniden bulur ve takipçiyi o kutuyla yeniden başlatır.

## Problem ve kullanım senaryosu

Bir İHA'nın kamerasıyla havadaki başka bir İHA'yı izlemek, örneğin hava sahası güvenliği, çarpışmadan kaçınma, formasyon uçuşu ya da kaybolan bir aracı bulmak için gerekir. Hedef çoğu zaman birkaç piksellik bir lekedir: test setimizdeki videolarda hedefin ortanca boyu 5–136 px arasında, yarısında 15 px'in altındadır. Arka planda bulut, ağaç, bina ve yerdeki araçlar vardır; kamera da hareket eder. Hafif takipçiler bu koşullarda hedefi birkaç saniye içinde kaybeder ve yanlış bir nesneye kilitlenir. Takipçi bunu kendisi fark etmez.

Bu çözüm o anı yakalar. Takipçi her karede çalışır. Her 10 karede bir dedektör tüm kareyi tarar. Takipçinin kutusunu güvenli bir tespit örtüyorsa takipçi doğrulanır. Örtmüyorsa o karedeki adaylar 18 ölçüyle puanlanır ve öğrenilmiş bir seçici gerçek hedefi seçer. Seçilen kutu yeterince güvenliyse takipçi o kutuyla yeniden başlatılır (geri besleme). Böylece ucuz bir takipçi, kartın sığdıramayacağı büyük takipçilerin yaptığı işi kısmen üstlenir.

Neden uçta: Havadaki araçla yer arasında güvenilir ve geniş bir bağlantı yoktur. Takip kararı gecikmesiz verilmeli ve aracın kendi kontrolüne (gimbal, rota) gitmelidir. O1 aynı zamanda ArduPilot çalıştırabilen bir uçuş kontrol kartıdır; takip çıktısı aynı kartta doğrudan kullanılabilir.

## Donanım düzeneği

- T3 Gemstone O1 (TI AM67A): dedektör C7x/MMA'da, takipçi ve kurtarma modülü 4×A53'te.
- Görüntü girdisi: değerlendirmede `test-seti/` videoları. Canlı gösterimde USB kamera (UVC) ya da telefonun ağ akışı (`src/canli.py --kaynak`).
- Sonuç, kartın ekranı olmadığından tarayıcıya MJPEG olarak yayınlanır (`http://<kart-ip>:8766/`).

![Düzenek](docs/duzenek.png)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek Python ya da sistem paketi yok (numpy, OpenCV 4.5.4 ve TIDL'li onnxruntime
# referans ortamda hazır). Model dosyaları repoda: model/dedektor (ONNX + TIDL derlemesi),
# model/takipci (VitTrack ONNX), model/secici (numpy ağaç dizileri).
sudo apt install -y t3-gem-o1-edgeai   # referans ortamda yoksa

# Uygulamayı çalıştırma (root: TIDL aygıtları için)
sudo su
source /opt/t3-edgeai-env
python3 src/canli.py --kaynak test-seti/girdi/uav_000098.mp4 --hedef test-seti/hedef/uav_000098.txt --kaynak-hizinda
# tarayıcı: http://<kart-ip>:8766/   (canlı kamera: --kaynak 0)
# --gercek: test videosunda etiketteki gerçek kutuyu (ince mavi) ve IoU'yu da gösterir; --kayit <dosya.mp4>: çıktıyı kaydeder
# --gercek-zamanli: video dosyasını kamera gibi oynatır; işlem yetişmezse aradaki kareler atlanır
# --kaynak ve --hedef virgülle ayrılmış liste alabilir: videolar sırayla oynatılır

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim atmosfer
```

## Model

- **Mimari:** Üç parçalı hibrit takipçi.
  1. Dedektör: YOLOX-s-lite (ReLU, TIDL uyumlu), giriş 640×640, tek sınıf `iha`. Kare 320×320 parçalara bölünüp (komşular en az 48 px örtüşür) her parça 2 kat büyütülerek aranır; küçültülmüş tüm kare de ayrıca aranır. Küçük hedef böylece ağın en ince katmanında (adım 8) 2–4 hücreye düşer.
  2. Takipçi: VitTrack (OpenCV Zoo), her karede. Kartın OpenCV'sinde bulunmadığı için onnxruntime ile çalıştırılır; ön ve son işlem OpenCV'nin `TrackerVit` uygulamasının birebir aktarımıdır (bilgisayarda 7 videoda 3.448 karenin hepsinde aynı kutu).
  3. Kurtarma modülü: doğrulama + 18 ölçülü gradient boosting seçici + geri besleme (`src/kurtarma.py`).
- **Model biçimi:** ONNX + TIDL derlemesi (dedektör), ONNX (takipçi), numpy dizileri (seçici, `secici.npz`; kartta scikit-learn gerekmez).
- **Model dosyaları:** `model/` altında.
- **Görev türü:** Tek nesne takibi (hedef ilk karede verilir), tespitle desteklenir.
- **Başarım metriği ve gerekçesi:** Başarı AUC'si (OPE). Tek nesne takibinin standart ölçüsüdür (OTB, LaSOT, UAV-Anti-UAV). IoU eşiği 0'dan 1'e 21 adımda taranır; her eşikte IoU'su eşiği geçen karelerin oranı alınır ve ortalanır. Video başına hesaplanır, videolar üzerinden ortalanır. Yalnız hedefin görünür olduğu kareler sayılır. Tek bir IoU eşiğine bağlı kalmaz: hem hedefin bulunup bulunmadığını hem kutunun ne kadar oturduğunu ölçer. Ek ölçüler (`ek_metrikler`): kayıp kare oranı (IoU < 0,1), IoU ≥ 0,5 olan karelerin oranı ve 20 px merkez hatası içindeki karelerin oranı.
- **Eğitim verisi:** UAV-Anti-UAV (arXiv 2512.07385), havadan havaya İHA takip veri seti. Dedektör, Train bölümündeki 1.400 videonun karelerinden kesilen 320×320 parçalarla eğitildi: 1.194 videodan 19.537 eğitim parçası, ayrı 134 videodan 1.853 doğrulama parçası. Her 60. kare kullanıldı, hedef kutuları veri setinin kendi etiketleri. Seçici, Test bölümünün test setine girmeyen 408 videosunda, kart hattının kendi koduyla çıkarılan adaylarla eğitildi (`training/secici_veri.py`).
- **Test verisi:** `test-seti/` = UAV-Anti-UAV Test bölümünden 12 video, her birinin ilk 900 karesi (toplam 5.501 kare, 30 kare/sn, 856×480 / 1280×720 / 720×480). Seçim kuralı sonuca bakılmadan sabitlendi: Test bölümünün 420 videosu ad sırasına dizilir, 20261220 tohumuyla karıştırılır, hedefin ilk karede görünür ve en az 4×4 px olduğu ilk 12 video alınır (`training/test_seti_hazirla.py`). Dedektör yalnız Train bölümünü, seçici yalnız bu 12 video dışındaki Test videolarını gördü. Kareler kaynaktakiyle bit bit aynıdır (yeniden kodlamadan kesildi). Biçim: `girdi/<ad>.mp4` ve `hedef/<ad>.txt`; hedef dosyasında her satır bir karedir: `x,y,genişlik,yükseklik,görünür`.
- **Eğitim süreci:** Dedektör, OpenMMLab'ın COCO'da eğitilmiş YOLOX-s ağırlığından başlatıldı (etkinleştirmeler ReLU'ya çevrildi, sınıf başlığı tek sınıf için yeniden) ve bu veriyle 30 tur eğitildi. Ortam: RTX 5070 Laptop GPU (8 GB), torch 2.11 + CUDA 12.8, TI edgeai-mmdetection r11 yapılandırması (`training/egit_win.py`; TI'ın torch 2.4'e sabit ortamı bu GPU'yu desteklemediği için). Toplu boyut 16, karma duyarlık, SGD; 2 tur ısınma, kosinüs öğrenme hızı, son 5 tur veri artırmasız. Veri artırma: Mosaic, 0,75–1,75 ölçekli rastgele afin, HSV, yatay çevirme, 512–768 arası çok ölçekli eğitim; küçük hedefi silikleştirdiği için MixUp kullanılmadı. Süre ~3,2 saat. Doğrulama mAP@0.5'in turlara göre seyri: `training/egitim_s_dogrulama.csv`. En iyi doğrulama mAP@0.5: 0,679 (tur 30). Seçici: HistGradientBoosting (400 ağaç, 31 yaprak); kart hattının kendi koduyla 408 videodan çıkarılan adaylar üzerinde video bazlı 5 katlı çapraz doğrulamada ROC-AUC 0,906. Kabul eşikleri, test setine dokunmadan, seçici verisinden ayrılmış 102 ayar videosunda geri beslemeli hattın kendisiyle seçildi (`training/hat_ayar.py`).
- **Hızlandırıcıya derleme:** TI edgeai-mmdetection'ın `torch2onnx`'iyle ONNX + prototxt; edgeai-tidl-tools 11_00_06_00 ile AM67A için derleme (`advanced_options:c7x_firmware_version=11_00_00_00`). INT8 nicemleme, tespit başlığının girişleri 16 bit, 32 eğitim parçasıyla kalibrasyon. Kutu çözme ve NMS TIDL'in tespit katmanında (`meta_arch_type 6`). Betikler: `training/disa_aktar_derle.sh`, `training/derle.py`.
- **Hızlandırıcıda / CPU'da çalışan kısım:** C7x/MMA: dedektör ağının tamamı, kutu çözme ve NMS dahil (TIDL derlemesinde 269/269 düğüm, tek alt çizge). A53: video çözme, parçaların boyutlandırılması, VitTrack (onnxruntime CPU, 4 iş parçacığı), 18 ölçünün hesabı, seçici (numpy) ve geri besleme mantığı. Takipçiyi de C7x'e taşımak denendi (`training/takipci_derle.py`: 16 bit, 203 düğümün 201'i tek alt çizgede derlendi), ancak kartta oturum açılırken süreç çöktüğü için kullanılmadı; takipçi A53'te kalır.
- **Hazır model kullanıldıysa:** VitTrack: OpenCV Zoo `object_tracking_vittrack` (Apache-2.0), değiştirilmeden kullanıldı. Dedektörün başlangıç ağırlığı: OpenMMLab YOLOX-s COCO (Apache-2.0); üzerine bu veriyle eğitildi.

## Sonuçlar

Kartta (O1, TIDL açık) `sudo python3 olcum/calistir.py --takim atmosfer` ile `test-seti/` üzerinde: **basarili**. Jürinin betiğinin yazdığı sonuç: [docs/kart_sonuc.json](docs/kart_sonuc.json).

| | Değer |
|---|---|
| **Başarı AUC (metrik)** | **0,359** |
| Hedefin üzerinde olunan kareler (IoU ≥ 0,5) | %51,0 |
| Kayıp kare oranı (IoU < 0,1) | %28,3 |
| 20 px içindeki kareler (merkez hatası) | %67,2 |
| FPS (video çözme + takip + modül) | 12,5 |
| Gecikme ortalama / p95 (ms) | 80,0 / 333,5 |
| Dedektör, parça başına (C7x) | 34,4 ms |
| Takipçi, kare başına (A53) | 38,9 ms |
| Modül çağrısı (10 karede bir: tüm kare arama + seçici) | 323 ms |
| Test seti | 12 video, 5501 kare; değerlendirme ~7 dk |

p95 gecikmesi modül karelerinden gelir (10 karede bir tüm kare taranır); aradaki kareler yalnız takipçiyle işlenir.

**Hedef boyutuna göre** (hedefin görünür olduğu 5.093 kare; boy = kutunun uzun kenarı; `training/boy_analizi.py`). Dedektör sütunları: o karede hedefi IoU ≥ 0,5 ile örten bir tespit var mı. Sistem sütunu: kartın kare kare kutularında IoU ≥ 0,5 olan karelerin oranı.

| Hedef boyu | Kare | Dedektör, güven ≥ 0,3 | Dedektör, güven ≥ 0,5 | Sistem |
|---|---|---|---|---|
| < 8 px | 407 | %0,7 | %0,0 | %0,2 |
| 8–16 px | 945 | %25,0 | %15,1 | %30,1 |
| 16–32 px | 803 | %66,0 | %58,3 | %69,9 |
| 32–64 px | 1.192 | %78,4 | %69,8 | %84,1 |
| > 64 px | 1.746 | %42,5 | %39,1 | %43,0 |
| Hepsi | 5.093 | %48,0 | %41,7 | %51,0 |

Örnek kareler (yeşil gerçek kutu, sarı tespit): [docs/boy_ornekler.png](docs/boy_ornekler.png).

Video başına başarı AUC'si:

| Video | Kare | Başarı AUC |
|---|---|---|
| uav_000016 | 900 | 0,636 |
| uav_000019 | 608 | 0,637 |
| uav_000042 | 142 | 0,239 |
| uav_000073 | 177 | 0,236 |
| uav_000074 | 130 | 0,316 |
| uav_000098 | 463 | 0,314 |
| uav_000218 | 148 | 0,293 |
| uav_000230 | 900 | 0,448 |
| uav_000286 | 160 | 0,013 |
| uav_000348 | 600 | 0,636 |
| uav_000404 | 373 | 0,335 |
| uav_000412 | 900 | 0,200 |

**Sınırlar.** 8 px'in altındaki hedefler bulunamıyor. Büyük hedeflerde (> 64 px) dedektör zayıf: test setindeki büyük hedeflerin çoğu yerde duran ya da kadrajdan taşan araçlar, eğitim parçalarında az bulunan bir görünüş; en düşük iki video da bu türden (uav_000412: yerde, tepeden görülen 136 px'lik araç; uav_000286: 5 px, karelerin yarısında görünmüyor).

**Hızlandırıcı / yalnız CPU.** Aynı hat hızlandırıcı kapalıyken (`--cpu`, dedektör onnxruntime ile A53'te) bir test videosunda (uav_000042) ölçüldü: dedektör parça başına 2.440 ms (C7x'te ~34 ms, ~71 kat), modül çağrısı 17,1 sn (C7x'le ~0,3 sn), sistem 0,57 FPS. Bu videoda başarı AUC'si iki durumda da aynı (0,239). Bilgisayarda nicemlenmemiş (kayan noktalı) modelle test setinde başarı AUC'si 0,362; INT8 nicemlemenin etkisi küçük.

## Demo videosu

YouTube: https://youtu.be/gMuXlGPtd1g

Videoda kart üzerinde `src/canli.py --gercek-zamanli` çalışır: hedefin kutusu, modülün durumu (doğrulandı / kurtarıldı), hedef küçükken köşede onu büyüten pencere ve üst şeritte dedektörün C7x/TIDL'de çalıştığı ile FPS görünür. Oynatılan videolar test setindendir (`uav_000019`, `uav_000348`, `uav_000016`): eğitimde hiç kullanılmamış, sabit kuralla seçilmiş UAV-Anti-UAV Test videoları; sırayla ve tekrar etmeden oynatılır. Videolar kamera gibi kendi hızında akar; kart yetişemediği kareleri atlar ve her zaman en güncel kareyi işler. İşlem kartta canlı yapılır, sonuç tarayıcıya yayınlanır.

## Bu yarışmadaki katkı

Proje, bir lisans dersi (Sayısal Görüntü İşleme) için geliştirilen kurtarma modülünden türetildi. Ders projesinde modül bilgisayarda, büyük bir dedektörle (YOLO11s) ve hazır takipçi sonuç dosyalarıyla ölçüldü. Asıl bulgu şuydu: kalan hatanın darboğazı hedefi bulamamak değil, adaylar arasından hangisinin hedef olduğunu ayırt edememek.

Bu yarışma süresinde yapılanlar:
- Dedektör, TIDL'in kanıtlanmış mimarisi YOLOX-s-lite olarak bu veriyle yeniden eğitildi ve AM67A için derlendi. Ders projesindeki model bu çipte çalıştırılamıyordu.
- Takipçi (VitTrack) kart için onnxruntime'a aktarıldı.
- Seçici, kart hattının kendi çıktılarıyla baştan eğitildi ve kartta scikit-learn gerekmesin diye numpy'a aktarıldı.
- Sistemin tamamı O1'de kuruldu, değerlendirme betiği ve test seti hazırlandı, canlı gösterim uygulaması yazıldı.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): kod yazımı (eğitim, dışa aktarma, kart üzerindeki uygulama), deney düzeninin kurulması ve belgeleme. Kararlar ve ölçümler takımın denetiminde yapıldı.

## Takım ve lisans

- **Takım:** ATMOSPHERE AIR TO AIR
- **Takım Kaptanı:** miraacyagmur
- **Üyeler:** miraacyagmur
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - UAV-Anti-UAV veri seti (arXiv 2512.07385): veri setinin kendi lisans sözleşmesi (akademik araştırma kullanımı). Veri setinin kendisi repoda yoktur; `test-seti/` yalnız Test bölümünden 12 videonun ilk 900 karesini içerir.
  - VitTrack (OpenCV Zoo): Apache-2.0
  - YOLOX (Megvii), OpenMMLab MMDetection ve TI edgeai-mmdetection: Apache-2.0 (ve TI'ın BSD-3-Clause lisanslı eklentileri)
  - TI edgeai-tidl-tools ve onnxruntime: TI ve MIT lisansları
  - OpenCV: Apache-2.0; numpy: BSD-3-Clause
