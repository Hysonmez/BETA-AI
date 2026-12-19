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
python3 src/canli.py --kaynak test-seti/girdi/uav_000098.mp4 --hedef test-seti/hedef/uav_000098.txt --yan-yana --kaynak-hizinda
# tarayıcı: http://<kart-ip>:8766/   (canlı kamera: --kaynak 0)

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim iha-takip
```

## Model

- **Mimari:** Üç parçalı hibrit takipçi.
  1. Dedektör: YOLOX-s-lite (ReLU, TIDL uyumlu), giriş 640×640, tek sınıf `iha`. Kare 320×320 parçalara bölünüp (komşular en az 48 px örtüşür) her parça 2 kat büyütülerek aranır; küçültülmüş tüm kare de ayrıca aranır. Küçük hedef böylece ağın en ince katmanında (adım 8) 2–4 hücreye düşer.
  2. Takipçi: VitTrack (OpenCV Zoo), her karede. Kartın OpenCV'sinde bulunmadığı için onnxruntime ile çalıştırılır; ön ve son işlem OpenCV'nin `TrackerVit` uygulamasının birebir aktarımıdır (bilgisayarda 7 videoda 3.448 karenin hepsinde aynı kutu).
  3. Kurtarma modülü: doğrulama + 18 ölçülü gradient boosting seçici + geri besleme (`src/kurtarma.py`).
- **Model biçimi:** ONNX + TIDL derlemesi (dedektör), ONNX (takipçi), numpy dizileri (seçici, `secici.npz`; kartta scikit-learn gerekmez).
- **Model dosyaları:** `model/` altında.
- **Görev türü:** Tek nesne takibi (hedef ilk karede verilir), tespitle desteklenir.
- **Başarım metriği ve gerekçesi:** Başarı AUC'si (OPE). Tek nesne takibinin standart ölçüsüdür (OTB, LaSOT, UAV-Anti-UAV). IoU eşiği 0'dan 1'e 21 adımda taranır; her eşikte IoU'su eşiği geçen karelerin oranı alınır ve ortalanır. Video başına hesaplanır, videolar üzerinden ortalanır. Yalnız hedefin görünür olduğu kareler sayılır. Tek bir IoU eşiğine bağlı kalmaz: hem hedefin bulunup bulunmadığını hem kutunun ne kadar oturduğunu ölçer. `sonuc.json` aynı çalıştırmada takipçinin tek başına AUC'sini de verir (`auc_takipci_tek`). Böylece modülün katkısı ayrı bir deneye gerek kalmadan aynı ölçümde görülür. Ek ölçüler: kayıp kare oranı (IoU < 0,1) ve 20 px merkez hatası içindeki karelerin oranı.
- **Eğitim verisi:** UAV-Anti-UAV (arXiv 2512.07385), havadan havaya İHA takip veri seti. Dedektör, Train bölümündeki 1.400 videonun karelerinden kesilen 320×320 parçalarla eğitildi: 1.194 videodan 19.537 eğitim parçası, ayrı 134 videodan 1.853 doğrulama parçası. Her 60. kare kullanıldı, hedef kutuları veri setinin kendi etiketleri. Seçici, Test bölümünün test setine girmeyen 408 videosunda, kart hattının kendi koduyla çıkarılan adaylarla eğitildi (`training/secici_veri.py`).
- **Test verisi:** `test-seti/` = UAV-Anti-UAV Test bölümünden 12 video, her birinin ilk 900 karesi (toplam 5.501 kare, 30 kare/sn, 856×480 / 1280×720 / 720×480). Seçim kuralı sonuca bakılmadan sabitlendi: Test bölümünün 420 videosu ad sırasına dizilir, 20261220 tohumuyla karıştırılır, hedefin ilk karede görünür ve en az 4×4 px olduğu ilk 12 video alınır (`training/test_seti_hazirla.py`). Dedektör yalnız Train bölümünü, seçici yalnız bu 12 video dışındaki Test videolarını gördü. Kareler kaynaktakiyle bit bit aynıdır (yeniden kodlamadan kesildi). Biçim: `girdi/<ad>.mp4` ve `hedef/<ad>.txt`; hedef dosyasında her satır bir karedir: `x,y,genişlik,yükseklik,görünür`.
- **Eğitim süreci:** Dedektör, OpenMMLab'ın COCO'da eğitilmiş YOLOX-s ağırlığından başlatıldı (etkinleştirmeler ReLU'ya çevrildi, sınıf başlığı tek sınıf için yeniden) ve bu veriyle 30 tur eğitildi. Ortam: RTX 5070 Laptop GPU (8 GB), torch 2.11 + CUDA 12.8, TI edgeai-mmdetection r11 yapılandırması (`training/egit_win.py`; TI'ın torch 2.4'e sabit ortamı bu GPU'yu desteklemediği için). Toplu boyut 16, karma duyarlık, SGD; 2 tur ısınma, kosinüs öğrenme hızı, son 5 tur veri artırmasız. Veri artırma: Mosaic, 0,75–1,75 ölçekli rastgele afin, HSV, yatay çevirme, 512–768 arası çok ölçekli eğitim; küçük hedefi silikleştirdiği için MixUp kullanılmadı. Süre ~3,2 saat. Doğrulama mAP@0.5'in turlara göre seyri: `training/egitim_s_dogrulama.csv`. En iyi doğrulama mAP@0.5: 0,679 (tur 30). Seçici: HistGradientBoosting (400 ağaç, 31 yaprak); kart hattının kendi koduyla 408 videodan çıkarılan adaylar üzerinde video bazlı 5 katlı çapraz doğrulamada ROC-AUC 0,906. Kabul eşikleri, test setine dokunmadan, seçici verisinden ayrılmış 102 ayar videosunda geri beslemeli hattın kendisiyle seçildi (`training/hat_ayar.py`).
- **Hızlandırıcıya derleme:** TI edgeai-mmdetection'ın `torch2onnx`'iyle ONNX + prototxt; edgeai-tidl-tools 11_00_06_00 ile AM67A için derleme (`advanced_options:c7x_firmware_version=11_00_00_00`). INT8 nicemleme, tespit başlığının girişleri 16 bit, 32 eğitim parçasıyla kalibrasyon. Kutu çözme ve NMS TIDL'in tespit katmanında (`meta_arch_type 6`). Betikler: `training/disa_aktar_derle.sh`, `training/derle.py`.
- **Hızlandırıcıda / CPU'da çalışan kısım:** C7x/MMA: dedektör ağının tamamı, kutu çözme ve NMS dahil (TIDL derlemesinde 269/269 düğüm, tek alt çizge). A53: video çözme, parçaların boyutlandırılması, VitTrack (onnxruntime CPU, 4 iş parçacığı), 18 ölçünün hesabı, seçici (numpy) ve geri besleme mantığı. Takipçiyi de C7x'e taşımak denendi (`training/takipci_derle.py`: 16 bit, 203 düğümün 201'i tek alt çizgede derlendi), ancak kartta oturum açılırken süreç çöktüğü için kullanılmadı; takipçi A53'te kalır.
- **Hazır model kullanıldıysa:** VitTrack: OpenCV Zoo `object_tracking_vittrack` (Apache-2.0), değiştirilmeden kullanıldı. Dedektörün başlangıç ağırlığı: OpenMMLab YOLOX-s COCO (Apache-2.0); üzerine bu veriyle eğitildi.

## Sonuçlar

Kartta `olcum/calistir.py` ile `test-seti/` üzerinde (12 video, 5501 kare), dedektör TIDL ile C7x/MMA'da:

| | Takipçi tek başına (VitTrack) | Takipçi + kurtarma modülü (sistem) |
|---|---|---|
| **Başarı AUC (metrik)** | 0,217 | **0,359** |
| Kayıp kare oranı (IoU < 0,1) | %47,5 | %28,3 |
| 20 px içindeki kareler | %47,3 | %67,2 |

| | Değer |
|---|---|
| Başarı AUC (sistem) | 0,359 |
| FPS (sistem: video çözme + takip + modül) | 12,6 |
| Gecikme ortalama / p95 (ms) | 79,5 / 325,1 |
| Dedektör, parça başına (C7x) | 34,4 ms |
| Takipçi, kare başına (A53) | 41,8 ms |
| Modül çağrısı (10 karede bir: tüm kare arama + seçici) | 316,5 ms |
| Modül çağrısı / kurtarma / yeniden başlatma | 541 / 88 / 66 |

Video başına:

| Video | Kare | Takipçi tek başına | Sistem |
|---|---|---|---|
| uav_000016 | 900 | 0,320 | 0,636 |
| uav_000019 | 608 | 0,275 | 0,637 |
| uav_000042 | 142 | 0,034 | 0,239 |
| uav_000073 | 177 | 0,101 | 0,236 |
| uav_000074 | 130 | 0,015 | 0,316 |
| uav_000098 | 463 | 0,194 | 0,314 |
| uav_000218 | 148 | 0,030 | 0,293 |
| uav_000230 | 900 | 0,361 | 0,448 |
| uav_000286 | 160 | 0,039 | 0,013 |
| uav_000348 | 600 | 0,565 | 0,636 |
| uav_000404 | 373 | 0,234 | 0,335 |
| uav_000412 | 900 | 0,443 | 0,200 |

**Hedef boyutuna göre** (test seti, hedefin görünür olduğu 5.093 kare; boy = kutunun uzun kenarı; `training/boy_analizi.py`). Dedektör sütunları: o karede hedefi IoU ≥ 0,5 ile örten bir tespit var mı. Takip sütunları: kartın kare kare kutularında IoU ≥ 0,5 olan karelerin oranı.

| Hedef boyu | Kare | Dedektör, güven ≥ 0,3 | Dedektör, güven ≥ 0,5 | Takipçi tek başına | Sistem |
|---|---|---|---|---|---|
| < 8 px | 407 | %0,7 | %0,0 | %0,2 | %0,2 |
| 8–16 px | 945 | %25,0 | %15,1 | %9,5 | %30,1 |
| 16–32 px | 803 | %66,0 | %58,3 | %56,0 | %69,9 |
| 32–64 px | 1.192 | %78,4 | %69,8 | %50,3 | %84,1 |
| > 64 px | 1.746 | %42,5 | %39,1 | %35,2 | %43,0 |
| Hepsi | 5.093 | %48,0 | %41,7 | %34,5 | %51,0 |

8 px'in altındaki hedefler bulunamıyor. Büyük hedeflerde (> 64 px) dedektör zayıf: test setindeki büyük hedeflerin çoğu yerde duran ya da kadrajdan taşan araçlar, eğitim parçalarında az bulunan bir görünüş. Örnek kareler (yeşil gerçek kutu, sarı tespit): [docs/boy_ornekler.png](docs/boy_ornekler.png).

**Hızlandırıcı / yalnız CPU.** Aynı hat hızlandırıcı kapalıyken (`--cpu`, dedektör onnxruntime ile A53'te) bir test videosunda (uav_000042) ölçüldü: dedektör parça başına 2.440 ms (C7x'te 34 ms, ~71 kat), modül çağrısı 17,1 sn (C7x'le 0,32 sn), sistem 0,57 FPS (C7x'le 12,8 FPS). Bu videoda AUC iki durumda da aynı (0,239). Takipçi her iki durumda da A53'te çalışır (kare başına ~42 ms). Jürinin betiğinin kartta yazdığı sonuç: [docs/kart_sonuc.json](docs/kart_sonuc.json).

Bilgisayarda aynı test setinde, nicemlenmemiş (kayan noktalı) modelle sistem 0,362, takipçi tek başına 0,211 verdi; INT8 nicemlemenin sistem başarımına etkisi küçük (0,362 → 0,359).

**Modül neyi düzeltiyor, nerede bozuyor.** 12 videonun 10'unda sistem takipçiden iyi; hedefin birkaç piksel olduğu videolarda takipçi ilk saniyelerde kaybolup yanlış nesneye kilitleniyor (uav_000074: 0,015 → 0,316; uav_000218: 0,030 → 0,293). İki videoda kötüleşme var: uav_000412'de hedef büyük (ortanca 136 px) ve yerde, kamera tepeden bakıyor; 10 yeniden başlatma takipçinin kalıbını dedektörün kutusuyla değiştiriyor ve iz bozuluyor (0,443 → 0,200); olası neden, büyük hedefte dedektör kutusunun boyutu takipçininkinden kötü oturuyor (doğrulanmadı). uav_000286'da hedef 5 px ve görüntünün yarısında görünmüyor (0,039 → 0,013).

**Geri beslemenin payı.** Eşikler test setine dokunmadan, seçici verisinden ayrılan 102 ayar videosunda seçildi (`training/hat_ayar.py`): orada takipçi tek başına 0,205, modül geri beslemesiz 0,240 (+0,035), geri beslemeli 0,423 (+0,218). Kazancın büyük kısmı, kurtarılan kutuyla takipçinin yeniden başlatılmasından geliyor.

## Demo videosu

YouTube: @@VIDEO_BAGLANTISI@@

Videoda kart üzerinde `src/canli.py --yan-yana` çalışır. Solda sistem (takipçi + kurtarma modülü), sağda aynı takipçinin tek başına hali görünür; üst şeritte dedektörün C7x/TIDL'de çalıştığı ve FPS yazar. Oynatılan video test setindendir (`test-seti/`): eğitimde hiç kullanılmamış, sabit kuralla seçilmiş bir UAV-Anti-UAV Test videosu. İşlem kartta canlı yapılır, sonuç tarayıcıya yayınlanır.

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

- **Takım:** @@TAKIM@@
- **Takım Kaptanı:** @@KAPTAN@@
- **Üyeler:** @@UYELER@@
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - UAV-Anti-UAV veri seti (arXiv 2512.07385): veri setinin kendi lisans sözleşmesi (akademik araştırma kullanımı). Veri setinin kendisi repoda yoktur; `test-seti/` yalnız Test bölümünden 12 videonun ilk 900 karesini içerir.
  - VitTrack (OpenCV Zoo): Apache-2.0
  - YOLOX (Megvii), OpenMMLab MMDetection ve TI edgeai-mmdetection: Apache-2.0 (ve TI'ın BSD-3-Clause lisanslı eklentileri)
  - TI edgeai-tidl-tools ve onnxruntime: TI ve MIT lisansları
  - OpenCV: Apache-2.0; numpy: BSD-3-Clause
