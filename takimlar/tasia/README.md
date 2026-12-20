# Ay Yüzeyinde Akıllı Geçiş Kararı

Ay rover'ının kamerasından gelen görüntüyü kart üzerinde segmentlere ayırıp (GÜVENLİ / RİSKLİ / ENGEL) önündeki zeminde sol, orta, sağ şeritlerden en güvenli olanı seçen ya da DUR kararı veren uç yapay zekâ uygulaması.

## Problem ve kullanım senaryosu

Ay'da bir rover ile Dünya arasındaki iletişimde saniyeler mertebesinde gecikme ve dar bant genişliği vardır; her kareyi Dünya'ya gönderip karar beklemek rover'ı yavaşlatır ve kaya/krater çarpışması riskini artırır. Bu yüzden geçilebilirlik kararı rover üzerinde, düşük güçlü bir uç işlemcide ve internet/bulut olmadan verilmelidir. Uygulama her karede zemini piksel düzeyinde GÜVENLİ (düz toprak, ana kaya), RİSKLİ (gevşek kum) ve ENGEL (büyük kaya) olarak sınıflandırır; görüntünün alt yarısını (rover'ın hemen önü) sol/orta/sağ şeritlere bölüp her şeridin maliyetini hesaplar ve en düşük maliyetli şeridi seçer. Tüm şeritler riskliyse ya da engel içeriyorsa DUR kararı verir.

## Donanım düzeneği

- T3 Gemstone O1 (AM67A, TIDL hızlandırıcısı). Geliştirme ve ölçüm T3'ün uzaktan erişim kartıyla yapılmıştır.
- Takımın yaptığı 4 tekerlekli rover: Arduino Mega + 2 adet BTS7960 motor sürücü (her yanda 2 DC motor).
- Kamera: USB web kamerası (PK-910H, 1280×720), rover'ın ön kenarında, zeminden ~20 cm yükseklikte, ~25° aşağı bakacak şekilde.
- Ortam: ay yüzeyine benzer, açık havada taşlık/çakıllı arazi (beton zemin, çakıl alanları, iri kireçtaşı kayalar).
- Kamera görüntüleri `src/kamera_kayit.py` ile kaydedilip karta görüntü/video dosyası olarak verilir; kartta kamera bağlıysa (`/dev/videoX`) `src/demo.py` aynı kodla canlı kamera ile de çalışır.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek paket gerekmez (onnxruntime, numpy ve OpenCV referans ortamda bulunur).
# Model dosyası model/model.onnx, TIDL derleme çıktıları model/tidl/ altındadır.
sudo su
source /opt/t3-edgeai-env

# Uygulamayı çalıştırma (video dosyası, kamera ya da görüntü klasörü)
python3 src/demo.py --girdi arazi.mp4 --cikti demo_cikti.mp4   # ya da --girdi /dev/video2 (kamera)

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim tasia
```

## Model

- **Mimari:** UNet, MobileNetV2 kodlayıcı (segmentation_models_pytorch), giriş 256×256 RGB, çıkış 3 sınıf logit
- **Model biçimi:** ONNX (opset 11, sabit giriş boyutu)
- **Model dosyaları:** [`model/model.onnx`](model/model.onnx) (onnxsim ile sadeleştirilmiş), TIDL derleme çıktıları `model/tidl/`
- **Görev türü:** semantik segmentasyon + kural tabanlı geçiş kararı (SOL / ORTA / SAG / DUR)
- **Başarım metriği ve gerekçesi:** mIoU (ortalama kesişim/birleşim). Karar katmanı şeritlerdeki ENGEL ve RİSKLİ piksel oranlarına dayandığı için her sınıfın piksel düzeyinde doğru bulunması gerekir; piksel doğruluğu baskın GÜVENLİ sınıfı yüzünden yanıltıcı olur, mIoU ise her sınıfa eşit ağırlık verir. Güvenlik açısından kritik olan ENGEL sınıfının IoU ve recall değerleri ek metrik olarak ayrıca raporlanır.
- **Eğitim verisi:** İki aşama. (1) Ön eğitim: AI4Mars (NASA JPL, Curiosity/Opportunity/Spirit Mars yüzeyi görüntüleri, insan etiketli; HuggingFace `hassanjbara/AI4MARS`). Eşleme: toprak ve ana kaya → GÜVENLİ, kum → RİSKLİ, büyük kaya → ENGEL, etiketsiz → 255 (yok sayılır). 3000 kare, 256×256'ya ölçeklendi; %90 eğitim / %10 doğrulama. (2) İnce ayar: takımın kendi çektiği 41 arazi fotoğrafı (640×360). Etiketleme: önce klasik görüntü işlemeyle (Lab renk sapması + yerel doku) otomatik ön-maske çıkarıldı, sonra takım üyeleri her kareyi tarayıcı tabanlı bir boyama aracıyla elle düzeltti (38/41 kare elle düzeltildi, 3 karede ön-maske kullanıldı). Kişi, ayak, araç görünen 8 kare veri setinden çıkarıldı. Veri seti repoda paylaşılmamıştır.
- **Test verisi:** `test-seti/` altında 29 kare (640×360), aynı kamerayla aynı gün çekilmiş, elle maskelenmiş; sınıf dağılımı ≈ %79 GÜVENLİ, %9 RİSKLİ, %12 ENGEL. Ayrım sahne grubu düzeyinde yapıldı: art arda çekilmiş, birbirine çok benzeyen kareler her zaman aynı tarafa (eğitim ya da test) konuldu; test sahneleri (düz zemin, çakıl alanları, sağda/solda/ortada tek kaya, önü kayalarla kapalı DUR sahneleri) taşların farklı yerleşimleriyle çekildi. Test kareleri eğitimde, ince ayarın model seçiminde ve TIDL kalibrasyonunda kullanılmadı; test seti yalnızca eğitim bittikten sonra bir kez ölçüm için kullanıldı. Biçim: segmentasyon (`goruntuler/*.jpg`, `maskeler/*.png`, `siniflar.txt`); `kaynak.csv` her örneğin orijinal kare adını verir.
- **Eğitim süreci:** (1) AI4Mars ön eğitimi: Google Colab, T4 GPU; ImageNet ön-eğitimli kodlayıcıyla 10 epoch, AdamW (lr 3e-4), kosinüs öğrenme oranı, çapraz entropi (255 yok sayılır), yatay çevirme ve parlaklık artırımı ([`training/egit.py`](training/egit.py)). (2) Arazi ince ayarı: (1)'in ağırlıklarından başlayarak 41 arazi karesiyle 40 epoch, CPU (2 çekirdek, ~5 dk), AdamW (lr 2e-4), kosinüs; kayıp = sınıf ağırlıklı çapraz entropi (1.0/1.5/2.0) + Dice; rastgele kırpma (%70–100), yatay çevirme, parlaklık/renk artırımı ([`training/ince_ayar.py`](training/ince_ayar.py)). Son epoch'un ağırlıkları kullanıldı (test setine göre seçim yapılmadı).
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_08_00 (SDK 11.0, AM67A/J722S), x86 Ubuntu üzerinde ONNX Runtime `TIDLCompilationProvider`. PyTorch'tan alınan ONNX önce `onnxsim` ile sadeleştirildi (Resize öncesindeki Shape/Slice/Concat zincirleri sabitlendi; bu yapılmadan TIDL katmanları "bilinmeyen boyut" diyerek reddediyordu). 8 bit nicemleme, `accuracy_level=1`, 24 kalibrasyon karesi × 5 iterasyon. Kalibrasyon kareleri eğitim setinden alındı (test karesi kullanılmadı). Derleme çıktıları `model/tidl/` altındadır. x86 TIDL emülasyonunda test setinde 8 bit mIoU 0,797, float mIoU 0,798: nicemleme kaybı ihmal edilebilir düzeydedir. Betik: [`training/tidl_derle.py`](training/tidl_derle.py).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modelin tamamı (127 düğüm: 63 Conv, 35 Clip/ReLU6, 10 ReLU, 10 Add, 5 Resize, 4 Concat) tek alt-grafik olarak C7x/MMA hızlandırıcısında çalışır; CPU'da kalan katman yoktur. CPU'da yalnızca ön işleme (yeniden boyutlandırma, normalizasyon), argmax ve şerit kararı yapılır. `model/tidl/` bulunamaz ya da açılamazsa uygulama otomatik olarak CPUExecutionProvider'a geçer.
- **Hazır model kullanıldıysa:** Yalnızca ImageNet ön-eğitimli MobileNetV2 kodlayıcı ağırlıkları (torchvision, BSD-3-Clause); segmentasyon modeli takım tarafından eğitilmiştir.

## Sonuçlar

`test-seti/` (29 kare) üzerinde, TI edgeai-tidl-tools 11.0 x86 emülasyonu ile ölçülmüştür. Fiziksel kart erişimimiz olmadığından FPS ve gecikme kartta ölçülmemiştir; `olcum/calistir.py` kartta çalıştırıldığında `sonuc.json`'a yazılır.

| Model | mIoU | IoU GÜVENLİ | IoU RİSKLİ | IoU ENGEL | Recall ENGEL |
|---|---|---|---|---|---|
| Yalnız AI4Mars (Mars verisi) | 0,254 | 0,725 | 0,000 | 0,037 | 0,037 |
| + arazi ince ayarı (float) | **0,798** | 0,912 | 0,679 | 0,803 | 0,983 |
| + arazi ince ayarı, TIDL 8 bit | **0,797** | 0,913 | 0,648 | 0,829 | – |

Yalnız Mars verisiyle eğitilen model gerçek arazide iri kayaların yalnızca %4'ünü buluyordu (alan farkı: Mars görüntüleri kızıl, düşük kontrastlı; bizim arazimiz gri beton ve açık renkli kireçtaşı). 41 kendi karemizle yapılan ince ayar ENGEL IoU'sunu 0,04'ten 0,80'e çıkardı. Güvenlik açısından en önemli ölçüt olan ENGEL recall'u 0,98'dir: model iri kayaları neredeyse hiç kaçırmaz, hataları çoğunlukla kaya kenarlarında ve çakıl/zemin sınırındadır.

AI4Mars doğrulama kümesinde (ön eğitim sırasında): mIoU 0,71; IoU GÜVENLİ 0,97, RİSKLİ 0,86, ENGEL ≈0,30.

## Demo videosu

https://youtu.be/FwI9Y-u0ai4 — Sol: dış çekim (telefon). Sağ: rover kamerasının aynı andaki kaydı, repodaki modelle işlenmiş hali. Fiziksel T3-GEM-O1 kartımız olmadığından bu çekimde çıkarım laptopta CPU ile yapıldı; aynı model T3-GEM-O1 TIDL hızlandırıcısı için derlenmiştir.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): şartname analizi; eğitim, ince ayar, TIDL derleme, değerlendirme, demo ve veri toplama betiklerinin yazımı; otomatik ön-maske üretimi ve maske düzeltme aracı; README taslağı. Fotoğraf çekimi, maskelerin elle düzeltilmesi, rover ve düzenek takım tarafından yapıldı.

## Takım ve lisans

- **Takım:** tasia
- **Takım Kaptanı:** nasya12
- **Üyeler:** nasya12, huma63, kubragurler0611-hue, ilay06-hub
- **Danışman:** var
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** AI4Mars veri seti (NASA JPL; kullanım koşulları için veri setinin sayfasına bakınız), segmentation_models_pytorch (MIT), PyTorch (BSD-3-Clause), ONNX Runtime (MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause)
