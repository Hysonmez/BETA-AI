# Ay Yüzeyinde Akıllı Geçiş Kararı

Ay rover'ının kamerasından gelen görüntüyü kart üzerinde segmentlere ayırıp (GÜVENLİ / RİSKLİ / ENGEL) önündeki zeminde sol, orta, sağ şeritlerden en güvenli olanı seçen ya da DUR kararı veren uç yapay zekâ uygulaması.

## Problem ve kullanım senaryosu

Ay'da bir rover ile Dünya arasındaki iletişimde saniyeler mertebesinde gecikme ve dar bant genişliği vardır; her kareyi Dünya'ya gönderip karar beklemek rover'ı yavaşlatır ve kaya/krater çarpışması riskini artırır. Bu yüzden geçilebilirlik kararı rover üzerinde, düşük güçlü bir uç işlemcide ve internet/bulut olmadan verilmelidir. Uygulama her karede zemini piksel düzeyinde GÜVENLİ (düz toprak, ana kaya), RİSKLİ (gevşek kum) ve ENGEL (büyük kaya) olarak sınıflandırır; görüntünün alt yarısını (rover'ın hemen önü) sol/orta/sağ şeritlere bölüp her şeridin maliyetini hesaplar ve en düşük maliyetli şeridi seçer. Tüm şeritler riskliyse ya da engel içeriyorsa DUR kararı verir.

## Donanım düzeneği

- T3 Gemstone O1 (AM67A, TIDL hızlandırıcısı). Geliştirme ve ölçüm T3'ün uzaktan erişim kartıyla yapılmıştır.
- Ay yüzeyi maketi (kum, çakıl, kayalar) ve üzerinde hareket eden rover; maket görüntüleri kamerayla kaydedilip karta video/görüntü dosyası olarak verilir. Kart üzerinde kamera bağlıysa (`/dev/videoX`) aynı kod canlı kamera ile de çalışır.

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
python3 src/demo.py --girdi demo/maket.mp4 --cikti demo_cikti.mp4

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim tasia
```

## Model

- **Mimari:** UNet, MobileNetV2 kodlayıcı (segmentation_models_pytorch), giriş 256×256 RGB, çıkış 3 sınıf logit
- **Model biçimi:** ONNX (opset 11, sabit giriş boyutu)
- **Model dosyaları:** [`model/model.onnx`](model/model.onnx) (onnxsim ile sadeleştirilmiş), TIDL derleme çıktıları `model/tidl/`
- **Görev türü:** semantik segmentasyon + kural tabanlı geçiş kararı (SOL / ORTA / SAG / DUR)
- **Başarım metriği ve gerekçesi:** mIoU (ortalama kesişim/birleşim). Karar katmanı şeritlerdeki ENGEL ve RİSKLİ piksel oranlarına dayandığı için her sınıfın piksel düzeyinde doğru bulunması gerekir; piksel doğruluğu baskın GÜVENLİ sınıfı yüzünden yanıltıcı olur, mIoU ise her sınıfa eşit ağırlık verir. Güvenlik açısından kritik olan ENGEL sınıfının IoU ve recall değerleri ek metrik olarak ayrıca raporlanır.
- **Eğitim verisi:** AI4Mars (NASA JPL, Curiosity/Opportunity/Spirit Mars yüzeyi görüntüleri, insan etiketli; HuggingFace `hassanjbara/AI4MARS`). Eşleme: toprak ve ana kaya → GÜVENLİ, kum → RİSKLİ, büyük kaya → ENGEL, etiketsiz → 255 (yok sayılır). 3000 kare, 256×256'ya ölçeklendi; %90 eğitim / %10 doğrulama.
- **Test verisi:** `test-seti/` klasöründeki görüntüler takımın kendi kurduğu ay yüzeyi maketinden çekilmiş, elle maskelenmiş karelerdir. Bu kareler eğitimde ve TIDL kalibrasyonunda kullanılmamıştır; model maket görüntülerini ilk kez test sırasında görür. Biçim: segmentasyon (`goruntuler/*.jpg`, `maskeler/*.png`, `siniflar.txt`).
- **Eğitim süreci:** Google Colab, T4 GPU; ImageNet ön-eğitimli kodlayıcıyla 10 epoch ince ayar, AdamW (lr 3e-4), kosinüs öğrenme oranı, çapraz entropi (255 yok sayılır), yatay çevirme ve parlaklık artırımı. Betik: [`training/egit.py`](training/egit.py).
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_08_00 (SDK 11.0, AM67A/J722S), x86 Ubuntu üzerinde ONNX Runtime `TIDLCompilationProvider`. PyTorch'tan alınan ONNX önce `onnxsim` ile sadeleştirildi (Resize öncesindeki Shape/Slice/Concat zincirleri sabitlendi; bu yapılmadan TIDL katmanları "bilinmeyen boyut" diyerek reddediyordu). 8 bit nicemleme, `accuracy_level=1`, 24 kalibrasyon karesi × 5 iterasyon. Kalibrasyon kareleri test setinden ve maketten bağımsızdır (scikit-image örnek görüntülerinden — ay yüzeyi, çakıl vb. — rastgele kırpılmış kareler). Derleme çıktıları `model/tidl/` altındadır. x86 emülasyonunda 8 bit TIDL çıktısı ile float model arasında piksel düzeyinde ortalama %95,9 uyum ölçüldü. Betik: [`training/tidl_derle.py`](training/tidl_derle.py).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Modelin tamamı (127 düğüm: 63 Conv, 35 Clip/ReLU6, 10 ReLU, 10 Add, 5 Resize, 4 Concat) tek alt-grafik olarak C7x/MMA hızlandırıcısında çalışır; CPU'da kalan katman yoktur. CPU'da yalnızca ön işleme (yeniden boyutlandırma, normalizasyon), argmax ve şerit kararı yapılır. `model/tidl/` bulunamaz ya da açılamazsa uygulama otomatik olarak CPUExecutionProvider'a geçer.
- **Hazır model kullanıldıysa:** Yalnızca ImageNet ön-eğitimli MobileNetV2 kodlayıcı ağırlıkları (torchvision, BSD-3-Clause); segmentasyon modeli takım tarafından eğitilmiştir.

## Sonuçlar

[`olcum/calistir.py` ile kartta ölçüm sonrası doldurulacak]

| | Değer |
|---|---|
| mIoU | |
| FPS | |
| Gecikme ortalama / p95 (ms) | |

AI4Mars doğrulama kümesinde (eğitim sırasında): mIoU 0,71; IoU GÜVENLİ 0,97, RİSKLİ 0,86, ENGEL ≈0,30.

## Demo videosu

[YouTube bağlantısı eklenecek]

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): şartname analizi, eğitim/değerlendirme/demo betiklerinin yazımı ve README taslağı.

## Takım ve lisans

- **Takım:** tasia
- **Takım Kaptanı:** nasya12
- **Üyeler:** [GitHub kullanıcı adları]
- **Danışman:** var
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** AI4Mars veri seti (NASA JPL; kullanım koşulları için veri setinin sayfasına bakınız), segmentation_models_pytorch (MIT), PyTorch (BSD-3-Clause), ONNX Runtime (MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause)
