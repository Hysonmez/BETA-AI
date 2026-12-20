# YouthX kumaş dedektörü

## 17 Aralık okul arşivi

Bu deney 750 gönderilik bir anlık görüntüyü kullanır. Aynı JPEG içeriğine sahip 69 fazladan gönderi çıkarıldı. Kalan 681 farklı JPEG içinde farklı kutularla işaretlenmiş 48 görüntü, kod veya sınıfı çelişen 2 görüntü ve hedef dışı sınıf içeren 23 görüntü kullanılmadı. Bu eleme orijinal arşivi değiştirmez. Birden çok eleme kuralına uyan görüntü ilk uygulanan kurala sayıldı.

| Küme | K kodları | Kusurlu | Temiz | Kutu |
| --- | --- | ---: | ---: | ---: |
| Eğitim | 01, 09, 12 | 422 | 12 | 607 |
| Doğrulama | 06, 07, 10, 11 | 62 | 3 | 84 |
| Test | 02, 03, 04, 08, 13 | 94 | 15 | 146 |

K012 ile K12 aynı grupta tutuldu. Aynı numunenin farklı kodlarla çekilmiş olma olasılığı var. Bu değerlendirme yalnızca kayıtlı grupları ayırır. Birbirine çok benzeyen kareler görsel olarak elenmedi. Etiketleri öğrenciler verdi. Dokuma, yabancı cisim ve diğer sınıfları bu deneyde yer almıyor. Boş düzenek örneği bulunmadığından bu model kumaş varlığını doğrulamaz.

## Çalıştırma

Takım dizininde Pillow kurulu bir Python ile aşağıdaki komutu çalıştırın. Hedef arşiv yeni bir dosya olmalı.

```sh
python3 training/prepare_detector.py ~/Downloads/youthx-numuneler.jsonl runs/YouthX750.zip
shasum -a 256 runs/YouthX750.zip
```

Colab üzerinde T4 GPU seçin ve YouthX-Colab.ipynb dosyasını açın. Hazırlanan ZIP dosyasını Dosyalar panelinden oturum alanına yükleyin. Defterin ikinci kod hücresindeki SHA-256 değeri özgün ZIP içindir. Yeni bir ZIP hazırladığınızda dosya adını ve özeti güncelleyin. Kod hücrelerini sırayla çalıştırın. Defter eğitim betiğinin bir kopyasını içerir.

Çıktı paketindeki best.pt doğrulama kümesiyle seçilir. best.onnx sabit 512 × 512 boyutunda RGB girdi kullanır. Ön işlem en boy oranını korur, kenarları 114 ile doldurur, kanalları NCHW sırasına taşır ve 255'e böler. Ham çıktı sırasıyla merkez x, merkez y, genişlik, yükseklik ve dört sınıf puanını içerir. Sınıf sırası yağ, renk veya boya lekesi, delik veya yırtık ve yüzey kesiğidir. Kutu bastırma modelin dışındadır. Bu giriş, mevcut 8 × 8 özellik tabanlı baseline.onnx ile değiştirilemez.

## CPU kontrolü

NumPy, OpenCV ve ONNX Runtime kurulu olmalı. İndirilen modeli takım dizinindeki runs/okul-model klasörüne çıkardıktan sonra aşağıdaki komutu çalıştırın.

```sh
python3 training/check_detector.py runs/okul-model/best.onnx runs/YouthX750.zip --threshold 0.25
```

Bu kontrol, en az bir kutu çıktığında o kareyi alarm sayar. Etiket veya konumun doğru olduğunu göstermez. Sınıfa ve konuma duyarlı mAP sonuçları için metrics.json dosyasını inceleyin. Canlı durdurma kararı için ayrıca Gemstone kamerasından gelen bağımsız karelerle sınama gerekir. Ham verileri ve ağırlıkları açık depoya eklemeyin.

## İlk deneme sonuçları

Tesla T4 üzerinde eğitim 28 tur sürdü. Colab testinde mAP50 %19,93 ve mAP50–95 %5,93 çıktı. Mac üzerinde ONNX Runtime ile yapılan kontrolde 0,25 güven eşiğinde 94 kusurlu karenin 54'ünde alarm oluştu. 15 temiz karenin birinde yanlış alarm vardı. Sınıf ve bölge birlikte kontrol edildiğinde 26 kusurlu karede en az bir doğru eşleşme bulundu. Bu ikinci kontrol, her işaret için aynı sınıftan en fazla bir tahmini kabul eder ve kesişim alanının birleşim alanına oranı en az 0,50 olmalıdır.

| Sınıf | Colab AP50 | ONNX doğru eşleşme / işaret |
| --- | ---: | ---: |
| Yağ | %11,4 | 2 / 47 |
| Boya veya renk lekesi | %34,2 | 9 / 51 |
| Delik veya yırtık | %30,0 | 15 / 31 |
| Çizik veya yüzey kesiği | %4,2 | 0 / 17 |

AP50 birden çok güven eşiğindeki tahminleri değerlendirir. Sabit eşik sonuçlarıyla aynı ölçüm değildir. Bu model henüz otomatik durdurma için uygun görülmedi. Yeni eğitim için yağ lekelerini ve yüzey kesiklerini ayrı ayrı, sabit ışık ve net odakla, aynı kumaşın temiz bölgeleriyle birlikte kaydedin. Kumaş kodunun fotoğrafçıya göre değişmemesi gerekir.
