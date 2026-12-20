# YouthX · Delik ve boya

## Renk sürümü

Bu sürüm koyu sprey boyayı ve mavi dahil renkli yazı veya boya izlerini **Boya** olarak gösterir. Delik kararını ayrı verir. Aynı bölgede birbirine yakın iki puan varsa kararsızlık uyarısı gösterir. Arada yabancı bir nesne algıladığında iki sonucu da boş bırakır. Bu durumda nesneyi kaldırıp kumaşı tekrar gösterin. Kutular yaklaşık konumu belirtir.

İlk modeldeki kodlayıcıyı koruduk. Yeni doğrusal katmanları 351 gerçek fotoğraf ve sadece eğitim görüntülerinden türetilmiş 480 örnekle eğittik. Dört iç sınıf delik, koyu boya, renkli iz ve yabancı nesnedir. Siyah nesne ve gölge örneklerini matematiksel olarak ürettik. İlk modelin delik ağırlıklarının %60'ını ve sprey boya ağırlıklarının %35'ini yeni katmanlara kattık. Gemstone her görüntü için kodlayıcıyı bir kez çalıştırır.

### Karşılaştırma

Önceki modelde renkli kalem izleri hedef dışındaydı. Yeni etiketlere göre iki INT8 modelini aynı 160×164 görüntülerde karşılaştırdık. Gruplar örtüşür ve mavi alt grubu görsel incelemeyle seçildi. Sınıfın bulunduğu kareler sayıldı. Bir karedeki ikinci sınıfın doğru olup olmadığı bu sütunlarda ölçülmez.

| Ölçüm | Önceki | Yeni |
| --- | ---: | ---: |
| Mavi izde boya uyarısı | 0/45 | 43/45 |
| Tüm renkli izlerde boya uyarısı | 0/74 | 69/74 |
| Yuvarlak boya izlerinde yanlış delik | 2/15 | 0/15 |
| Yuvarlak boya izlerinde boya uyarısı | 13/15 | 13/15 |
| Delikli fotoğraflarda delik uyarısı | 44/46 | 43/46 |
| Her iki kusurun da olmadığı grupta yanlış alarm | 0/32 | 1/32 |

Renkli iz kararı verildiğinde işaretin yeri, modelin önerdiği bölge içindeki yerel renk farkıyla iyileştirilir. Bu işlem sınıf kararlarını değiştirmez. Mavi iz tespiti olan 43 fotoğrafta kutu merkezi 14×14 etiket maskesi içine önce 40, sonra 41 kez denk geldi. Bu, tam kutu örtüşmesi ölçümü değildir. Yerleştirme ayarı aynı örneklerde denenmiştir.

Yeni tanıma göre 97 test fotoğrafının 92'sinde iki karar da doğru çıktı. Bu veri geliştirme sürecinde daha önce kullanıldı. Bazı görüntüler aynı fiziksel kumaşa ait olabilir. Yeni kumaşlarla canlı doğrulama ayrıca yapılmalıdır.

Gemstone'da önceden kaydedilmiş 10 temiz karede uyarı yoktu. Beş deliğin dördü ve renk lekesi etiketli beş örneğin tümü saptandı. Yüzey denetimi öncesinde 5 boş kareden birinde yanlış delik uyarısı oluştu. Bu kayıtlar modelin geliştirilmesinde kullanıldı.

Ayrı fotoğraflarda yapay olarak oluşturulan 12 siyah nesnenin tümünde model kararı askıya aldı. 12 yapay gölgede bir yanlış boya, sıfır yanlış delik görüldü. Yapay nesneler eğitimde kullanılan yöntemle üretildi. Bunlar gerçek nesne başarımı sayılmaz.

### Renk sürümünü yeniden üretmek için

Önce aşağıdaki ilk sürümün eğitimini çalıştırın. Renk eğitimi için ayrıca OpenCV gerekir. İlk modelin ağırlıkları ve aynı dosya sırasına sahip okul arşivi zorunludur.

```sh
python3 training/train_color.py
python3 training/blend_color.py
python3 training/export_pair.py --root runs/color-v2
PYTHONPATH=src python3 training/check_color.py
make test
```

Kartta güncel `src/youthx/pair.py` ve `runs/dual/` dizininde renk sürümünün `pair.json` ile `pair-int8.onnx` dosyaları bulunmalıdır. Eğitim çıktısı Mac'te `runs/color-v2/` dizinindedir. İlk modelin Mac'teki dosyaları korundu.

## İlk sürüm

İlk sürüm aynı görüntü için iki bağımsız karar verir. Delik etiketi kumaştaki açıklıkları, boya etiketi açık kumaştaki belirgin koyu sprey izlerini kapsar. Kalemle yazılmış ince çizgiler, yağ ve sıradan kıvrımlar boya hedefinin dışındadır. Bu tanım, koyu lekenin kimyasal olarak boya olduğunu kanıtlamaz.

## İlk sürümde veriler ve yöntem

Okul arşivindeki 607 görüntünün küçük önizlemelerini görsel olarak gözden geçirdik. Önceki renk lekesi ve çizik etiketleri karışıktı. Boya için belirgin izleri seçtik, görünen bazı açık delikleri delik etiketine ekledik. 21 belirsiz örneği dışarıda bıraktık. Bunlar görsel değerlendirmeye dayanır ve bağımsız etiket doğrulaması gerektirir. Aynı kumaşın farklı açılardan fotoğrafları bulunabilir. Sıra ve istisnalar `training/train_pair.py` içinde arşivin dosya listesi özetiyle eşleştirilir.

DINOv2-S/14 görüntü kodlayıcısı sabit tutuldu. 398 eğitim görüntüsünde 100 delik ve 87 boya örneği vardı. İki sınıf için 14×14 bölge üzerinde yeni doğrusal katmanlar eğitildi. Her sınıfın en yüksek iki bölge puanının lojistik dönüşüm öncesi ortalaması kullanılır. Eşikler yalnızca eğitim katlarında F1 ile seçildi. Delik eşiği 0,425 ve boya eşiği 0,50. Üç başlangıcın katsayıları ortalandı. ONNX modelinin matris çarpımı ağırlıkları INT8 biçimine dönüştürüldü. Kutular en kuvvetli bölgeyi yaklaşık gösterir. Puanlar kalibre edilmiş olasılıklar değildir.

## Sonuçlar

Aynı telefon fotoğrafları önce 160×164 boyutuna indirildi. Eski YOLO11s önizlemesi için delik ve renk lekesi kutularının varlığı, yeni model için delik ve boya kararları karşılaştırıldı. Eski modelde renk lekesi daha geniş bir etiketti. Eşleşme, iki kararın da doğru olduğu görüntü sayısıdır. Kutu konumu ölçülmedi.

| Ayrılmış grup | Eski eşleşme | Yeni eşleşme | Yeni delik yakalama | Yeni boya yakalama |
| --- | ---: | ---: | ---: | ---: |
| Okul test grubu | 68/108 | 107/108 | 40/41 | Boya örneği yok |
| Doğrulama | 25/65 | 64/65 | 4/5 | 1/1 |
| Yuvarlak koyu izler | 13/15 | 12/15 | Delik örneği yok | 13/15 |

Yuvarlak izler eski modelin eğitim kümesinden ayrıldı. Eski model bunları görmüş olabilir. İki model de bu 15 fotoğrafta 13 boyayı buldu. Yeni model ayrıca iki karede yanlış delik uyarısı verdi. Aynı kumaşın başka görünümleri ve daha önce kullanılmış test kümeleri nedeniyle sonuçları doğrudan üretim doğruluğu olarak kullanmayın. İki kusurun aynı anda görünmesi için yeterli doğrulanmış örnek yoktur.

Gemstone'da önceden kaydedilmiş IMX477 görüntülerinde, yüzey kontrolünden önce yeni model 5 delikten 4'ünü, renk lekesi etiketli 5 görüntünün tamamını boya olarak buldu. 10 temiz ve 14 yağlı karede iki sınıfta da alarm üretmedi. 5 boş görüntüden birine delik dedi. Diğer etiketli 5 örneğin hepsine boya dedi. Bu son grubun gerçek sınıfı belirsizdir. Canlı IMX477 görüntülerinde doğruluk ayrıca ölçülmelidir.

## Tekrar çalıştırma

Takım dizininde özel okul arşivi `runs/YouthX750.zip`, yerel DINOv2-S/14 ağırlıkları `runs/dinov2-small` ve karşılaştırma için eski `runs/detect-v2/preview.onnx` gerekir. Eğitimde PyTorch, Transformers, NumPy, Pillow, ONNX ve ONNX Runtime kullanılır. Başka veriyle çalışırken görüntü sırasını ve düzeltmeleri yeniden değerlendirin. Önbellek yalnız aynı arşiv ve aynı kodlayıcı için geçerlidir.

```sh
python3 training/train_pair.py
python3 training/export_pair.py
PYTHONPATH=src python3 training/check_pair.py
make test
```

Gemstone'a yalnız `runs/dual/pair-int8.onnx` ve `runs/dual/pair.json` model dosyaları gerekir. Karşılaştırma çıktısı `runs/dual/comparison-int8.json` altında saklanır. Eski tam hassasiyetli modelin ölçümleriyle karıştırmayın. Paneldeki FPS kamera döngüsüne aittir. Kararlar sadece modelin incelediği kare için geçerlidir. Hareketli bantta iki ölçüm arasındaki kusur kaçabilir. Bu modda motor sürülmez.
