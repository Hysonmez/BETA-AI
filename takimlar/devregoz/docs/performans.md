# Performans: darboğazlar ve hızlandırmalar

Bu belge bir karenin kameradan ekrana kadar nerede zaman harcadığını, hangi adımın neden yavaş olduğunu ve neyin nasıl hızlandırıldığını anlatır. Doğruluk sonuçları [olcum.md](olcum.md), veri biçimleri [sistem-tasarimi.md](sistem-tasarimi.md) içindedir.

## İşi kim yapıyor

| Birim | Nerede | Bu projedeki işi |
|---|---|---|
| 4× Cortex-A53 | O1 | Kameradan gelen JPEG'i çözmek, kareyi kesip küçültmek, kutuları yorumlamak, çizmek, sayfayı sunmak |
| C7x + MMA (bir çekirdek) | O1 | Modelin tamamı: 271 düğüm, son kutu eleme dahil |
| RTX 5070 Ti | geliştirme bilgisayarı | Yalnız V4 eğitimi |
| Ryzen 7 7800X3D | geliştirme bilgisayarı | V1-V3 eğitimi, modelin INT8 derlenmesi, testler |

Bilgisayar yalnız geliştirme sırasında kullanıldı. Çıkarım, sayım ve kart tanıma tamamen O1'de yapılır; tarayıcı yalnız sonucu gösterir.

## Bir tespitin süresi

```mermaid
flowchart LR
  A["Hazırlama<br/>A53, 17,3 ms"] --> B["Model<br/>C7x/MMA, 26,8 ms"] --> C["Kutu çözme<br/>A53, 1,4 ms"] --> D["Toplam<br/>45,5 ms"]
```

Bunlar 45 test karesinin ortancalarıdır ve o sırada kartta başka iş yoktur. Canlı uygulamada aynı tespit 50-60 ms sürer, çünkü dört A53 çekirdeğini kamera çözme, çizim ve sayfa da kullanır.

Modelin 26,8 ms'sinin 20,4 ms'si TI'nin kendi sayacına göre hızlandırıcıda geçer. Kalan 6,4 ms, 4,92 MB'lık giriş tensörünün dönüştürülmesi, kopyalanması ve ONNX Runtime'ın kendi yüküdür; bu parçalar ayrı ayrı ölçülmedi.

## Darboğazlar

| Sıra | Darboğaz | Neden | Ne yapıldı | Sonuç |
|---|---|---|---|---|
| 1 | Modeli işlemcide çalıştırmak | 7,57 milyar çarpma-toplama, A53 için fazla | Model INT8 derlendi, tamamı C7x/MMA'ya taşındı | 1.462 ms → 26,8 ms (54 kat) |
| 2 | Tensör hazırlama | Bütün kare NumPy ile tek seferde float diziye çevriliyordu | Renk düzlemleri tek tek, OpenCV ile çevrildi | 65 ms → 22 ms, çıktı bit düzeyinde aynı |
| 3 | Kamera kare hızı | Az ışıkta kamera pozlamayı uzatıp hızı düşürüyordu | `exposure_dynamic_framerate` kapatıldı, uygulama her açılışta denetler | 60 saniyede 921 → 1.601 kare |
| 4 | JPEG çözme | Çözme ve renk dönüşümü aynı iş parçacığındaydı | GStreamer hattına kuyruk ve hızlı IDCT eklendi | 1.601 → 1.799 kare (30 kare/sn) |
| 5 | Sayfadaki görüntü | Görüntü her tespiti bekliyordu | Görüntü ve tespit ayrı iş parçacıklarına ayrıldı | Görüntü hızı tespit hızından bağımsız oldu |
| 6 | Çizim ve JPEG sıkıştırma | Bir kare bir A53 çekirdeğinde yaklaşık 40 ms | İki iş parçacığı, önceden çizilmiş etiketler, yalnız 720×720 alan | 15-17 → yaklaşık 30 kare/sn |

Bugün canlı tespit hızını belirleyen şey hızlandırıcı değil, A53 çekirdekleridir. Tek başına çalışırken saniyede 22 tespit yapan sistem, canlı sayfa açıkken yaklaşık 15 tespit yapar. Uygulama bu sırada dört A53 çekirdeğinin ortalama 2,7'sini kullanır (boş masa, 10 dakika ortalaması). İkinci C7x çekirdeği kullanılmıyor.

## Veri miktarı ve bant genişliği

| Yol | Bir kare | Saniyede | Hattın sınırı |
|---|---|---|---|
| Kamera → O1, USB 2.0, MJPEG 1280×720 | 41 KB (boş masa, 300 kare ortalaması) | 1,2 MB, yaklaşık 10 Mbit | 480 Mbit/s |
| Çözülmüş kare, DDR | 2,76 MB | 82,9 MB (30 kare) | - |
| Model girişi, A53 → C7x, DDR | 4,92 MB | 74 MB (15 tespit) | - |
| İşaretli görüntü, O1 → tarayıcı, JPEG 720×720 | 63-78 KB | 1,9-2,3 MB, yaklaşık 15-19 Mbit | Ethernet 1 Gbit/s |
| Durum bilgisi, JSON | yaklaşık 1,5 KB | yaklaşık 5 KB | - |

Ham 1280×720 görüntü 30 karede 664 Mbit/s eder ve USB 2.0'a sığmaz. Kamera bu yüzden MJPEG modunda kullanılır; karşılığında her karenin A53'te çözülmesi gerekir. DDR ve hesap satırları boyut × hız çarpımıdır, sayaçla ölçülmedi.

## Doğruluk için ödenen süre

Kutu ve skor çıkışları 16 bit tutulduğu için model 24,9 ms yerine 26,8 ms sürer. Karşılığında kutular parçalara daha iyi oturur: aynı V3 ağırlığında ortalama örtüşme 0,746'dan 0,783'e çıktı. Yaklaşık 2 ms'lik bu fark bilerek kabul edildi.

## Eğitim ve derleme süreleri

| İş | Donanım | Süre |
|---|---|---|
| V1 eğitimi, 24 epoch | Ryzen 7 7800X3D, 16 iş parçacığı | yaklaşık 57 dakika |
| V2 eğitimi, 7 epoch | aynı | yaklaşık 22 dakika |
| V3 eğitimi, 5 epoch | aynı | yaklaşık 19 dakika |
| V4 eğitimi, 20 epoch | RTX 5070 Ti | 13 dakika |
| Bir eğitim adımı (4 görüntü, 640×640) | işlemci / ekran kartı | 0,72 sn / 0,09 sn (yaklaşık 8 kat) |
| INT8 derleme, 50 kalibrasyon karesi | Ryzen 7 7800X3D | yaklaşık 47 dakika |
| INT8 derleme, 20 kalibrasyon karesi | aynı | yaklaşık 23 dakika |

Süreler günlük dosyalarının başlangıç ve bitiş saatlerinden alındı. 50 karelik derleme sırasında bilgisayarda başka iş de vardı.

## Denenip vazgeçilenler

- **Daha büyük sayfa görüntüsü (960 piksel):** görüntüyü 18 kare/sn'ye düşürdü, 720'de kalındı.
- **Derlemede 50 kalibrasyon karesi:** iki kat sürüyordu; 20 kareyle doğruluk kaybı kabul sınırının içinde kaldı.
- **Bütün modeli 8 bit yapmak:** daha hızlıydı ama kutu boyutları birkaç sabit değere yuvarlanıyordu.

## Bundan sonra kazanç nerede

Ölçülmemiş öneriler: JPEG çözmeyi ve sıkıştırmayı çipin donanım birimine taşımak, ön işlemeyi hızlandırıcıda yapmak, ikinci C7x çekirdeğini kullanmak. Üçü de A53 yükünü azaltmaya yöneliktir.
