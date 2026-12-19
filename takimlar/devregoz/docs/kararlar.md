# Mimari kararlar

Geliştirme boyunca alınan kararlar: önce nasıldı, ne yaptık, neden yaptık. Hikâyesi [gelistirme-sureci.md](gelistirme-sureci.md), ölçümleri [olcum.md](olcum.md) içindedir.

| No | Öncesi | Sonrası | Neden |
|---|---|---|---|
| 1 | Hazır COCO modeli | TI YOLOX-tiny-lite, kendi verimizle ince ayar | COCO'da bu parçalar yok. "lite" sürümün bütün katmanları hızlandırıcıda çalışıyor |
| 2 | Kareyi bütün olarak küçültmek | Ortadaki 720×720 kareyi 640×640 yapmak | Küçük parçalar daha çok piksel kaplıyor, en boy oranı bozulmuyor |
| 3 | Çıkarım yalnız işlemcide | TIDL ile C7x/MMA, INT8 | Model süresi V3 ile 1.469 ms'den 24,9 ms'ye, V4 ile 1.462 ms'den 26,8 ms'ye indi (aynı 20 görüntü) |
| 4 | Demo, ölçüm ve test için ayrı yollar | Tek `Detector` | Ölçülen kod ile gösterilen kod aynı |
| 5 | Hızlandırıcı yoksa işlemciye sessizce düşmek | Açık hata | Yavaş sonuç hızlandırıcı sonucu sanılmasın |
| 6 | Görüntü her tespiti bekliyordu | Görüntü ve tespit ayrı iş parçacıklarında | Sayfadaki görüntü tespitten bağımsız akıyor |
| 7 | Tensör tek adımda, 65 ms | Renk düzlemleri tek tek OpenCV ile, 22 ms | Sonuç bit düzeyinde aynı, kartta doğrulandı |
| 8 | 9 sınıf, tek `usb` | 12 sınıf: USB-A, B, C, micro ayrı | Giriş türü kart kontrolünde ayırt edici bilgi |
| 9 | Kullanıcı kart seçiyordu | Kart, parça sayısından otomatik tanınıyor | Yeni etiket ve model gerektirmiyor, yanlış seçim olmuyor |
| 10 | O1 yalnız kablosuz fotoğraflarla öğretilmişti | Kabloları takılı çalışan O1 kareleri eklendi, kablolar etiketsiz | Fişler Ethernet ve HDMI sanılıyordu |
| 11 | Arduino Uno yalnız testte | Uno eğitimde, test ayrı çekimden | Yalnız USB-B yuvasını öğretmek yetmedi: 5 duruşun 2'sinde bulundu |
| 12 | 50 kalibrasyon karesi | 20 kare | Derleme süresini kısaltmak. FP32'ye göre mAP kaybı 0,019, kabul sınırı 0,03 |
| 13 | Sunucu ağa açık olabilirdi | Yalnız `127.0.0.1` ve SSH tüneli | Kamera görüntüsü ağa açılmıyor |
| 14 | Bir parçada USB ve HDMI kutusu birlikte kalabiliyordu | Canlı eşikte sınıflar arası NMS, IoU 0,45 | Model NMS'i sınıf başına çalışıyor. Yeni eğitim gerektirmedi; testte yanlış kutu 33'ten 27'ye indi, 3 doğru kutu da kayboldu |
| 15 | Sayfaya 1280×720 görüntü | Ortadaki 960×720 alan (sonra 720×720, bkz. 20) | JPEG sıkıştırma çizimin en pahalı adımı; kenarlarda tespit zaten yapılmıyor |
| 16 | Kutu ve skor çıkışları 8 bit | İlk evrişim ve üç başlığın çıkışları 16 bit, kalanı 8 bit | 8 bitte kutu genişlikleri 22 farklı değere yuvarlanıyordu. Aynı V3 ağırlığında ortalama örtüşme (IoU) 0,746'dan 0,783'e çıktı, FP32 0,793. mAP@0.5 değişmedi (0,965 ve 0,961). Bedeli: V4'te model süresi 26,8 ms, 8 bitlik V3'te 24,9 ms |
| 17 | Test etiketleri yer yer gevşek ve birkaç piksel kaymış | Referans kutular sıkılaştırıldı, parça yüksekliği için perspektif düzeltmesi eklendi | Kutu hassasiyetini ölçebilmek için. Görüntüler değişmedi; sürümler karşılaştırılırken hepsi yeni etiketlerle yeniden puanlanır |
| 18 | 12 sınıf | 14 sınıf: soğutucu ve jumper | Zybo'daki soğutucu entegreyi örtüyor, jumper'lı header'lar pin header'dan farklı görünüyor |
| 19 | Eğitim işlemcide, adım 0,72 sn | RTX 5070 Ti ile adım 0,09 sn | PyTorch 2.7.1 (CUDA 12.8) ayrı bir ortama kuruldu; veri ve yapılandırma aynı |
| 20 | Çizim ve JPEG tek iş parçacığında, 15-17 kare/sn | İki iş parçacığı, önceden çizilmiş etiketler ve yalnız modelin gördüğü 720×720 alan, yaklaşık 29 kare/sn | Yeni sayfa çizimi bir A53 çekirdeğinde kamera hızına yetişmiyordu |
