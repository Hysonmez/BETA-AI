# Veri ve etiket kuralları

Neyin hangi ada girdiği baştan net olmazsa aynı parça iki karede iki farklı ad alır ve model bunu öğrenir. Bu yüzden her sınıfın sınırını yazdık; bütün etiketler bu tabloya göre çizildi. Sınıf sırası `test-seti/siniflar.txt` ile aynıdır (model etiketi 0–13).

| Kimlik | Sınıf | Kutu | Dahil değil |
|---|---|---|---|
| 0 | `entegre` | Paket gövdesi. En uzun kenar ≥ 4,5 mm **ve** (≥ 6 bacak/ped **veya** BGA/QFN paket) | SOT-23/223, kristal, metal kalkan altındaki parçalar, soğutucu altında kalan entegre (bkz. `sogutucu`) |
| 1 | `usb_a` | USB-A yuva gövdesi; üst üste iki yuvalı tek gövde bir kutudur | Kablo ucu, fiş, HDMI |
| 2 | `ethernet` | RJ45 yuva gövdesi | Kablo |
| 3 | `pin_header` | Fiziksel olarak tek parça olan her header bloğu için bir kutu (erkek veya dişi, dik veya yatay), en az 6 pin | Boş delik dizisi; 6 pinden kısa blok; üzerinde jumper takılı ayar header'ı (bkz. `jumper`); FPC/JST soketi |
| 4 | `buton` | En kısa gövde kenarı ≥ 5 mm olan basmalı buton | Kayar anahtar (bkz. `anahtar`), DIP anahtar |
| 5 | `dc_jak` | Varil tipi DC güç yuvası gövdesi | Vida terminali, 3,5 mm ses jakı |
| 6 | `hdmi` | Tam boy, mini veya mikro HDMI yuva gövdesi | Kablo ucu, DSI/CSI (FPC) soketi |
| 7 | `ses_jaki` | 3,5 mm ses yuvası gövdesi; yan yana yuvaların her biri ayrı kutu | DC jak |
| 8 | `anahtar` | Kayar (slide) anahtar gövdesi, güç anahtarı dahil; her anahtar ayrı kutu | Basmalı buton, çok kutuplu DIP anahtar, jumper |
| 9 | `usb_b` | USB-B yuva gövdesi (kare, yazıcı tipi) | Kablo ucu, fiş |
| 10 | `usb_c` | USB-C yuva gövdesi | Kablo ucu, fiş, HDMI |
| 11 | `usb_micro` | Micro USB yuva gövdesi | Kablo ucu, fiş |
| 12 | `sogutucu` | Kanatlı metal soğutucu gövdesi | Altındaki entegre, metal kalkan |
| 13 | `jumper` | Üzerinde jumper (şapka) takılı ayar header'ı; bitişik iki şapka tek kutudur | Şapkasız header |

- Görünür alanı %50'nin altında kalan nesne eğitimde etiketlenmez; test setinde bu poz yeniden çekilir.
- Kartsız (`yok`) karede etiket dosyası boş ve UTF-8'dir; kartlı karede en az bir kutu vardır.
- Her kartın bir referans karesi elle etiketlenir; kutular aynı kartın diğer karelerine geometrik eşlemeyle taşınır ve gözle kontrol edilir. Zybo ve NUCLEO'da yüksek parçaların kamera açısından doğan yana kayması parça yüksekliğiyle (mercek 42 cm) düzeltilir. Etiketlemede model önerisi kullanılmaz.
- Dosya adı `<oturum>_<kart>_<NNNN>.jpg`; kart `zybo`, `nucleo`, `o1`, `uno`, `yok`. Birleşik adlar (`zybo-nucleo`) yalnız eğitimde.
- Bütün kareler 720×720 JPEG olarak saklanır (kamera karesinin ortası).

## Oturumlar

| Oturum | Kullanım | İçerik |
|---|---|---|
| s01a | eğitim | sentetik kareler: eğitim kartları birer telefon fotoğrafından ve s01b karelerinden kesilip farklı yön, zemin, ışık ve bulanıklıkla üretildi |
| s01b | eğitim | webcam: eğitim kartları, kabloları takılı çalışan O1 (döndürülmüş ve ışığı değiştirilmiş kopyalarıyla), kartsız zemin. Kablo ve fişler etiketsizdir |
| s01u | eğitim | webcam kareleri; boş yerlerine Arduino Uno'nun USB-B yuvası farklı yön, boyut ve parlaklıkta yerleştirildi |
| s01n | eğitim | Arduino Uno: 4 gerçek duruş, döndürülmüş ve ışığı değiştirilmiş kopyaları |
| s01v | eğitim | 19 Aralık 22.47-23.00 arasında ev ışığında çekilen 14 Zybo ve 7 NUCLEO duruşu ile döndürülmüş kopyaları |
| s02 | doğrulama (checkpoint ve canlı eşik seçimi, INT8 kontrolü) | webcam, eğitim kayıtlarının eğitime girmeyen duruşları |
| s03 | yalnız resmî test | webcam, dört kart ve boş zemin; hiçbir duruşu eğitimde yok. Kartlar ve masa eğitimdekilerle aynıdır |
| s04 | yalnız video | eğitim ve test verisine girmez |

Zybo'nun ürün barkodu bazı karelerde boyanmıştır; diğerlerinde bu çözünürlükte okunamaz. Görüntülerde kişi ya da kişisel bilgi yoktur.
