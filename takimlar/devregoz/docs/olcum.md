# Ölçüm

Buradaki her sayı bir çalıştırmanın kaydından alınmıştır. Ana ölçüt mAP@0.5'tir: model doğru parçayı, doğru yerde ve doğru adla bulduğunda yükselir. Kontrol işi saymaya dayandığı için, bir karedeki bütün sayıların aynı anda doğru olup olmadığına da bakarız.

## Yöntem

- Demo, değerlendirme ve benchmark aynı `Detector` kodunu kullanır.
- Gecikme: kare bellekteyken başlar; ön işleme, model ve kutu çözmeyi kapsar. Kamera, çizim ve ağ dahil değildir.
- CPU ve TIDL aynı görüntülerle, ayrı süreçlerde, ısınmadan sonra ölçülür.
- Güven eşiği yalnız doğrulama karelerinde seçilir. Test seti, model ve eşik kesinleştikten sonra bir kez çalıştırılır.
- Enerji ölçülmedi: O1'de güç sensörü yoktur (hwmon ve I²C aygıtları incelendi) ve harici bir USB-C güç ölçer kullanılmadı.

## Hızlandırmalar

| Adım | Önce | Sonra | Koşul |
|---|---|---|---|
| Model (V4) | 1.462 ms (yalnız CPU) | 26,8 ms (TIDL), 54 kat | aynı 20 test görüntüsü, 3 tekrar, ortanca |
| Bir tespit, uçtan uca | 1.485 ms (yalnız CPU) | 45,5 ms (TIDL), 33 kat | aynı koşul |
| Tensör hazırlama | 65 ms | 22 ms | O1 A53, çıktı bit düzeyinde aynı |
| Sayfadaki görüntü | 15-17 kare/sn (tek iş parçacığı) | yaklaşık 29 kare/sn (290 kare / 10 sn) | canlı, sayfaya ulaşan kare sayısı |

## Test seti

45 görüntü, 880 kutu: Zybo 12, NUCLEO 8, Uno 11, kabloları takılı ve kablosuz O1 13, boş zemin 1. 24 görüntü 19 Aralık 21.50-22.00 arasında, ev ışığında çekildi ve hiçbir eğitime girmedi. Diğerleri önceki oturumların ayrılmış duruşlarıdır. Eğitim görüntülerine çok benzeyen 3 aday kare (2 Uno, 1 boş zemin) `make_testset.py` denetimiyle çıkarıldı.

## Sonuçlar

### Son model (V4), O1 hızlandırıcısında, resmî değerlendirme

`olcum/calistir.py`, 20 Aralık 00.00, 45 görüntü, 14 sınıf:

| | Değer |
|---|---|
| mAP@0.5 | 0,968 |
| Kesinlik / bulma oranı (eşik 0,50) | 0,966 / 0,969 (853 doğru, 30 yanlış, 27 kaçan) |
| Bütün sayıları doğru kareler | 38 / 45 |
| Gecikme ortalama / p95 | 45,5 / 46,1 ms |
| FPS (tek kare, uçtan uca) | 22,0 |
| mAP@0.5: Zybo / NUCLEO / Uno / O1 | 0,957 / 0,957 / 0,982 / 1,000 |
| Boş zeminde yanlış kutu | 0 (1 görüntü) |

| Sınıf | Doğru | Yanlış | Kaçan | AP@0.5 |
|---|---|---|---|---|
| entegre | 221 | 0 | 1 | 1,000 |
| usb_a | 35 | 1 | 0 | 1,000 |
| ethernet | 33 | 1 | 0 | 1,000 |
| pin_header | 175 | 5 | 5 | 0,966 |
| buton | 123 | 1 | 0 | 1,000 |
| dc_jak | 22 | 1 | 1 | 0,950 |
| hdmi | 37 | 0 | 0 | 1,000 |
| ses_jaki | 36 | 0 | 0 | 1,000 |
| anahtar | 55 | 7 | 5 | 0,939 |
| usb_b | 11 | 0 | 0 | 1,000 |
| usb_c | 13 | 0 | 0 | 1,000 |
| usb_micro | 28 | 0 | 0 | 1,000 |
| sogutucu | 12 | 0 | 0 | 1,000 |
| jumper | 52 | 14 | 15 | 0,690 |

### Canlı deneme, dört kart

20 Aralık 00.04-00.16, V4, sayfa durumu saniyede bir kaydedildi. Kartlar elle farklı açılara çevrildi. En az 3 saniye değişmeden kalan 26 durgun anın hepsinde kart adı doğruydu, 23'ünde bütün parça sayıları da doğruydu. Kalan üçünde tek parça hatası vardı: Zybo'da 1 fazla buton, NUCLEO'da 1 fazla jumper, Uno'da 1 eksik header. Kartlar arasında ve sonda masa boşken parça bulunmadı. Ortanca görüntü hızı 30 kare/sn, tespit hızı 15/sn.

Boş masada 10 dakikalık kararlılık testi: 600 örnekte hata 0, yanlış kutu 0, bellek farkı %1,7, 17,9 tespit/sn. Bütün kart testleri: [testler.md](testler.md).

### Sürümler, aynı 45 görüntü ve aynı etiketlerle

Test etiketleri 19 Aralık 23.04'te sıkılaştırıldı ve iki sınıf eklendi; görüntüler değişmedi. Bu yüzden bütün sürümler yeni etiketlerle yeniden puanlandı. Tablo, hepsinde bulunan 12 sınıf içindir. V4'ün eğitim etiketleri de aynı yöntemle sıkılaştırıldığından kutu örtüşmesindeki artışın bir kısmı etiketlerden gelir.

| Sürüm | Nerede | mAP@0.5 | Doğru | Yanlış | Kaçan | Ortalama örtüşme (IoU) | Tam doğru kare |
|---|---|---|---|---|---|---|---|
| V2 | bilgisayar, FP32 | 0,889 | 658 | 53 | 143 | 0,789 | 17 |
| V3 | bilgisayar, FP32 | 0,963 | 743 | 37 | 58 | 0,793 | 23 |
| V3 | O1, 8 bit | 0,965 | 735 | 47 | 66 | 0,746 | 22 |
| V3 | O1, 16 bit kutu çıkışı | 0,961 | 743 | 43 | 58 | 0,783 | 22 |
| V4 | bilgisayar, FP32 | 0,991 | 790 | 16 | 11 | 0,827 | 36 |
| **V4 (son)** | **O1, 16 bit kutu çıkışı** | **0,988** | **789** | **16** | **12** | **0,818** | **38** |

14 sınıfla V4: bilgisayarda 0,974, O1'de 0,968. Sıkıştırma kaybı 0,006 (kabul sınırı 0,03). V3'ün eski etiketlerle alınmış resmî puanı 0,964 idi.

### Sınıf karışıklığı

Aynı yere iki farklı sınıf kutusu düşmesi için "tek parça, tek etiket" kuralı vardır: canlı eşiği geçen kutular arasında, sınıfı ne olursa olsun, 0,45'ten fazla örtüşenlerin yalnız en güçlüsü kalır. Eğitim etiketlerinde gerçek parçalar en çok 0,26 örtüşür, bu yüzden kural komşu parçaları silmez. Kural sayfada, sayımda, kesinlik ve bulma oranında geçerlidir; mAP modelin kendi kutularıyla hesaplanır.

O1'de, test setinde yanlış sınıf verilen parça sayısı (en az 0,40 örtüşme):

| Gerçek → yazılan | V3 | V4 |
|---|---|---|
| buton → entegre | 5 | 0 |
| anahtar → entegre | 1 | 0 |
| anahtar → DC jak | 1 | 0 |
| micro USB → USB-C | 1 | 0 |
| USB ile HDMI arasında | 0 | 0 |

V4'te kaçan 27 parçanın 16'sında doğru sınıf yazıldı ama kutu yeterince örtüşmedi; bunların 8'i jumper'dır.

## Komutlar

Kartta, depo kök dizininden (`sudo su` ve `source /opt/t3-edgeai-env` sonrası):

```bash
sudo python3 olcum/calistir.py --takim devregoz                          # resmî değerlendirme
bash takimlar/devregoz/scripts/kart_testleri.sh b01                      # CPU ve TIDL karşılaştırması
bash takimlar/devregoz/scripts/kart_testleri.sh h01 /dev/video0          # kamera, 60 sn
bash takimlar/devregoz/scripts/kart_testleri.sh canli B02 /dev/video0    # canlı hız
bash takimlar/devregoz/scripts/demo.sh --kamera /dev/video0              # canlı demo
```

Bilgisayarda (eğitim ve derleme konteynerleri, `takimlar/devregoz/` içinden; `/veri` veri klasörü):

```bash
python3 training/split.py --egitim <oturumlar> --dogrulama <oturumlar> --cikti /veri/coco
DEVREGOZ_DATA=/veri/coco DEVREGOZ_PRETRAINED=<ağırlık.pth> python3 tools/train.py <yol>/training/devregoz_tiny_lite.py --work-dir /veri/egitim
python3 training/export_onnx.py --config training/devregoz_tiny_lite.py --checkpoint <en_iyi.pth> --manifest model/manifest.json --ornek <kare.jpg> --cikti /veri/export
python3 training/prototxt.py --prototxt /veri/export/model.prototxt --manifest model/manifest.json
python3 training/compile_tidl.py --onnx /veri/export/model.onnx --prototxt /veri/export/model.prototxt --manifest model/manifest.json --liste <kalibrasyon.txt> --kok /veri/coco --cikti /veri/export/artifacts
bash scripts/model_sums.sh && python3 -m devregoz.verify --manifest model/manifest.json
```

Testler (kart gerekmez): `bash scripts/check fast`.
