# Donanım ve doğrulama

## Kumaş ve optik

Kamera düz tarama bölgesine dik ve sabit bakar. Kumaşın iki kenarını ve kenar paylarını bir cetvelle görüntüleyin. Hareket yönündeki güvenilir ROI uzunluğunu santimetre cinsinden ölçüp `scan_cm` olarak kaydedin. Sabit pozlama, aydınlatma ve odakla en küçük hedef kusurun seçilebildiğini gerçek kumaşta deneyin. `--roi X Y W H` için çift piksel hizalı bir dikdörtgen kullanılır. Bayer’in yeşil örneklerinden 128×128 gri giriş üretilir.

Tek motorla sabit çaplı çekiş silindiri, besleme makarasına pasif fren ve sarıma kaymalı kavrama öngörülür. Encoder ölçümü çekilen kumaşın gerçek hareketini temsil etmelidir. Dönen parçaları muhafaza edin. Acil duruşun motor sürücüsünün enerjisini fiziksel olarak kestiğini test edin.

## Seri denetleyici ve ölçümler

[Referans Arduino firmware'i](../firmware/youthx_stepper.ino) harici STEP/DIR sürücüsü ve iki kanallı encoder içindir. Varsayılan pinler Arduino Uno/Nano içindir. Kart ve sürücüye göre sinyal seviyelerini, pinleri, motor akımını ve etkinleştirme yönünü doğrulayın. Motor ayrı besleme kullanır. Sürücü aktif düşük ENABLE alır. Fiziksel acil duruş ayrıca açık devrede yüksek okunan normalde kapalı bir girişle izlenir.

Seri hat 115200 8N1 kullanır. Gemstone `V adim_saniye` gönderir, firmware `S encoder_sayimi acil_durus` döndürür. Firmware 180 ms boyunca taze komut gelmezse sürücüyü devre dışı bırakır. Gemstone eski komutu 150 ms sonra sıfırlar. Bunlar prototip yazılım zamanlarıdır. Gerçek frenleme mesafesi ayrıca ölçülür.

[Makine ayar örneğini](../config/machine.example.json) kopyalayıp encoder adımı/cm, mikro-adım/cm, kamera zaman düzeltmesi ve sıcaklık sınırını ölçerek doldurun. Gerçek koşuda ayrı bir kontrol JSON’u kullanın. Ölçülen fren yavaşlamasını ve toplam komut/duruş gecikmesini ayarlayın. `watchdog_s` en fazla 0,18 s olmalı ve `max_frame_age_s` bunu aşmamalı.

```bash
PYTHONPATH=src python3 -m youthx.run --source camera --frames 0 \
  --config config/local.json --machine-config /yerel/makine.json \
  --serial-device /dev/serial/by-id/cihaz --roi X Y W H --arm-motor \
  --sample-id makara-01 --log runs/makara-01.jsonl --save-defects
```

Kusur, arıza ve program kesintisi yeni koşu için kilit bırakır. Kumaşı son doğrulanmış bölgeye geri alıp mekanik durumu kontrol ettikten sonra `--confirm-rescan` ile yeni koşuya izin verin. Encoder sıfırlanmışsa gerçek konumu yeniden ölçün. `--save-defects` kusur karesini yalnız Gemstone’da gri PGM olarak yazar.

## Kabul deneyi

- Kumaşın en küçük hedef kusurunu ve kenar kapsamasını cetvelle doğrulayın.
- Birbirinden bağımsız makaralarda F1, recall ve precision ölçün.
- Numune kimliği, sıcaklık, kare zaman damgası, encoder konumu, hız, skor ve duruş nedenini birlikte kaydedin.
- Yük altında p95 karar gecikmesini, encoder kapsamasını ve motorun gerçek fren mesafesini ölçün.
- Kamera bağlantısı, encoder hareketsizliği, acil duruş ve yeniden taramayı önce düşük hızda test edin.
- TI derleme günlüğünde hızlandırıcıda ve CPU’da çalışan işlemleri doğrulayın.
