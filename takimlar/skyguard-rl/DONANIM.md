# SkyGuard-RL donanım keşfi

T3 Gemstone O1 Obsidian üzerinde 19 Aralık 2026 tarihinde SSH ile yapılan ölçümler. Kartın sistem saati 12 Ekim 2026 gösteriyordu. Kayıt adları kart saatini, ekrandaki tarih tarayıcı saatini kullanır. Olaylar uygulamanın başlangıcına ve videonun zamanına göre gösterilir.

## Görüntü kaynakları

- `lsusb` iki TI TUSB8041 hub (0451:8140 ve 0451:8142) ve iki Linux kök hub gösterdi. USB kamera ve IMX219 algılanmadı.
- `v4l2-ctl --list-devices` ve VIDIOC_QUERYCAP sorgusunda `/dev/video0` Wave5 çözücü, `/dev/video1` Wave5 kodlayıcı olarak tanımlandı. İkisi de kamera menüsünden elenir. Kamera sekmesi açılınca aygıtlar yeniden taranır.
- `~/Videos` altında Sample.mp4 (1080 × 1920), ihavideo.mp4 (576 × 1024) ve videoplayback.mp4 (512 × 640) açıldı.

## Sensörler ve soğutma

| Kaynak | Okuma |
|---|---|
| `/sys/bus/iio/devices/iio:device0` | HDC2010 sıcaklık ve bağıl nem. Ham değerler sürücünün ofset ve ölçeği ile dönüştürülür. |
| İvmeölçer, jiroskop, manyetometre | IIO eksenleri algılanmadı. Ekranda eksik sensör için örnek üretilmez. |
| `/sys/class/thermal` | main0, main1, main2 için ilk okumalar 75,5 / 76,5 / 77,9 °C. İşlem sırasında yaklaşık 90 °C de görüldü. |
| `/sys/class/hwmon/hwmon0` | pwmfan. Anlık PWM 175/255 (%68,6), fan1_input 0 dev/dk okundu. Fiziksel dönüş doğrulanmadı. |

Termal bölgeler ve fan 0,5 saniye, ortam sensörü ve sistem 1 saniye aralıkla sorgulanır. IMU varsa sürücünün bildirdiği örnekleme hızı esas alınır ve okuma sıklığı 50 Hz ile sınırlandırılır. Arayüz ölçülen sorgu hızlarını gösterir. SSE istemcileri zaman damgalı IMU örneklerini ayrı ayrı alır.

## I²C, GPIO ve ağ

`i2cdetect -l` ve `i2cdetect -y -r` ile taranan adresler onaltılıktır. Sürücü adları `/sys/bus/i2c/devices` üzerinden kontrol edildi.

| Yol | Adres ve aygıt |
|---|---|
| 1 | Yanıt yok |
| 2 | 30 TPS65219, 40 tanımsız, 51 24C512, 68 DS1340 |
| 3 | 20 tanımsız, 41 HDC2010 |
| 4 | 3b SiI9022, 62 tanımsız |
| 5 | Yanıt yok |
| 6 | Yol 4 çoklayıcı kanalı 0, 3b sürücüye ayrılmış |

- GPIO denetleyicileri gpiochip0–3. LED sınıfında ACT, GREEN, RED, PWR, MIPI_SWITCH_OE, MIPI_SWITCH_SEL ve mmc0–2 göründü.
- USB ağ arabirimi usb0 192.168.7.2/24, wlan0 172.20.10.3/28. eth0 ve can0 kapalıydı.
- RTC aygıtları rtc0 (rtc-ds1307) ve rtc1 (rtc-ti-k3). rtc0 tarih sorgusu geçersiz bağımsız değişken hatası verdi. rtc1 tarihi 1970-01-01 olarak okundu.

## İşlemci ve hızlandırıcı

Ubuntu 22.04.5 LTS, Python 3.10.12, OpenCV 4.5.4, NumPy 1.26.4 ve TI ONNX Runtime 1.15.0. İlk yük ortalamaları 1, 5 ve 15 dakika için 0,24 / 0,07 / 0,02. Linux toplam 2517 MiB, kullanılabilir 2120 MiB RAM bildirdi. Arayüz işlemci kullanımını /proc/stat farklarından ve belleği /proc/meminfo üzerinden hesaplar.

Remoteproc altında j722s-c71_0-fw ve j722s-c71_1-fw çalışıyordu. J722S için karttaki app_ipc.h dosyası C7x işlemci kimliklerini 3 ve 4 olarak tanımlar. TIDL oturumu açıldığında arayüz libtivision_apps.so içindeki appPerfStatsCpuLoadGet ile çekirdek yükünü sorgular. app_perf_stats.h içindeki cpu_load değeri 100'e bölünerek yüzdeye çevrilir.

`gemstone` kullanıcısı ile TI çalışma zamanı `Unable to open /dev/mem` hatası verdi. ONNX Runtime oturum hatası `[ONNXRuntimeError] : 1 : FAIL : Create state function failed. Return value:-1` oldu. Çıkarım CPU üzerinde yapıldı. C7x yükü ve TIDL performansı bu oturumda ölçülemedi.
