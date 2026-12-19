# src/kayit/

Kayıt araçları (kartta çalışır). `o1_icm20948`, `o1_pwm`, `o1_safe` dosyaları danışmanımızın açık kaynak
t3-gemstone-o1-simulink deposundan (MIT) alındı.

| Dosya | İş |
|---|---|
| `imu_record.c` | Kart üstü ICM-20948'i SPI üzerinden 1125 Hz okur, `.phr` dosyasına yazar (CLOCK_MONOTONIC zaman damgası) |
| `motor_run.c` | Uçuş kontrolcüsü olmadan dört ESC'yi O1'in PWM pinlerinden sürer; her komutu aynı saatle `.cmd.csv`'ye yazar; gaz %65 ve 180 s ile sınırlı, `o1_safe` bekçi süreci program ölürse çıkışları rölantiye indirir |
| `oturum.sh` | Bir kayıt: rölanti, %30, %40, %50 gazda 20'şer s; dosya adını kurala göre verir |
| `mic_kayit.sh` | İsteğe bağlı USB mikrofon kaydı |
| `read_record.py` | `.phr` dosyasının hızını, boşluklarını ve spektral tepelerini gösterir |

Derleme (kartta, bu klasörde):

```bash
gcc -O2 -Wall -I . imu_record.c o1_icm20948.c -lm -o imu_record
gcc -O2 -Wall -I . motor_run.c o1_pwm.c o1_safe.c -lm -o motor_run
```

Kayıt: `sudo ./oturum.sh <durum> <motor> <tekrar>`, ör. `sudo ./oturum.sh kesik5 3 1`. Durumlar: `saglam`, `siyah`,
`pervanesiz`, `kesik5`, `kesik10`, `bant`, `gevsek`, `yipranmis`.
