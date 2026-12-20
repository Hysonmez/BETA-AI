# Aynı kartı uçuş kontrolcüsü olarak kullanma (ArduPlane)

Bu bölüm yarışma değerlendirmesinin parçası değildir. O1'in kart üstü sensörleri (ICM-20948 IMU ve pusula, barometre) ve 40 pinli başlıktaki donanım PWM çıkışları sayesinde kart ArduPlane çalıştırabilir. ArduPilot karta kuruldu ve hata vermeden çalışıyor; donanım entegrasyonu sürüyor. Hedef, İHA tespitiyle aynı anda çalıştırmaktır; bu düzenin tam testi henüz yapılmadı.

## Kurulum

T3'ün paket deposundaki `t3-gem-ardupilot` paketi (1.0.3, ArduPlane 4.7.3):

```bash
sudo apt install t3-gem-ardupilot
sudo systemctl enable --now arduplane
```

Dikkat: paket `/boot/uEnv.txt` içindeki `overlays=` satırını kendi listesiyle değiştirir ve **`k3-am67a-t3-gem-o1-edgeai-apps.dtbo`'yu siler**; bu katman olmadan hızlandırıcı çalışmaz. Kurulumdan sonra satırın şunları içerdiğini denetleyin:

```
k3-am67a-t3-gem-o1-edgeai-apps.dtbo
k3-am67a-t3-gem-o1-pwm-epwm0-gpio5-gpio14.dtbo
k3-am67a-t3-gem-o1-pwm-epwm1-gpio6-gpio13.dtbo
k3-am67a-t3-gem-o1-pwm-ecap0-gpio12.dtbo
```

Barometre kartımızda `/dev/spidev0.1` olarak kendiliğinden açılmadı; ArduPlane başlamadan önce spidev sürücüsüne bağlanır:

```ini
# /etc/systemd/system/arduplane.service.d/barometre.conf
[Service]
ExecStartPre=/bin/bash -c "[ -e /dev/spidev0.1 ] || { echo spidev > /sys/bus/spi/devices/spi0.1/driver_override; echo spi0.1 > /sys/bus/spi/drivers/spidev/bind; sleep 1; } || true"
```

## Bağlantı (40 pinli başlık)

| Pin | İşlev | Bağlanan |
|---|---|---|
| 10 (GPIO-15) | UART-MAIN1 RX (`/dev/ttyS3`) | FS-iA6B alıcının iBUS SERVO portu, sinyal |
| 6, 9 (GND) | Toprak | Alıcı −, ESC −, servo − (ortak toprak) |
| 29 (GPIO-5) | RCOut-1 | Kanatçık servosu sinyali |
| 8 (GPIO-14) | RCOut-2 | Sol V kuyruk servosu sinyali |
| 31 (GPIO-6) | RCOut-3 | ESC sinyali (gaz) |
| 33 (GPIO-13) | RCOut-4 | Sağ V kuyruk servosu sinyali |

Servoların ve ESC'nin + / − telleri kartın 5V'una değil ESC'nin BEC çıkışına bağlanır (alıcının boştaki kanal portlarının + / − pinleri dağıtım için kullanılabilir). İki 5V kaynağını birbirine bağlamayın.

## Ayarlar

`/opt/ardupilot/etc/ardupilot.parm`:

```
SERIAL5_PROTOCOL,23   # RC girişi
SERIAL5_BAUD,115      # iBUS 115200
SERVO3_MIN,900        # ESC'nin "gaz kapalı" değeri
SERVO3_TRIM,900
SERVO3_MAX,2000
```

Kumandadan ayarlananlar: `SERVO2_FUNCTION=79`, `SERVO4_FUNCTION=80` (V kuyruk), `THR_FS_VALUE=850` (kumandanın en düşük gazı ~900 olduğu için).

Uçuştan önce: ivmeölçer ve pusula kalibrasyonu (Mission Planner → SETUP → Mandatory Hardware), `ARMING_SKIPCHK=0` (bu sürümde `ARMING_CHECK`'in yerini almıştır), ESC gaz aralığı kalibrasyonu, pervanesiz yer testi.
