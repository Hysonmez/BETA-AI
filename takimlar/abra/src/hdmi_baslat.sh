#!/usr/bin/env bash
# Canli kamera + TIDL model + DWA'yi HDMI monitorde gosterir (web paneli de acik: http://192.168.7.2:8095).
#
# Kartta (repo kok dizininden):  sudo bash takimlar/abra/src/hdmi_baslat.sh        (durdurmak: Ctrl+C)
#
# ONEMLI: Karti HDMI takili DEGILKEN acin, acildiktan sonra monitoru takin.
#         HDMI acilista takiliysa C7x kanali olusmuyor ve TIDL baslamiyor.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"

[[ $EUID -eq 0 ]] || { echo "Root gerekli: sudo bash $0"; exit 1; }

# Acilistaki otonom servis 90 sn kamerayi tutar: bitmesini bekle
if pgrep -f kart_dwa_otonom >/dev/null; then
  echo "Acilistaki otonom kayit suruyor, bitmesi bekleniyor (en fazla ~2 dk)..."
  while pgrep -f kart_dwa_otonom >/dev/null; do sleep 2; done
fi

# TIDL icin C7x iletisim kanali
if ! ls /sys/bus/rpmsg/devices/ 2>/dev/null | grep -q '^virtio1\.rpmsg_chrdev'; then
  echo "HATA: C7x kanali yok, TIDL calismayacak."
  echo "      HDMI'yi cikarin, karti yeniden baslatin, acildiktan sonra HDMI'yi takip tekrar deneyin."
  exit 1
fi

grep -qx connected /sys/class/drm/card*-HDMI-*/status 2>/dev/null || echo "UYARI: HDMI monitor bagli gorunmuyor."
[[ -e /dev/video2 ]] || echo "UYARI: Kamera (/dev/video2) gorunmuyor."

# Onceden acik kalmis canli calisma varsa kapat (kamera ve ekran serbest kalsin)
if pgrep -f kart_dwa_canli >/dev/null; then
  echo "Acik kalan canli calisma kapatiliyor..."
  pkill -INT -f kart_dwa_canli; sleep 3
fi

exec /usr/bin/python3 -B -u "$DIR/kart_dwa_canli.py" --hdmi "$@"
