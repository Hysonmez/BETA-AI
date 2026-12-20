#!/bin/bash
# Kart açılınca kamera uygulamasını kendiliğinden başlatan servisi kurar (bir kez çalıştırılır).
#   sudo bash kamera-servisi/kur.sh          kur ve başlat
#   sudo bash kamera-servisi/kur.sh kaldir   durdur ve kaldır
# Durum:  systemctl status saat-kamera    Günlük:  journalctl -u saat-kamera -f
set -e
TAKIM="$(cd "$(dirname "$0")/.." && pwd)"
KULLANICI="${SUDO_USER:-$(whoami)}"
KAYIT="$(getent passwd "$KULLANICI" | cut -d: -f6)/saat-kayitlari"
HEDEF=/etc/systemd/system/saat-kamera.service
if [ "${1:-}" = "kaldir" ]; then
  systemctl disable --now saat-kamera || true
  rm -f "$HEDEF"; systemctl daemon-reload; echo "kaldırıldı"; exit 0
fi
mkdir -p "$KAYIT"; chown "$KULLANICI": "$KAYIT"
sed -e "s#TAKIM_KLASORU#$TAKIM#" -e "s#KAYIT_KLASORU#$KAYIT#" "$TAKIM/kamera-servisi/saat-kamera.service" > "$HEDEF"
systemctl daemon-reload
systemctl enable saat-kamera
systemctl restart saat-kamera
echo "kuruldu: kart her açıldığında başlar. İzlemek: http://<kart-ip>:8080  Kayıtlar: $KAYIT"
