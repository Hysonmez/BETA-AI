#!/bin/bash
# Canlı kamera uygulamasını başlatır (kartta: sudo bash src/baslat.sh [qr_cam.py seçenekleri]).
# Ön planda çalışır; okunan QR satırları bu terminalde görünür, Ctrl+C durdurur.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"

# Açılıştan hemen sonra C7x IPC hazır değil ("IPC init failed"): çalışma süresi 120 s olana kadar bekle
up=$(cut -d. -f1 /proc/uptime)
if [ "$up" -lt 120 ]; then
    echo "kart yeni açıldı, $((120 - up)) s bekleniyor..."
    sleep $((120 - up))
fi

# Kamera düğümleri her açılışta yeniden numaralanır: /dev/video-imx477-cam0'ı oluştur
if [ ! -e /dev/video-imx477-cam0 ]; then
    echo "kamera kuruluyor: camera-isp-sdk setup"
    camera-isp-sdk setup || { echo "camera-isp-sdk setup başarısız"; exit 1; }
fi

source /opt/t3-edgeai-env
cd "$HERE"
exec python3 -u qr_cam.py "$@"
