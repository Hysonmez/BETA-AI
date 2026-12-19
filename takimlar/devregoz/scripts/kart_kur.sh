#!/usr/bin/env bash
# One-time setup of a clean O1 (Gemstone OS Minimal v2026.1). Report only by default; --kur installs the Edge AI
# SDK, the accelerator overlay, the USB camera driver and v4l-utils. Safe to repeat; needs internet and a reboot.
#   bash scripts/kart_kur.sh                  # report only
#   sudo bash scripts/kart_kur.sh --kur       # install, then: sudo reboot
# Never reboots and never writes an image. /boot/uEnv.txt is backed up once before the overlay is added.
set -euo pipefail
OVERLAY=k3-am67a-t3-gem-o1-edgeai-apps.dtbo
UENV="${UENV:-/boot/uEnv.txt}"
add_overlay() {  # idempotent: the overlay appears exactly once on the single overlays= line
  if grep -qE "^overlays=(.*[[:space:]])?${OVERLAY//./\\.}([[:space:]]|\$)" "$UENV"; then echo "overlay zaten var"; return; fi
  [ "$(grep -c '^overlays=' "$UENV")" = 1 ] || { echo "HATA: $UENV içinde tek overlays= satırı yok; elle incele" >&2; return 1; }
  cp -n "$UENV" "$UENV.devregoz.bak"
  sed -i "/^overlays=/ s|[[:space:]]*\$| $OVERLAY|; s|^overlays= |overlays=|" "$UENV"
  echo "overlay eklendi"
}
[ "${1:-}" = --yalniz-overlay ] && { add_overlay; exit; }

echo "== sistem"; grep PRETTY_NAME /etc/os-release; uname -rm; findmnt -no SOURCE,FSTYPE /; df -h / /tmp
echo "== paketler"; dpkg-query -W t3-gem-o1-edgeai arm-tidl-j722s t3-onnxruntime t3-edgeai-dev 2>&1 || true
echo "== aday"; apt-cache policy t3-gem-o1-edgeai || true
echo "== overlay"; grep '^overlays=' "$UENV" || echo YOK
echo "== kamera sürücüsü"; modinfo -F filename uvcvideo 2>/dev/null || echo YOK
echo "== araçlar"; for c in git ip unshare v4l2-ctl gst-launch-1.0; do printf '%s: %s\n' "$c" "$(command -v "$c" || echo YOK)"; done
echo "== saat"; date -Is
[ "${1:-}" = --kur ] || { echo "OK rapor (değişiklik yapılmadı)"; exit 0; }

[ "$(id -u)" -eq 0 ] || { echo "HATA: --kur için root gerekli (sudo)" >&2; exit 1; }
apt-get update
apt-get install -y t3-gem-o1-edgeai git v4l-utils
# The minimal image has no USB camera driver; take the packages built with the running kernel.
R="$(uname -r)"; V="$(dpkg-query -W -f '${Version}' "kernel-$R")"
apt-get install -y "kernel-module-uvcvideo-$R=$V" "kernel-module-uvc-$R=$V" "kernel-module-videobuf2-vmalloc-$R=$V"
add_overlay
grep '^overlays=' "$UENV"
echo "OK kurulum. Sıradaki: sudo reboot, sonra scripts/kart_ortam.sh"
