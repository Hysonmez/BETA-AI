#!/usr/bin/env bash
# Yakalama overlay'ini T3 Gemstone O1'e kurar ve doğrular.
#
# Kart üzerinde, root olarak, bu klasörden çalıştırın:
#   sudo bash kur-dtbo.sh
#
# Betik yeniden başlatmaz. `--etkinlestir` overlay'i /boot/uEnv.txt'ye yazar;
# bu seçenek olmadan yalnızca overlay'i canlı cihaz ağacına karşı doğrular.
set -euo pipefail

OVERLAY="k3-am67a-t3-gem-o1-yarasa-inmp441.dtbo"
HEDEF="/boot/overlays/$OVERLAY"
UENV="/boot/uEnv.txt"
MODULLER=(
  kernel-module-snd-soc-core
  kernel-module-snd-soc-simple-card
  kernel-module-snd-soc-simple-card-utils
  kernel-module-snd-soc-davinci-mcasp
  kernel-module-snd-soc-spdif-rx
)

kabuk() { printf '\n== %s\n' "$*"; }

if [ "$(id -u)" -ne 0 ]; then
  echo "root olarak calistirin: sudo bash $0" >&2
  exit 1
fi

kabuk "kernel surumu"
SURUM="$(uname -r)"
echo "$SURUM"

kabuk "modul paketleri"
eksik=()
for modul in "${MODULLER[@]}"; do
  paket="${modul}-${SURUM}"
  if dpkg-query -W -f='${Status}' "$paket" 2>/dev/null | grep -q 'installed'; then
    echo "var: $paket"
  else
    eksik+=("$paket")
  fi
done
if [ ${#eksik[@]} -gt 0 ]; then
  echo "eksik: ${eksik[*]}"
  echo "kur: sudo apt install ${eksik[*]}"
fi

kabuk "modulleri yukle"
for m in snd-soc-core snd-soc-simple-card snd-soc-simple-card-utils snd-soc-davinci-mcasp snd-soc-spdif-rx; do
  if modinfo "$m" >/dev/null 2>&1; then
    modprobe "$m" && echo "yuklendi: $m" || echo "YUKLENEMEDI: $m"
  else
    echo "modul yok: $m"
  fi
done

kabuk "overlay dogrula"
if [ ! -f "$OVERLAY" ]; then
  echo "overlay yok: $OVERLAY (once derleyin)" >&2
  exit 1
fi
cp -f "$OVERLAY" "$HEDEF"
echo "kuruldu: $HEDEF"
if command -v fdtoverlay >/dev/null 2>&1; then
  fdtoverlay -i /boot/k3-am67a-t3-gem-o1.dtb -o /tmp/yarasa-dogrula.dtb "$HEDEF" \
    && echo "fdtoverlay: uygun" || { echo "fdtoverlay: HATA" >&2; exit 1; }
else
  echo "fdtoverlay yok (device-tree-compiler paketi gerekli)"
fi

if [ "${1:-}" = "--etkinlestir" ]; then
  kabuk "uEnv.txt guncelle"
  cp -n "$UENV" "$UENV.yarasa-yedek" || true
  if grep -q "$OVERLAY" "$UENV"; then
    echo "zaten ekli"
  else
    python3 - "$UENV" "$OVERLAY" <<'PY'
import sys
yol, overlay = sys.argv[1], sys.argv[2]
satirlar = open(yol, encoding="utf-8").read().splitlines()
for i, satir in enumerate(satirlar):
    if satir.startswith("overlays="):
        satirlar[i] = satir.rstrip() + " " + overlay
        break
else:
    satirlar.append("overlays=" + overlay)
open(yol, "w", encoding="utf-8").write("\n".join(satirlar) + "\n")
print(satirlar[i] if "i" in dir() else "overlays satiri eklendi")
PY
  fi
  echo "yeniden baslatmadan etkin olmaz: sudo reboot"
else
  echo
  echo "Etkinlestirmek icin: sudo bash $0 --etkinlestir && sudo reboot"
fi
