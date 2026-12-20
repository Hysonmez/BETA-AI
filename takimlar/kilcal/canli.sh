#!/usr/bin/env bash
# Canlı akış modu (jüri değerlendirmesinden ayrı): kamera (CSI / USB-V4L2) ya da klasör akışı üzerinde
# kare kare PCB anomali tespiti + kart sensörleri. Ayrıntı ve seçenekler: python3 src/canli.py --help
#   ./canli.sh                                     # oto: CSI -> USB -> test-seti/goruntuler
#   ./canli.sh --kaynak /dev/video2 --kategori pcb1 --kirp oto --kaydet
#   ./canli.sh --kaynak klasor --fps 2 --en-cok 10 --son-kare
# TIDL (MODEL_TURU=tidl16) ve /dev/i2c, /dev/video erişimi için: sudo -E ./canli.sh ...
set -euo pipefail
TAKIM_DIZINI="$(cd "$(dirname "$0")" && pwd)"
# Model türü degerlendir.sh'taki TEK AYARDAN okunur (ortamda MODEL_TURU verilirse o geçerli).
VARSAYILAN="$(sed -n 's/^MODEL_TURU="\${MODEL_TURU:-\([^}]*\)}"$/\1/p' "$TAKIM_DIZINI/degerlendir.sh")"
export MODEL_TURU="${MODEL_TURU:-${VARSAYILAN:-cpu_q8}}"
# Edge AI ortamı (TIDL kitaplıkları) varsa yüklenir.
if [ -f /opt/t3-edgeai-env ] && [ -z "${EDGEAI_VERSION:-}" ]; then set +u; . /opt/t3-edgeai-env || true; set -u; fi
# TIDL arşivleri (model/*.tar, *.tar.xz, parçalı *.tar.xz.00) açılmamışsa aç.
for t in "$TAKIM_DIZINI"/model/"$MODEL_TURU"_*.tar*; do
  d="${t%%.tar*}"
  [ -e "$t" ] && [ ! -d "$d" ] && bash "$TAKIM_DIZINI/kurulum.sh" && break
done
# Python ortamı: sistem python3'te requirements.txt paketleri (Pillow) varsa o kullanılır. Yoksa olcum/calistir.py ile
# aynı biçimde bir sanal ortam (--system-site-packages: numpy, onnxruntime / TIDL kartın sisteminden gelir) bir kez kurulur
# ve sonraki çalıştırmalarda yeniden kullanılır. Yer: CANLI_VENV (varsayılan ~/.cache/<takım klasörü>-canli/venv;
# takım klasörünün dışında, depo/kontrol.py etkilenmez). İlk kurulum internet ister; sonrası internetsiz çalışır.
PY=python3
if ! python3 -c "import PIL" 2>/dev/null; then
  VENV="${CANLI_VENV:-${XDG_CACHE_HOME:-$HOME/.cache}/$(basename "$TAKIM_DIZINI")-canli/venv}"
  if ! "$VENV/bin/python" -c "import PIL" 2>/dev/null; then
    echo "Pillow sistemde yok; sanal ortam kuruluyor: $VENV (bir kez)" >&2
    if ! python3 -m venv --system-site-packages --without-pip "$VENV"; then
      echo "HATA: sanal ortam açılamadı (python3 venv modülü yok?). Seçenek: sudo apt install python3-pil" >&2; exit 1
    fi
    if ! "$VENV/bin/python" -m pip install --disable-pip-version-check --no-input --retries 2 --timeout 20 -r "$TAKIM_DIZINI/requirements.txt" >&2; then
      echo "HATA: requirements.txt kurulamadı ($VENV). İnternet bağlantısı (ya da pip) yok gibi görünüyor." >&2
      echo "  İnternet varken bir kez ./canli.sh çalıştırın; sonra internetsiz çalışır." >&2
      echo "  Alternatif: sudo apt install python3-pil  ya da  pip3 install -r $TAKIM_DIZINI/requirements.txt" >&2
      exit 1
    fi
  fi
  PY="$VENV/bin/python"
fi
exec "$PY" "$TAKIM_DIZINI/src/canli.py" --tur "$MODEL_TURU" "$@"
