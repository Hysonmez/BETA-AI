#!/usr/bin/env bash
# HATGOZ degerlendirme girisi.  olcum/calistir.py bu betigi takim klasorunun
# calisma kopyasinda, root olarak ve internetsiz calistirir.
#
# Tanimli ortam degiskenleri (calistir.py verir): TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI.
# Elle calistirmada tanimli degilse bu klasore gore varsayilanlara duser.
set -euo pipefail

KOK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TEST_SETI="${TEST_SETI:-$KOK/test-seti}"
export CIKTI_DIZINI="${CIKTI_DIZINI:-$KOK/cikti}"

# Edge AI ortam degiskenleri: calistir.py bunlari zaten yukler.  Elle
# calistirmada da yuklensin diye burada bir kez daha okunur.  Dosya tanimsiz
# degiskenlere dokunabilecegi icin set -u bu sirada gecici olarak kapatilir;
# boylece ortam dosyasindaki bir ayrinti degerlendirmeyi dusuremez.
if [ -f /opt/t3-edgeai-env ]; then
    set +u
    # shellcheck disable=SC1091
    . /opt/t3-edgeai-env >/dev/null 2>&1 || true
    set -u
fi

mkdir -p "$CIKTI_DIZINI"
exec python3 "$KOK/src/degerlendir.py"
