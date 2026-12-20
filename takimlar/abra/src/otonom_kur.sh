#!/usr/bin/env bash
# Kart her acildiginda SURE sn otonom DWA kaydi yapan systemd servisini kurar (abra-dwa-otonom.service).
# Kartta, repo klonlandiktan sonra calistirilir; kod klonlanan yerden calisir, baska yere kopyalanmaz.
#
# Kullanim (repo kok dizininden):
#   sudo bash takimlar/abra/src/otonom_kur.sh
#   sudo SURE=120 bash takimlar/abra/src/otonom_kur.sh    kayit suresi (sn, varsayilan 90)
#   sudo HAM=0 bash takimlar/abra/src/otonom_kur.sh       ham kamera videosunu kapat (varsayilan acik)
# Servisi kaldirma:  sudo systemctl disable --now abra-dwa-otonom.service
set -euo pipefail

[[ $EUID -eq 0 ]] || { echo "Root gerekli: sudo bash $0"; exit 1; }

SRC="$(cd "$(dirname "$0")" && pwd)"
SURE="${SURE:-90}"
HAM="${HAM:-1}"
EK_ARG=""
[[ "$HAM" == "0" ]] && EK_ARG="--no-ham-kayit"
CIKTI="$SRC/otonom"
mkdir -p "$CIKTI"
[[ -n "${SUDO_USER:-}" ]] && chown "$SUDO_USER": "$CIKTI"

cat >/etc/systemd/system/abra-dwa-otonom.service <<UNIT
[Unit]
Description=ABRA ${SURE} sn Otonom TIDL + 2B Harita & DWA Kaydedici
After=local-fs.target systemd-udev-settle.service

[Service]
Type=simple
User=root
WorkingDirectory=$SRC
ExecStart=/usr/bin/python3 -u $SRC/kart_dwa_otonom.py --sure ${SURE} --cikti-dir $CIKTI ${EK_ARG}
KillSignal=SIGINT
TimeoutStopSec=20
StandardOutput=append:$CIKTI/son_calisma.log
StandardError=append:$CIKTI/son_calisma.log

[Install]
WantedBy=multi-user.target
UNIT

systemctl daemon-reload
systemctl enable abra-dwa-otonom.service
echo "Servis etkin: $(systemctl is-enabled abra-dwa-otonom.service)"
echo "- Kart her acildiginda ${SURE} sn kayit alir: $CIKTI/otonom_NNN_pano.avi (+ _ham.avi, .csv, _ozet.json)"
[[ "$HAM" == "0" ]] && echo "- Ham video KAPALI"
echo "- Kart LED'i kayit sirasinda yanip soner, bitince sabit yanar. Gucu ondan sonra kesin."
echo "- Hemen 10 sn deneme: sudo /usr/bin/python3 $SRC/kart_dwa_otonom.py --sure 10"
