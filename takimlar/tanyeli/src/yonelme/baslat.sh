#!/bin/bash
# Yer gosterimi: ucus servisini durdurur, gosteriyi calistirir. Kapatmak: Ctrl+C
#   sudo bash ~/yonelme/baslat.sh          servolu
#   sudo bash ~/yonelme/baslat.sh --kuru   servosuz
# ucus servisi geri ACILMAZ (hizlandirici sik el degistirince takiliyor); kart yeniden baslayinca kendisi acilir.
[ "$(id -u)" = 0 ] || { echo "basina sudo yazin"; exit 1; }
cd "$(dirname "$0")" || exit 1
trap : INT
systemctl stop ucus
python3 -u gosteri.py "$@" 2>&1 | tee -i /tmp/gosteri_canli.log
grep -q "Create state function failed" /tmp/gosteri_canli.log && echo "HIZLANDIRICI TAKILI: sudo reboot yapin, sonra yeniden deneyin"
