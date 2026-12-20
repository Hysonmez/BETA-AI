#!/bin/sh
# One bench recording: spins the motors through the throttle steps while the O1 IMU records.
#   sudo ./oturum.sh <durum> <motor> <tekrar> [adimlar] [adim_s]
#   sudo ./oturum.sh saglam 0 1                -> 1210_saglam_m0_g30-40-50_r1.phr + .cmd.csv
#   sudo ./oturum.sh kesik5 3 1 30,40,50 20
# durum: saglam, siyah, pervanesiz, kesik5, kesik10, bant, gevsek, yipranmis (motor = the damaged one; 0 for saglam/siyah/pervanesiz)
set -eu
[ $# -ge 3 ] || { sed -n 2,8p "$0"; exit 2; }
DURUM=$1 MOTOR=$2 TEKRAR=$3 ADIM=${4:-30,40,50} SURE=${5:-20}
case "$DURUM" in saglam|siyah|pervanesiz|kesik5|kesik10|bant|gevsek|yipranmis) ;; *) echo "bilinmeyen durum: $DURUM"; exit 2;; esac
case "$MOTOR" in 0|1|2|3|4) ;; *) echo "motor 0-4 olmali"; exit 2;; esac
cd "$(dirname "$0")"
AD="$(date +%m%d)_${DURUM}_m${MOTOR}_g$(echo "$ADIM" | tr , -)_r${TEKRAR}"
[ ! -e "$AD.phr" ] || { echo "$AD.phr zaten var; tekrar numarasini artirin"; exit 2; }
N=$(echo "$ADIM" | tr , '\n' | wc -l)
KAYIT_S=$(( 3 + N * (SURE + 2) + 2 + 4 ))
# USB microphone: taken from $MIC (e.g. sudo MIC=plughw:1,0 ./oturum.sh ...), else the first USB card arecord lists
MIC=${MIC:-$(arecord -l 2>/dev/null | sed -n 's/^card \([0-9]*\):.*USB.*device \([0-9]*\):.*/plughw:\1,\2/p' | head -1)}
REC="./imu_record -o $AD.phr -s $KAYIT_S -l '$DURUM motor $MOTOR adimlar $ADIM %'"
if [ -n "$MIC" ]; then
  echo "mikrofon: $MIC"
  REC="./mic_kayit.sh $AD $KAYIT_S $MIC & $REC; wait"
else
  echo "mikrofon yok: yalniz IMU kaydi"
fi
./motor_run -o "$AD.cmd.csv" -p "$ADIM" -t "$SURE" -R "$REC"
python3 read_record.py "$AD.phr" || echo "(kartta numpy yoksa kontrolu Macte yapin)"
[ -z "$MIC" ] || [ -s "$AD.wav" ] || echo "UYARI: $AD.wav bos ya da yok"
