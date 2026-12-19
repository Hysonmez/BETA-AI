#!/bin/sh
# Microphone track for one bench recording (USB microphone on the O1):
#   ./mic_kayit.sh <ad> <saniye> [aygit]  -> <ad>.wav (48 kHz, mono, 16 bit) and <ad>.wav.t0
# <ad>.wav.t0 holds CLOCK_MONOTONIC in ns (the clock imu_record and motor_run use) taken just before arecord starts,
# so the sound can be put on the same time axis as the IMU and the throttle log. Device: 3rd argument, else $MIC.
set -eu
[ $# -ge 2 ] || { sed -n 2,5p "$0"; exit 2; }
DEV=${3:-${MIC:-}}
[ -n "$DEV" ] || { echo "mikrofon aygiti yok (arecord -l ile bakin)"; exit 2; }
exec python3 -c 'import os, sys, time
open(sys.argv[1], "w").write("%d\n" % time.monotonic_ns())
os.execvp("arecord", ["arecord", "-q", "-D", sys.argv[2], "-f", "S16_LE", "-r", "48000", "-c", "1", "-d", sys.argv[3], sys.argv[4]])' \
  "$1.wav.t0" "$DEV" "$2" "$1.wav"
