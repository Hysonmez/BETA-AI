#!/usr/bin/env bash
# Microphone check on the T3-GEM-O1 (Thursday morning, docs/03). Records 60 s of SILENCE (no speech!) and
# analyses it for clipping, DC offset, 50 Hz hum and narrow-band whine.
#   bash training/mic_kontrol.sh            # auto-picks the first USB capture card
#   bash training/mic_kontrol.sh hw:1,0 60  # explicit device and duration
set -uo pipefail
cd "$(dirname "$0")/.."

echo "== ALSA capture devices =="
arecord -l || { echo "arecord missing: sudo apt install alsa-utils"; exit 1; }

CIHAZ="${1:-}"
SURE="${2:-60}"
if [ -z "$CIHAZ" ]; then
    KART=$(arecord -l | awk '/^card [0-9]+:.*USB/ {sub(":", "", $2); print $2; exit}')
    [ -n "$KART" ] || { echo "No USB capture card found. Pass the device, e.g. hw:1,0"; exit 1; }
    CIHAZ="hw:${KART},0"
fi
KART_NO="${CIHAZ#hw:}"; KART_NO="${KART_NO%%,*}"

DIZIN="$HOME/kulaknobet_mic/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$DIZIN"
echo "== device $CIHAZ -> $DIZIN =="
echo "== mixer controls (look for Auto Gain Control / Noise Suppression: they must be OFF) =="
amixer -c "$KART_NO" scontents 2>/dev/null | tee "$DIZIN/mikser.txt" | grep -E "Simple mixer|Capture|Playback|Auto|Gain|Noise" || true
arecord -D "$CIHAZ" --dump-hw-params -d 1 /dev/null 2>&1 | grep -E "FORMAT|CHANNELS|RATE" | tee "$DIZIN/hw_params.txt" || true

echo "== recording ${SURE} s of silence; keep quiet, no talking =="
python3 src/mic_test.py --cihaz "$CIHAZ" --sure "$SURE" --cikis "$DIZIN/sessizlik.wav" > "$DIZIN/rapor_stdout.json" || exit 1
python3 - "$DIZIN/sessizlik.rapor.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"\nsample rate {r['ornekleme_hz']} Hz | peak {r['tepe_dbfs']} dBFS | rms {r['rms_dbfs']} dBFS | clip {r['kirpilma_orani']}")
print("hum prominence (dB):", r["ugultu_50hz_belirginlik_db"])
print("tones:", r["dar_bant_tonlar_hz_db"])
print("FLAGS:", *r["bayraklar"], sep="\n  ")
EOF
echo
echo "Next (manual): play an ITU ARIS drone clip from a phone ~2 m from the mic and run"
echo "  python3 src/mic_test.py --cihaz $CIHAZ --sure 20 --cikis $DIZIN/drone_oynatma.wav"
echo "and confirm the rotor harmonics are visible (not removed by mic DSP) in drone_oynatma.spektrum.png/csv."
echo "Files: $DIZIN"
