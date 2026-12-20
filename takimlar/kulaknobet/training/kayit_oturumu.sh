#!/usr/bin/env bash
# Recording session on the T3-GEM-O1 with FIXED gain (docs/03). One call = one file.
#
#   bash training/kayit_oturumu.sh --oturum s07 --tur street --mesafe na --sure 600 --mekan kadikoy-sahil \
#        [--cihaz hw:1,0] [--kazanc 60%] [--sr 48000] [--not "rain, light traffic"]
#
# File name: <oturum>_<tur>_<mesafe>[_NN].wav  (lowercase a-z 0-9 '-' only; never overwrites).
# During recording press ENTER to toggle "drone on / drone off" (times go to <file>.olaylar.csv); type q + ENTER
# to stop early. NO SPEECH: nobody talks near the mic; delete any segment with voices before uploading.
# Each recording appends one row to sessions.csv (same folder) and writes a quick level/clipping check.
set -uo pipefail
BURASI="$(cd "$(dirname "$0")/.." && pwd)"

OTURUM="" TUR="" MESAFE="na" SURE="" MEKAN="" CIHAZ="" KAZANC="" SR=48000 NOT="" DIZIN="$HOME/kulaknobet_kayit"
while [ $# -gt 0 ]; do
    case "$1" in
        --oturum) OTURUM="$2"; shift 2 ;;
        --tur) TUR="$2"; shift 2 ;;
        --mesafe) MESAFE="$2"; shift 2 ;;
        --sure) SURE="$2"; shift 2 ;;
        --mekan) MEKAN="$2"; shift 2 ;;
        --cihaz) CIHAZ="$2"; shift 2 ;;
        --kazanc) KAZANC="$2"; shift 2 ;;
        --sr) SR="$2"; shift 2 ;;
        --not) NOT="$2"; shift 2 ;;
        --dizin) DIZIN="$2"; shift 2 ;;
        *) echo "unknown argument: $1"; exit 2 ;;
    esac
done
for v in OTURUM TUR SURE MEKAN; do
    [ -n "${!v}" ] || { echo "missing --${v,,}"; exit 2; }
done
for v in OTURUM TUR MESAFE MEKAN; do
    [[ "${!v}" =~ ^[a-z0-9-]+$ ]] || { echo "--${v,,} '${!v}': use only a-z 0-9 '-'"; exit 2; }
done
[[ "$SURE" =~ ^[0-9]+$ ]] || { echo "--sure must be seconds"; exit 2; }

if [ -z "$CIHAZ" ]; then
    KART=$(arecord -l | awk '/^card [0-9]+:.*USB/ {sub(":", "", $2); print $2; exit}')
    [ -n "$KART" ] || { echo "no USB capture card; pass --cihaz hw:X,0"; exit 1; }
    CIHAZ="hw:${KART},0"
fi
KART_NO="${CIHAZ#hw:}"; KART_NO="${KART_NO%%,*}"
mkdir -p "$DIZIN"

# fixed gain: set the capture control if asked, always disable AGC if such a control exists, log the mixer state
KONTROL=$(amixer -c "$KART_NO" scontrols 2>/dev/null | grep -oE "'(Mic|Capture)'" | head -1 | tr -d "'")
if [ -n "$KAZANC" ] && [ -n "$KONTROL" ]; then
    amixer -c "$KART_NO" sset "$KONTROL" "$KAZANC" cap >/dev/null && echo "gain: $KONTROL = $KAZANC"
fi
if amixer -c "$KART_NO" scontrols 2>/dev/null | grep -q "Auto Gain Control"; then
    amixer -c "$KART_NO" sset "Auto Gain Control" off >/dev/null && echo "Auto Gain Control: off"
fi
KAZANC_DURUM=$(amixer -c "$KART_NO" sget "${KONTROL:-Mic}" 2>/dev/null | grep -oE "\[[0-9]+%\]" | head -1 | tr -d '[]')

TABAN="${OTURUM}_${TUR}_${MESAFE}"
DOSYA="$DIZIN/${TABAN}.wav"; i=1
while [ -e "$DOSYA" ]; do DOSYA="$DIZIN/${TABAN}_$(printf %02d $i).wav"; i=$((i+1)); done
OLAY="${DOSYA%.wav}.olaylar.csv"
echo "zaman_s,olay" > "$OLAY"

echo "== recording $SURE s from $CIHAZ at $SR Hz -> $DOSYA  (ENTER = toggle drone on/off, q = stop)"
BASLANGIC_ISO=$(date -Iseconds)
arecord -q -D "$CIHAZ" -f S16_LE -r "$SR" -c 1 -d "$SURE" "$DOSYA" &
PID=$!
T0=$(date +%s.%N)
DURUM=off
while kill -0 "$PID" 2>/dev/null; do
    if read -r -t 1 satir; then
        if [ "$satir" = "q" ]; then kill -INT "$PID"; break; fi
        T=$(awk -v a="$(date +%s.%N)" -v b="$T0" 'BEGIN { printf "%.2f", a - b }')
        if [ "$DURUM" = off ]; then DURUM=on; else DURUM=off; fi
        echo "$T,drone_$DURUM" >> "$OLAY"
        echo "  [$T s] drone_$DURUM"
    fi
done
wait "$PID" 2>/dev/null

python3 "$BURASI/src/mic_test.py" --analiz "$DOSYA" > /dev/null || true
OZET=$(python3 -c "import json,sys; r=json.load(open(sys.argv[1])); print(r['sure_s'], r['tepe_dbfs'], r['kirpilma_orani'], r['ornekleme_hz'], '|'.join(r['bayraklar']))" "${DOSYA%.wav}.rapor.json" 2>/dev/null || echo "0 0 0 0 analysis-failed")
read -r SURE_GERCEK TEPE KIRP SR_GERCEK BAYRAK <<< "$OZET"
echo "== done: ${SURE_GERCEK}s, peak ${TEPE} dBFS, clip ${KIRP}, flags: ${BAYRAK}"
awk -v t="$TEPE" 'BEGIN { exit !(t > -3) }' && echo "!! peak above -3 dBFS: lower the gain for the next take (target ~ -12 dBFS at 5 m)"

CSV="$DIZIN/sessions.csv"
[ -f "$CSV" ] || cp "$BURASI/training/sessions_sablon.csv" "$CSV"
NOT_TEMIZ=$(echo "$NOT" | tr ',' ';')
# device names like hw:1,0 contain a comma -> CSV-quote that field (an unquoted comma shifts every later column)
echo "$(basename "${DOSYA%.wav}"),$(date +%F),$MEKAN,$TUR,$MESAFE,$(basename "$DOSYA"),\"$CIHAZ\",$SR_GERCEK,${KAZANC_DURUM:-unknown},$BASLANGIC_ISO,$SURE_GERCEK,$TEPE,$KIRP,$(basename "$OLAY"),,${NOT_TEMIZ}" >> "$CSV"
echo "row appended to $CSV"
