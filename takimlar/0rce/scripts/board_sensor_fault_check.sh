#!/usr/bin/env bash
# ADR-0029 kart denetimi: canlı sensör arızası enjeksiyonu (donma, kesinti, doyma, jiroskop sapması). Tek O1
# randevusu için, en çok 15 dk (tahmini ~8 dk: model açılışı + 425 s zaman çizelgesi).
#
#   sudo bash scripts/board_sensor_fault_check.sh            # kart masada HAREKETSİZ durmalı
#   bash scripts/board_sensor_fault_check.sh --dry-run       # kart olmadan: simüle IMU + CPU; kart sonucu DEĞİLDİR
#   ... --base64                                             # sonuç paketini ekrana da yaz (yalnızca web terminali varsa)
#   ... --imu-read-mode poll|fifo                            # okuma kipini açıkça seç (verilmezse CLI varsayılanı:
#                                                            # poll; ADR-0034 KALDI); kullanılan kip ortam.txt ve OZET.md'ye yazılır
#
# SİMÜLASYON VERİSİ: arızalar gerçek IMU örneklerine okunduktan SONRA yazılımda eklenir (live --stimulus
# inject-freeze, kontrol komutları "on freeze|dropout|saturate|gyro-drift"). Kaynak kimliği "+inject", günlükte
# her uyarım kaydında ve arıza içeren her pencerede "simule": true. Fiziksel bir sensör arızası değildir.
#
# Adımlar (ön kayıt: docs/adr/0029-live-sensor-fault-injection.md):
#   1. ortam
#   2. tek canlı koşu (varsayılan zincir dlpf, varsayılan okuma kipi (poll; ADR-0034 FIFO koşusu
#      2026-12-18, 2026-12-17 koşusu poll) ya da --imu-read-mode, arka uç $TINY_AERO_BACKEND ya da tidl):
#      125 s dinlenme, sonra donma 3 s / 10 s, kesinti 3 s / 10 s, doyma 3 s / 10 s, jiroskop sapması 15 s,
#      sonra 246 s dinlenme (sapma geçmişinin temizlenmesi + 120 s "sonra" fazı); çizelge:
#      scripts/sensor_fault_gate.py timeline -> ariza.jsonl, ariza_konsol.txt
#   3. karar: scripts/sensor_fault_gate.py score (K1-K4) -> karar.json, OZET.md, paket
#
# Kart kuralları: /boot'a ve imaja dokunulmaz, sistem ayarı değişmez, paket kurulmaz. Yazılan dosyalar yalnızca
# çıktı klasörü (repo içinde) ve /tmp'deki uyarım kontrol dosyasıdır; o dosya ve arka plan süreçleri çıkışta
# silinir/durdurulur. Çıktı: benchmarks/o1_<tarih>/sensor_ariza/ (kuru çalıştırma: benchmarks/dryrun_<tarih>/
# sensor_ariza/; $TINY_AERO_BOARD_OUT tarih klasörünün yerine geçer). Klasör doluysa _2, _3, ... eki alan yeni bir
# klasör açılır; hiçbir dosya silinmez.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SELF="$HERE/scripts/$(basename "${BASH_SOURCE[0]}")"
cd "$HERE"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SELF"; }
DRY=0; B64=0; RM_ARG=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1 ;;
        --base64) B64=1 ;;
        --imu-read-mode)
            shift
            case "${1:-}" in poll|fifo) RM_ARG=(--imu-read-mode "$1") ;; *) usage; exit 2 ;; esac ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
    shift
done

DAY="$(date +%Y-%m-%d)"
PREFIX=o1
BE="${TINY_AERO_BACKEND:-tidl}"
if [ "$DRY" -eq 1 ]; then
    export TINY_AERO_DRY_RUN=1
    PREFIX=dryrun; BE=cpu
fi
OUT="${TINY_AERO_BOARD_OUT:-$HERE/benchmarks/${PREFIX}_$DAY}/sensor_ariza"
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then   # never mix files of two sessions
    n=2; while [ -e "${OUT}_$n" ]; do n=$((n + 1)); done; OUT="${OUT}_$n"
fi
mkdir -p "$OUT"

if [ -f /opt/t3-edgeai-env ] && [ "$DRY" -eq 0 ]; then
    set +u
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env
    set -u
fi
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
# default chain and read mode on purpose (the default live path); nothing inherited from the shell. The read mode
# is the CLI default (poll; ADR-0034 KALDI, 2026-12-18) unless --imu-read-mode names one; it is written to
# ortam.txt / OZET.md.
unset TINY_AERO_SENSOR_CHAIN TINY_AERO_IMU_READ_MODE TINY_AERO_CHAIN_IMPL TINY_AERO_FIFO_DRAIN_SAMPLES \
      TINY_AERO_SWITCH_INTERVAL_MS TINY_AERO_ALARM_MODE TINY_AERO_DEVICE_ALARM
if [ "${#RM_ARG[@]}" -gt 0 ]; then
    READ_MODE="${RM_ARG[1]}"; READ_MODE_FROM="--imu-read-mode"
else
    READ_MODE="$(python3 -c 'from tiny_aero.cli import DEFAULT_IMU_READ_MODE as m; print(m)' 2>/dev/null || echo bilinmiyor)"
    READ_MODE_FROM="CLI varsayılanı, ADR-0034"
fi

CTL="$(mktemp "${TMPDIR:-/tmp}/tiny-aero-ariza.XXXXXX")"; rm -f "$CTL"   # created by live --stimulus
BG=()
cleanup() {
    local p
    [ -w "$CTL" ] && printf 'off\n' > "$CTL" 2>/dev/null
    for p in ${BG[@]+"${BG[@]}"}; do
        pkill -P "$p" 2>/dev/null || true   # children first (e.g. the timeline's running sleep)
        kill "$p" 2>/dev/null || true
    done
    rm -f "$CTL"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

declare -a STEPS=()
step() {  # step <ad> <komut...>: çalıştır, durumu kaydet, devam et
    local name="$1"; shift
    echo "== $(date +%H:%M:%S) $name"
    if "$@"; then STEPS+=("| $name | tamam |"); else STEPS+=("| $name | HATA (kod $?) |"); fi
}

ortam() {
    {
        echo "tarih: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "kernel: $(uname -srm)"
        grep -E '^PRETTY_NAME=' /etc/os-release 2>/dev/null || true
        echo "python: $(python3 --version 2>&1)"
        echo "edgeai paketi: $(dpkg-query -W -f='${Package} ${Version}' t3-gem-o1-edgeai 2>/dev/null || echo yok)"
        echo "root: $([ "$(id -u)" -eq 0 ] && echo evet || echo HAYIR)"
        echo "spidev0.3: $([ -e /dev/spidev0.3 ] && echo var || echo YOK)"
        echo "git: ${TINY_AERO_GIT_SHA:-$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo bilinmiyor)}"
        echo "kip: $([ "$DRY" -eq 1 ] && echo 'KURU ÇALIŞTIRMA (simüle IMU, CPU)' || echo kart); arka uç: $BE"
        echo "okuma kipi: $READ_MODE ($READ_MODE_FROM)"
        echo "veri: enjekte arızalar SİMÜLASYON VERİSİDİR (kaynak +inject, günlükte simule)"
        python3 -c "import onnxruntime as o; print('onnxruntime', o.__version__, o.get_available_providers())"
    } > "$OUT/ortam.txt" 2>&1
    cat "$OUT/ortam.txt"
    [ "$DRY" -eq 1 ] || { [ -e /dev/spidev0.3 ] && [ "$(id -u)" -eq 0 ]; }
}

play_timeline() {  # writes the commands once the live process produces windows
    local log="$1" pid="$2" dur cmd
    while ! grep -q '"kind": *"window"' "$log" 2>/dev/null; do
        kill -0 "$pid" 2>/dev/null || return 1
        sleep 0.2
    done
    while read -r dur cmd; do
        # shellcheck disable=SC2086
        TINY_AERO_STIMULUS_CONTROL="$CTL" bash "$HERE/scripts/stimulus.sh" $cmd > /dev/null || return 1
        echo "   $(date +%H:%M:%S) uyarım: $cmd ($dur s; yazılım enjeksiyonu, SİMÜLASYON VERİSİ)"
        sleep "$dur"
    done < "$OUT/zaman_cizelgesi.txt"
    TINY_AERO_STIMULUS_CONTROL="$CTL" bash "$HERE/scripts/stimulus.sh" off > /dev/null 2>&1 || true
}

fault_run() {
    local log="$OUT/ariza.jsonl" total pid tl rc
    python3 "$HERE/scripts/sensor_fault_gate.py" timeline > "$OUT/zaman_cizelgesi.txt" || return 1
    total=$(awk '{ s += $1 } END { printf "%d", s + 10 }' "$OUT/zaman_cizelgesi.txt")
    echo "   zaman çizelgesi: $(tr '\n' ';' < "$OUT/zaman_cizelgesi.txt") toplam $total s"
    rm -f "$CTL"
    python3 -m tiny_aero live --backend "$BE" ${RM_ARG[@]+"${RM_ARG[@]}"} --stimulus inject-freeze \
        --stimulus-control "$CTL" --seconds "$total" --quiet --log "$log" > "$OUT/ariza_konsol.txt" 2>&1 &
    pid=$!; BG+=("$pid")
    play_timeline "$log" "$pid" & tl=$!; BG+=("$tl")
    wait "$pid"; rc=$?
    pkill -P "$tl" 2>/dev/null; kill "$tl" 2>/dev/null; wait "$tl" 2>/dev/null
    [ "$rc" -eq 0 ] || { tail -5 "$OUT/ariza_konsol.txt"; return "$rc"; }
    return 0
}

verdict() {
    python3 "$HERE/scripts/sensor_fault_gate.py" score "$OUT/ariza.jsonl" --out "$OUT/karar.json" \
        > /dev/null 2> "$OUT/karar.txt"
    local rc=$?
    cat "$OUT/karar.txt"
    python3 - "$OUT/karar.json" <<'PYEOF' || true
import json, sys
k = json.load(open(sys.argv[1]))
print(f"   kaynak {k.get('kaynak')}  kart ölçümü {k.get('kart_olcumu')}  karar {k.get('karar')}")
for f, d in (k.get("K1") or {}).items():
    print(f"   K1 {f:10s} {'geçti' if d.get('gecti') else 'KALDI'}  K2 dönüş penceresi {k['K2'][f]['donus_penceresi']}")
for ph in ("once", "sonra"):
    d = (k.get("K3") or {}).get(ph) or {}
    print(f"   K3 {ph:5s} {'geçti' if d.get('gecti') else 'KALDI'}  alarmlar {d.get('alarmlar')}")
print(f"   K4 {'geçti' if (k.get('K4') or {}).get('gecti') else 'KALDI'}")
PYEOF
    return $rc
}

T0=$(date +%s)
step "ortam" ortam
if [ "$DRY" -eq 0 ] && [ "${STEPS[${#STEPS[@]}-1]}" != "| ortam | tamam |" ]; then
    echo "ortam denetimi geçmedi (root ve /dev/spidev0.3 gerekli); canlı koşu başlatılmadı." >&2
    exit 1
fi
step "canlı koşu: dört enjekte arıza (SİMÜLASYON VERİSİ)" fault_run
step "karar (ADR-0029 K1-K4)" verdict

{
    echo "# ADR-0029 canlı sensör arızası enjeksiyonu ($DAY)"
    echo
    if [ "$DRY" -eq 1 ]; then
        echo "**KURU ÇALIŞTIRMA: simüle IMU ve CPU; bu klasör O1 ölçümü DEĞİLDİR.**"
    else
        echo "Bu klasördeki dosyalar T3 Gemstone O1 üzerinde \`scripts/board_sensor_fault_check.sh\` ile üretildi (kart hareketsiz)."
    fi
    echo
    echo "**Enjekte edilen arızalar simülasyon verisidir:** gerçek IMU örneklerine okunduktan sonra yazılımda eklendi"
    echo "(kaynak \`+inject\`, günlükte \`simule\`). Fiziksel sensör arızası değildir."
    echo
    echo "Okuma kipi: \`$READ_MODE\` ($READ_MODE_FROM; günlükte \`identity.imu_read_mode\`)."
    echo
    echo "Süre: $(( ($(date +%s) - T0) / 60 )) dk. Kural: docs/adr/0029-live-sensor-fault-injection.md."
    echo
    echo "| Adım | Durum |"
    echo "|---|---|"
    printf '%s\n' "${STEPS[@]}"
    echo
    echo "Ayrıntı: karar.json (K1 neden ve gecikme, K2 dönüş, K3 dinlenme alarmları, K4 etiketler)."
} > "$OUT/OZET.md"
for f in "$OUT"/*.jsonl; do [ -f "$f" ] && gzip -f "$f"; done
PKG="$(dirname "$OUT")/$(basename "$OUT")_${PREFIX}_$DAY.tar.gz"
tar -czf "$PKG" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo
cat "$OUT/OZET.md"
echo "çıktılar: $OUT"
echo "paket   : $PKG ($(du -h "$PKG" | cut -f1)); bilgisayara: scp <kart>:$PKG ."
if [ "$B64" -eq 1 ]; then echo "---- base64 başı ----"; base64 "$PKG"; echo "---- base64 sonu ----"; fi
grep -q '"karar": "GEÇTİ"' "$OUT/karar.json" 2>/dev/null
