#!/usr/bin/env bash
# ADR-0031 kart denetimi: yük altında uçtan uca gerçek zamanlılık (çekirdek sabitleme + SCHED_FIFO). Tek O1
# randevusu için, en çok ~20 dk (8 hücre × 120 s + model açılışları; başta tahmini süre yazılır).
#
#   sudo bash scripts/board_rt_load_check.sh             # tam matris; kart masada HAREKETSİZ durmalı
#   bash scripts/board_rt_load_check.sh --dry-run        # kart olmadan: simüle IMU + CPU, yalnızca cpu hücreleri,
#                                                        # hücre başına 20 s; SİMÜLASYON, kart sonucu DEĞİLDİR
#   ... --seconds S                                      # hücre süresi (ön kayıt 120; başka değer karar vermez)
#   ... --base64                                         # sonuç paketini ekrana da yaz (yalnızca web terminali varsa)
#
# Matris (ön kayıt: docs/adr/0031-realtime-under-load.md): {bosta, yuk} × {tidl, cpu} × {varsayilan, rt}, FIFO okuma
# kipi, varsayılan zincir (dlpf), adım 32. Çekirdek sayısı N (nproc), çıkarım çekirdeği C = N-1, yük = N-1 meşgul
# döngü süreci (scripts/cpu_load.py, saf Python) çekirdek 0..N-2'ye birer birer sabitli. rt = --cpu-affinity C
# --rt-priority 50. Sıra: tidl sonra cpu; her birinde bosta_varsayilan, bosta_rt, yuk_varsayilan, yuk_rt.
# Karar: scripts/rt_load_score.py (G1-G6, R1-R4) -> karar.json, OZET.md, paket.
#
# Kart kuralları: /boot'a ve imaja dokunulmaz, sistem ayarı değişmez (sched_rt_runtime_us ve frekans yöneticisi
# yalnızca okunur), paket kurulmaz. Yazılan dosyalar yalnızca çıktı klasörü (repo içinde) ve /tmp'deki yük PID
# dosyasıdır; yük süreçleri çıkışta (tuzak) durdurulur. Çıktı: benchmarks/o1_<tarih>/rt_yuk/ (kuru çalıştırma:
# benchmarks/dryrun_<tarih>/rt_yuk_prova/; $TINY_AERO_BOARD_OUT tarih klasörünün yerine geçer). Klasör doluysa
# _2, _3, ... eki alan yeni bir klasör açılır; hiçbir dosya silinmez.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SELF="$HERE/scripts/$(basename "${BASH_SOURCE[0]}")"
cd "$HERE"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SELF"; }
DRY=0; B64=0; CELL_S=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1 ;;
        --base64) B64=1 ;;
        --seconds) shift; CELL_S="${1:-}" ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
    shift
done
if [ -z "$CELL_S" ]; then CELL_S=120; [ "$DRY" -eq 1 ] && CELL_S=20; fi
case "$CELL_S" in ''|*[!0-9]*) echo "--seconds tam sayı olmalı" >&2; exit 2 ;; esac
if [ "$CELL_S" -lt 3 ] || [ "$CELL_S" -gt 135 ]; then
    echo "--seconds 3..135 olmalı (toplam süre ~20 dk sınırı)" >&2; exit 2
fi
PRIO=50

DAY="$(date +%Y-%m-%d)"
PREFIX=o1; SUB=rt_yuk
BACKENDS="tidl cpu"
if [ "$DRY" -eq 1 ]; then
    export TINY_AERO_DRY_RUN=1
    PREFIX=dryrun; SUB=rt_yuk_prova; BACKENDS=cpu   # no TIDL off the board: tidl cells stay missing (EKSİK)
else
    [ -n "${TINY_AERO_DRY_RUN:-}" ] && echo "not: TINY_AERO_DRY_RUN ortamda vardı, kart koşusu için kaldırıldı" >&2
    unset TINY_AERO_DRY_RUN
fi
OUT="${TINY_AERO_BOARD_OUT:-$HERE/benchmarks/${PREFIX}_$DAY}/$SUB"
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
# default chain on purpose; read mode is given per run (fifo); nothing inherited from the shell
unset TINY_AERO_SENSOR_CHAIN TINY_AERO_IMU_READ_MODE TINY_AERO_CHAIN_IMPL TINY_AERO_FIFO_DRAIN_SAMPLES \
      TINY_AERO_SWITCH_INTERVAL_MS TINY_AERO_ALARM_MODE TINY_AERO_DEVICE_ALARM TINY_AERO_CONSISTENCY
PY="${PY:-python3}"

NCPU="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)"
if [ "$NCPU" -lt 2 ]; then echo "HATA: en az 2 çekirdek gerekli (nproc=$NCPU)" >&2; exit 3; fi
INFER=$((NCPU - 1)); NLOAD=$((NCPU - 1)); LOADCPUS="0-$((NCPU - 2))"
[ "$NLOAD" -eq 1 ] && LOADCPUS=0
NB=$(echo $BACKENDS | wc -w | tr -d ' ')
EXPECT_MIN=$(( (NB * 4 * (CELL_S + 15) + 59) / 60 ))

LOADPID=""; LOADPIDFILE="$(mktemp "${TMPDIR:-/tmp}/tiny-aero-yuk.XXXXXX")"; rm -f "$LOADPIDFILE"
stop_load() {
    local p
    if [ -n "$LOADPID" ]; then
        kill -TERM "$LOADPID" 2>/dev/null || true
        for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$LOADPID" 2>/dev/null || break; sleep 0.5; done
        kill -KILL "$LOADPID" 2>/dev/null || true
        wait "$LOADPID" 2>/dev/null || true
        LOADPID=""
    fi
    if [ -f "$LOADPIDFILE" ]; then   # backstop: workers the parent did not reap
        while read -r p; do [ -n "$p" ] && kill -KILL "$p" 2>/dev/null; done < "$LOADPIDFILE"
        rm -f "$LOADPIDFILE"
    fi
}
LIVEPID=""
stop_live() {  # the live run of the current cell, if a signal interrupted the wait for it
    if [ -n "$LIVEPID" ]; then
        kill -TERM "$LIVEPID" 2>/dev/null || true
        wait "$LIVEPID" 2>/dev/null || true
        LIVEPID=""
    fi
}
cleanup() { stop_live; stop_load; }
trap cleanup EXIT
trap 'exit 130' INT TERM   # the live run waits in "wait" (below), so the trap fires at once, not after the cell

{
    echo "tarih: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "kernel: $(uname -srm)"
    echo "uname -v: $(uname -v)"   # PREEMPT / PREEMPT_RT: needed to read R1/R4 (threaded IRQs at FIFO 50 on RT)
    echo "realtime: $(cat /sys/kernel/realtime 2>/dev/null || echo yok)"
    grep -E '^PRETTY_NAME=' /etc/os-release 2>/dev/null || true
    echo "python: $($PY --version 2>&1)"
    echo "edgeai paketi: $(dpkg-query -W -f='${Package} ${Version}' t3-gem-o1-edgeai 2>/dev/null || echo yok)"
    echo "root: $([ "$(id -u)" -eq 0 ] && echo evet || echo HAYIR)"
    echo "spidev0.3: $([ -e /dev/spidev0.3 ] && echo var || echo YOK)"
    echo "git: ${TINY_AERO_GIT_SHA:-$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo bilinmiyor)}"
    echo "kip: $([ "$DRY" -eq 1 ] && echo 'KURU ÇALIŞTIRMA - SİMÜLASYON VERİSİ (simüle IMU, CPU)' || echo 'kart, gerçek sensör')"
    echo "çekirdek: $NCPU; çıkarım çekirdeği: $INFER; yük: $NLOAD süreç, çekirdek $LOADCPUS; RT önceliği: $PRIO"
    echo "hücre süresi: $CELL_S s; arka uçlar: $BACKENDS; okuma kipi: fifo; tahmini toplam: ~$EXPECT_MIN dk"
    echo "sched_rt_runtime_us: $(cat /proc/sys/kernel/sched_rt_runtime_us 2>/dev/null || echo okunamadı)"
    echo "frekans yöneticisi: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo okunamadı)"
    $PY -c "import onnxruntime as o; print('onnxruntime', o.__version__, o.get_available_providers())" 2>&1
} > "$OUT/ortam.txt" 2>&1
cat "$OUT/ortam.txt"
if [ "$DRY" -eq 0 ] && { [ ! -e /dev/spidev0.3 ] || [ "$(id -u)" -ne 0 ]; }; then
    echo "HATA: /dev/spidev0.3 yok ya da root değil (sudo ile çalıştırın); ölçüm başlatılmadı" | tee -a "$OUT/ortam.txt" >&2
    exit 3
fi
$PY - "$OUT/matris.json" "$NCPU" "$INFER" "$NLOAD" "$CELL_S" "$PRIO" "$DRY" "$BACKENDS" <<'PYEOF'
import json, sys
out, n, c, nl, s, prio, dry, backends = sys.argv[1:9]
json.dump({"cekirdek_sayisi": int(n), "cikarim_cekirdegi": int(c), "yuk_cekirdekleri": list(range(int(nl))),
           "yuk_surec": int(nl), "sure_s": float(s), "rt_oncelik": int(prio), "okuma_kipi": "fifo", "adim": 32,
           "kuru_calistirma": dry == "1", "arka_uclar": backends.split()}, open(out, "w"), indent=1)
PYEOF
echo "== tahmini süre: ~$EXPECT_MIN dk ($NB arka uç × 4 hücre × ($CELL_S s + açılış))"

declare -a STEPS=()
T0=$(date +%s)
run_cell() {  # run_cell <yük> <arka uç> <kip>
    local ld="$1" be="$2" mode="$3" cell="$1_$2_$3" rc extra=() to=""
    echo "== $(date +%H:%M:%S) hücre $cell ($CELL_S s)"
    if [ "$mode" = rt ]; then extra=(--cpu-affinity "$INFER" --rt-priority "$PRIO"); fi
    if [ "$ld" = yuk ]; then
        rm -f "$LOADPIDFILE"
        $PY "$HERE/scripts/cpu_load.py" --procs "$NLOAD" --cpus "$LOADCPUS" --seconds $((CELL_S + 120)) \
            --pidfile "$LOADPIDFILE" --out "$OUT/${cell}_yuk.json" > /dev/null 2> "$OUT/${cell}_yuk_konsol.txt" &
        LOADPID=$!
        for _ in $(seq 1 100); do [ -s "$LOADPIDFILE" ] && break; sleep 0.1; done
        if [ ! -s "$LOADPIDFILE" ]; then
            echo "   yük üreteci başlamadı"; stop_load; STEPS+=("| $cell | HATA (yük başlamadı) |"); return 1
        fi
        sleep 2   # let the load settle
    fi
    command -v timeout >/dev/null 2>&1 && to="timeout -k 10 $((CELL_S + 120))"
    $to $PY -m tiny_aero live --backend "$be" --imu-read-mode fifo --seconds "$CELL_S" --quiet --latency-stats \
        --resource-interval 5 ${extra[@]+"${extra[@]}"} --log "$OUT/$cell.jsonl" > "$OUT/${cell}_konsol.txt" 2>&1 \
        < /dev/null &
    LIVEPID=$!
    wait "$LIVEPID"
    rc=$?
    LIVEPID=""
    stop_load
    grep -E 'WARNING|ERROR|HATA' "$OUT/${cell}_konsol.txt" | head -3 | sed 's/^/   /'
    if [ "$rc" -eq 0 ]; then STEPS+=("| $cell | tamam |"); else STEPS+=("| $cell | HATA (kod $rc) |"); fi
    return "$rc"
}

for be in $BACKENDS; do
    for ld in bosta yuk; do
        for mode in varsayilan rt; do
            run_cell "$ld" "$be" "$mode"
        done
    done
done

echo "== $(date +%H:%M:%S) karar (ADR-0031 R1-R4)"
SCORE_ARGS=()
[ "$DRY" -eq 1 ] && SCORE_ARGS=(--allow-sim)
$PY "$HERE/scripts/rt_load_score.py" "$OUT" ${SCORE_ARGS[@]+"${SCORE_ARGS[@]}"} | tee "$OUT/karar.txt"
SRC=${PIPESTATUS[0]}
{
    echo
    echo "Süre: $(( ($(date +%s) - T0) / 60 )) dk."
    echo
    echo "| Hücre | Koşu |"
    echo "|---|---|"
    printf '%s\n' "${STEPS[@]}"
} >> "$OUT/OZET.md"
for f in "$OUT"/*.jsonl; do [ -f "$f" ] && gzip -f "$f"; done
PKG="$(dirname "$OUT")/$(basename "$OUT")_${PREFIX}_$DAY.tar.gz"
tar -czf "$PKG" -C "$(dirname "$OUT")" "$(basename "$OUT")"
if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
    chown -R "$SUDO_USER" "$OUT" "$PKG" 2>/dev/null || true
fi
echo
cat "$OUT/OZET.md"
echo "çıktılar: $OUT"
echo "paket   : $PKG ($(du -h "$PKG" | cut -f1)); bilgisayara: scp <kart>:$PKG ."
if [ "$B64" -eq 1 ]; then echo "---- base64 başı ----"; base64 "$PKG"; echo "---- base64 sonu ----"; fi
exit "$SRC"
