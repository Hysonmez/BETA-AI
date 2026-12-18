#!/usr/bin/env bash
# Bekleyen kart denetimlerini TEK komutla sırayla çalıştırır (biri kalsa da devam eder). Varsayılan üç adım
# (sensor_fault, consistency, rt_load): tahmini ~35 dk, en çok ~45 dk.
#
# ADR-0027 (chain_v2) 2026-12-16'da kartta koşuldu ve geçmedi; tek deneme kuralı gereği YENİDEN KOŞULMAZ. Bu yüzden
# chain_v2 varsayılan olarak atlanır; --include-chain-v2 yalnızca --dry-run ile kabul edilir, kart koşusunda reddedilir.
#
# RANDEVU: ~35-45 dk + remote_session.sh --setup (~5 dk, olası reboot) + randevu sonundaki 5 dk sıfırlama payı;
# 1 saatlik randevuya ancak dar payla sığar, mümkünse 2 saatlik randevu. Seçilen adımların toplam tahmini 50 dk'yı
# aşarsa kart koşusu --randevu-2saat ister (varsayılan üç adım için gerekmez; bayrak zararsızdır).
#
#   sudo bash scripts/remote_session.sh --setup           # önce, her randevuda (Edge AI paketi; gerekirse reboot)
#   sudo bash scripts/board_pending.sh --randevu-2saat    # üç adım, ön planda; kart masada HAREKETSİZ durmalı
#   sudo bash scripts/board_pending.sh --randevu-2saat --detach   # arka planda (ssh kopsa da sürer);
#                                                         # günlük: /tmp/tiny-aero-pending.log
#   bash scripts/board_pending.sh --dry-run               # kart olmadan: her betiğin kendi --dry-run'ı; SİMÜLASYON
#   ... --skip-sensor-fault --skip-consistency --skip-rt-load   # adım atla (--skip-chain-v2 kabul edilir, etkisiz)
#   bash scripts/board_pending.sh --dry-run --include-chain-v2  # yalnızca kuru: chain_v2 adımını da çalıştır
#
# ADR-0034 (FIFO varsayılan okuma kipi) kart kabul protokolü bu betiğin adımı değildir; ayrı komut:
# sudo bash scripts/board_fifo_default_check.sh (~42 dk; 2026-12-18'de koşuldu: KALDI). Buradaki adımlar CLI'nin
# varsayılan okuma kipiyle okur: poll (ADR-0034 KALDI, varsayılan geri alındı), adım kendi kipini seçmedikçe.
#
# Durdurma: ön planda Ctrl-C; --detach ile `sudo kill $(cat /tmp/tiny-aero-pending.pid)`. Sinyal o an çalışan adımın
# süreç grubuna (adım betiği, canlı koşu, yük üreteci) TERM olarak iletilir, adımın kendi temizliği (yükü durdurma)
# biter, sonra bitiş işareti "durum: kesildi" ile yazılır. Kalan adımlar çalışmaz.
#
# Adımlar (sırayla; her birinin kendi çıktı klasörü, karar.json/OZET.md'si vardır):
#   1. chain_v2      scripts/board_chain_v2_check.sh       ADR-0027, ~29 dk (en çok 45); varsayılan atlanır
#   2. sensor_fault  scripts/board_sensor_fault_check.sh   ADR-0029, ~8 dk (en çok 15)
#   3. consistency   scripts/board_consistency_check.sh    ADR-0030, ~9 dk (en çok 10)
#   4. rt_load       scripts/board_rt_load_check.sh        ADR-0031, ~18 dk (en çok ~20)
#
# Durum dosyaları (Mac tarafı scripts/wait_board_done.sh bunları ssh ile okur):
#   /tmp/tiny-aero-pending.pid    çalışırken bu betiğin PID'i (bitince silinir)
#   /tmp/tiny-aero-pending.done   bitince (kesilse de): adım başına çıkış kodu, hata sayısı, birleşik özet yolu
# Ortam değişkenleri: TINY_AERO_PENDING_PIDFILE / _DONE / _LOG yolları değiştirir; TINY_AERO_BOARD_OUT tarih
# klasörünün yerine geçer. Birleşik özet: benchmarks/o1_<tarih>/bekleyen/OZET.md (kuru: dryrun_<tarih>).
#
# Kart kuralları: /boot'a ve imaja dokunulmaz, sistem ayarı değişmez, paket kurulmaz. Bu betik yalnızca çıktı
# klasörüne ve yukarıdaki /tmp dosyalarına yazar; alt betikler kendi kurallarına uyar.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="$HERE/scripts/$(basename "${BASH_SOURCE[0]}")"
SD="${TINY_AERO_PENDING_SCRIPT_DIR:-$HERE/scripts}"
PIDFILE="${TINY_AERO_PENDING_PIDFILE:-/tmp/tiny-aero-pending.pid}"
DONE="${TINY_AERO_PENDING_DONE:-/tmp/tiny-aero-pending.done}"
LOG="${TINY_AERO_PENDING_LOG:-/tmp/tiny-aero-pending.log}"
cd "$HERE"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SELF"; }

DRY=0; DETACH=0; LONG_SLOT=0; INCLUDE_CHAIN_V2=0
SKIP_chain_v2=1; SKIP_sensor_fault=0; SKIP_consistency=0; SKIP_rt_load=0
ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1; ARGS+=("$1") ;;
        --detach) DETACH=1 ;;
        --randevu-2saat) LONG_SLOT=1; ARGS+=("$1") ;;
        --skip-chain-v2) SKIP_chain_v2=1; INCLUDE_CHAIN_V2=0; ARGS+=("$1") ;;
        --include-chain-v2) SKIP_chain_v2=0; INCLUDE_CHAIN_V2=1; ARGS+=("$1") ;;
        --skip-sensor-fault) SKIP_sensor_fault=1; ARGS+=("$1") ;;
        --skip-consistency) SKIP_consistency=1; ARGS+=("$1") ;;
        --skip-rt-load) SKIP_rt_load=1; ARGS+=("$1") ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
    shift
done

if [ "$INCLUDE_CHAIN_V2" -eq 1 ] && [ "$DRY" -eq 0 ]; then
    echo "HATA: ADR-0027 kart denetimi 2026-12-16'da koşuldu ve geçmedi; tek deneme kuralı gereği yeniden koşulmaz." >&2
    echo "  Yeni bir deneme yeni bir ön kayıt ister. --include-chain-v2 yalnızca --dry-run ile kabul edilir." >&2
    exit 2
fi

NAMES=(chain_v2 sensor_fault consistency rt_load)
SCRIPTS=(board_chain_v2_check.sh board_sensor_fault_check.sh board_consistency_check.sh board_rt_load_check.sh)
ADRS=(ADR-0027 ADR-0029 ADR-0030 ADR-0031)
EST_MIN=(29 8 9 18)   # typical minutes per step (header); the slot check uses these
PLAN_MIN=0
for i in "${!NAMES[@]}"; do
    skip_var="SKIP_${NAMES[$i]}"
    [ "${!skip_var}" -eq 1 ] || PLAN_MIN=$((PLAN_MIN + EST_MIN[i]))
done
SLOT_LIMIT_MIN=50   # 1 h slot - setup (~5 min) - reset reserve (5 min)
if [ "$DRY" -eq 0 ] && [ "$PLAN_MIN" -gt "$SLOT_LIMIT_MIN" ] && [ "$LONG_SLOT" -eq 0 ]; then
    echo "HATA: seçilen adımlar ~$PLAN_MIN dk sürer (en çok ~90); 1 saatlik randevuya sığmaz." >&2
    echo "  En az 2 saatlik randevuda: aynı komuta --randevu-2saat ekleyin" >&2
    echo "  1 saatlik randevuda yalnızca: sudo bash scripts/board_rt_load_check.sh (~20 dk)" >&2
    exit 2
fi

running() {  # a previous run still alive?
    local p
    [ -s "$PIDFILE" ] || return 1
    p="$(head -1 "$PIDFILE")"
    [ -n "$p" ] && ps -p "$p" > /dev/null 2>&1
}
if running; then
    echo "HATA: bekleyen denetimler zaten çalışıyor (PID $(head -1 "$PIDFILE"), $PIDFILE)" >&2
    exit 4
fi

if [ "$DETACH" -eq 1 ]; then
    rm -f "$DONE"
    if command -v setsid > /dev/null 2>&1; then
        nohup setsid bash "$SELF" ${ARGS[@]+"${ARGS[@]}"} > "$LOG" 2>&1 < /dev/null &
    else
        nohup bash "$SELF" ${ARGS[@]+"${ARGS[@]}"} > "$LOG" 2>&1 < /dev/null &
    fi
    echo "arka planda başladı (PID $!); günlük: $LOG; bitiş işareti: $DONE"
    echo "Mac'ten bekleme: bash scripts/wait_board_done.sh <kart>"
    exit 0
fi

DAY="$(date +%Y-%m-%d)"
PREFIX=o1; [ "$DRY" -eq 1 ] && PREFIX=dryrun
OUT="${TINY_AERO_BOARD_OUT:-$HERE/benchmarks/${PREFIX}_$DAY}/bekleyen"
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then   # never mix files of two sessions
    n=2; while [ -e "${OUT}_$n" ]; do n=$((n + 1)); done; OUT="${OUT}_$n"
fi
mkdir -p "$OUT"

rm -f "$DONE"
echo "$$" > "$PIDFILE"
RC=(calismadi calismadi calismadi calismadi); DUR=("" "" "" ""); OUTDIR=("" "" "" "")   # indexed like NAMES (bash 3 ok)
STATE=kesildi
T0=$(date +%s)

finish() {
    local i nfail=0 tmp
    for i in "${!NAMES[@]}"; do
        case "${RC[$i]}" in 0|atlandi) ;; *) nfail=$((nfail + 1)) ;; esac
    done
    {
        echo "# Bekleyen kart denetimleri ($DAY)"
        echo
        if [ "$DRY" -eq 1 ]; then echo "**KURU ÇALIŞTIRMA: simüle IMU; bu klasörler O1 ölçümü DEĞİLDİR.**"
        else echo "T3 Gemstone O1 üzerinde \`scripts/board_pending.sh\` ile sırayla çalıştırıldı."; fi
        echo
        echo "Durum: $STATE. Toplam süre: $(( ($(date +%s) - T0) / 60 )) dk. Kalan/çalışmayan adım: $nfail."
        echo
        echo "| Adım | ADR | Çıkış kodu | Süre (dk) | Çıktı |"
        echo "|---|---|---|---|---|"
        for i in "${!NAMES[@]}"; do
            echo "| ${NAMES[$i]} | ${ADRS[$i]} | ${RC[$i]} | ${DUR[$i]} | ${OUTDIR[$i]} |"
        done
        for i in "${!NAMES[@]}"; do
            if [ -n "${OUTDIR[$i]}" ] && [ -f "${OUTDIR[$i]}/OZET.md" ]; then
                echo
                echo "---"
                echo
                sed 's/^#/##/' "${OUTDIR[$i]}/OZET.md"
            fi
        done
    } > "$OUT/OZET.md"
    tmp="$DONE.tmp.$$"
    {
        echo "bitti: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "durum: $STATE"
        for i in "${!NAMES[@]}"; do echo "${NAMES[$i]}=${RC[$i]}"; done
        echo "hata_sayisi=$nfail"
        echo "ozet: $OUT/OZET.md"
    } > "$tmp" && mv -f "$tmp" "$DONE"
    rm -f "$PIDFILE"   # after the marker: a poller never sees "no pid, no marker" for a finished run
    if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
        chown -R "$SUDO_USER" "$OUT" 2>/dev/null || true
    fi
    echo
    head -20 "$OUT/OZET.md"
    echo "birleşik özet: $OUT/OZET.md; bitiş işareti: $DONE"
}
CHILD=""; TEEPID=""; FIFO=""
stop_step() {  # forward the signal to the running step's process group, let its own cleanup finish, then stop
    if [ -n "$CHILD" ]; then
        kill -TERM -- "-$CHILD" 2>/dev/null || kill -TERM "$CHILD" 2>/dev/null || true
        wait "$CHILD" 2>/dev/null || true
    fi
    [ -n "$TEEPID" ] && wait "$TEEPID" 2>/dev/null
    [ -n "$FIFO" ] && rm -f "$FIFO"
    exit 130
}
trap finish EXIT
trap stop_step INT TERM HUP

echo "== bekleyen kart denetimleri (tahmini ~$PLAN_MIN dk; kart HAREKETSİZ kalmalı)"
for i in "${!NAMES[@]}"; do
    nm="${NAMES[$i]}"; sc="${SCRIPTS[$i]}"
    skip_var="SKIP_$nm"
    if [ "${!skip_var}" -eq 1 ]; then RC[$i]=atlandi; echo "== $nm atlandı"; continue; fi
    echo "== $(date +%H:%M:%S) $nm ($sc, ${ADRS[$i]})"
    t=$(date +%s)
    flags=(); [ "$DRY" -eq 1 ] && flags=(--dry-run)
    # The step runs in the background (own process group via set -m) and the script waits on it, so a signal is
    # handled at once (a trap would otherwise wait for a foreground pipeline, up to 45 min) and reaches the whole
    # step: its script, the live run and the load generator. Its output goes through a FIFO to tee (console + file).
    FIFO="$(mktemp -u "${TMPDIR:-/tmp}/tiny-aero-pending-fifo.XXXXXX")"
    mkfifo "$FIFO"
    tee "$OUT/${nm}_konsol.txt" < "$FIFO" &
    TEEPID=$!
    set -m
    bash "$SD/$sc" ${flags[@]+"${flags[@]}"} > "$FIFO" 2>&1 < /dev/null &
    CHILD=$!
    set +m
    wait "$CHILD"
    RC[$i]=$?
    CHILD=""
    wait "$TEEPID"
    TEEPID=""
    rm -f "$FIFO"; FIFO=""
    DUR[$i]=$(( ($(date +%s) - t + 30) / 60 ))
    d="$(sed -n -E 's/^çıktı(lar)?[[:space:]]*: *//p' "$OUT/${nm}_konsol.txt" | tail -1)"
    [ -n "$d" ] && OUTDIR[$i]="$d"
    echo "== $nm bitti: çıkış kodu ${RC[$i]}"
done
STATE=tamam
