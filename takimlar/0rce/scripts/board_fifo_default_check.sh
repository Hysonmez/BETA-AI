#!/usr/bin/env bash
# ADR-0034 kart kabul protokolü: donanım FIFO'su varsayılan IMU okuma kipi. Tek O1 randevusu için, tahmini ~42 dk
# (A ~8 dk + B ~33 dk + puanlama); remote_session.sh --setup (~5 dk) ve 5 dk sıfırlama payıyla ~52 dk: 1 saatlik
# randevuya dar payla, 2 saatlik randevuya rahat sığar.
#
#   sudo bash scripts/remote_session.sh --setup              # önce, her randevuda
#   sudo bash scripts/board_fifo_default_check.sh            # kart masada HAREKETSİZ durmalı; ön planda
#   sudo bash scripts/board_fifo_default_check.sh --detach   # arka planda (ssh kopsa da sürer);
#                                                            # günlük: /tmp/tiny-aero-fifo-default.log
#   bash scripts/board_fifo_default_check.sh --plan          # yalnızca adımları ve süre tahminini yaz, çalıştırma
#   bash scripts/board_fifo_default_check.sh --dry-run       # kart olmadan: simüle IMU + CPU; kart sonucu DEĞİLDİR
#   bash scripts/board_fifo_default_check.sh --dry-run --rest-s 60 --skip-sensor-fault   # kısa prova (yalnızca kuru)
#
# SONUÇ (2026-12-18, gerçek O1): KALDI (A KALDI: ADR-0029 K3 "sonra" fazında 1 tampon sıfırlaması, 0 geçersiz
# pencere; B GEÇTİ). Varsayılan okuma kipi ön kayıt gereği poll'a geri alındı (benchmarks/o1_2026-12-18/). Betik kayıt
# için değiştirilmeden tutulur; şimdi koşulursa CLI varsayılanı poll olduğundan ortam denetimi ("varsayılan okuma
# kipi: fifo") geçmez ve koşu başlatılmaz.
#
# Ön kayıt: docs/adr/0034-fifo-default-read-mode.md (kural değiştirilmez). Okuma kipi ile ilgili hiçbir ortam
# değişkeni geçirilmez ve --imu-read-mode verilmez: VARSAYILAN yol (fifo) ölçülür; kullanılan kip her günlüğün
# identity kaydına yazılır ve puanlayıcı bunu denetler.
#
# Adımlar:
#   1. ortam                                          -> ortam.txt (root, /dev/spidev0.3, git, varsayılan okuma kipi)
#   2. A: ADR-0029 sensör arızası kapısı, FIFO ile YENİ koşu (scripts/board_sensor_fault_check.sh aynen; K1-K4
#      değişmeden; enjekte arızalar SİMÜLASYON VERİSİDİR)  -> sensor_ariza/ (~8 dk)
#   3. B1: learn 60 s --ignore-idle-gate (kart hareketsiz) -> dinlenme/taban.json, dinlenme/learn.txt (~2 dk)
#   4. B2: live --baseline, 1800 s, uyarım yok         -> dinlenme/izle.jsonl.gz, dinlenme/izle_konsol.txt (~31 dk)
#   5. karar: scripts/fifo_default_score.py            -> karar.json, OZET.md (GEÇTİ / KALDI / EKSİK)
#
# Kart kuralları: /boot'a ve imaja dokunulmaz, sistem ayarı değişmez, paket kurulmaz. Yazılan dosyalar yalnızca
# çıktı klasörü (repo içinde), alt betiğin /tmp uyarım kontrol dosyası ve --detach'te /tmp günlük/PID dosyalarıdır.
# Çıktı: benchmarks/o1_<tarih>/fifo_varsayilan/ (kuru: benchmarks/dryrun_<tarih>/fifo_varsayilan/;
# $TINY_AERO_BOARD_OUT tarih klasörünün yerine geçer). Klasör doluysa _2, _3, ... eki alan yeni klasör açılır.
# Durdurma: Ctrl-C (ya da --detach'te `sudo kill $(cat /tmp/tiny-aero-fifo-default.pid)`); çalışan canlı koşu durdurulur.
# Çıkış kodu: puanlayıcınınki (0 GEÇTİ, 1 KALDI, 3 EKSİK, 2 puanlanamadı); ortam geçmezse 1; hatalı argüman 2.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SELF="$HERE/scripts/$(basename "${BASH_SOURCE[0]}")"
cd "$HERE"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SELF"; }

PREREG_REST_S=1800
PREREG_LEARN_S=60
DRY=0; PLAN=0; DETACH=0; SKIP_SF=0; REST_S=""
ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1; ARGS+=("$1") ;;
        --plan) PLAN=1 ;;
        --detach) DETACH=1 ;;
        --skip-sensor-fault) SKIP_SF=1; ARGS+=("$1") ;;
        --rest-s) shift; REST_S="${1:-}"; ARGS+=(--rest-s "$REST_S")
                  [[ "$REST_S" =~ ^[0-9]+$ ]] && [ "$REST_S" -gt 0 ] || { echo "HATA: --rest-s pozitif tamsayı ister" >&2; exit 2; } ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
    shift
done
if [ "$DRY" -eq 0 ] && { [ -n "$REST_S" ] || [ "$SKIP_SF" -eq 1 ]; }; then
    echo "HATA: --rest-s ve --skip-sensor-fault yalnızca --dry-run ile; kart koşusu ön kayıtlı protokolü aynen koşar" >&2
    echo "  (A + 60 s öğrenme + ${PREREG_REST_S} s izleme; docs/adr/0034-fifo-default-read-mode.md)." >&2
    exit 2
fi
REST_S="${REST_S:-$PREREG_REST_S}"
LEARN_S=$PREREG_LEARN_S
[ "$DRY" -eq 1 ] && [ "$REST_S" -lt "$PREREG_REST_S" ] && LEARN_S=20   # short rehearsal: short learning too
EST_A=8; EST_LEARN=2; EST_REST=$(( (REST_S + 59) / 60 + 1 ))
[ "$SKIP_SF" -eq 1 ] && EST_A=0
EST_TOTAL=$((EST_A + EST_LEARN + EST_REST + 1))

plan() {
    echo "ADR-0034 kart kabul protokolü ($([ "$DRY" -eq 1 ] && echo 'KURU ÇALIŞTIRMA, simüle IMU' || echo 'kart'))"
    echo "  1. ortam"
    if [ "$SKIP_SF" -eq 1 ]; then echo "  2. A: atlandı (--skip-sensor-fault, yalnızca kuru; A EKSİK sayılır)"
    else echo "  2. A: ADR-0029 sensör arızası kapısı, FIFO ile yeni koşu (K1-K4 değişmeden)   ~${EST_A} dk"; fi
    echo "  3. B1: learn ${LEARN_S} s --ignore-idle-gate                                    ~${EST_LEARN} dk"
    echo "  4. B2: live --baseline ${REST_S} s (uyarım yok)                                ~${EST_REST} dk"
    echo "  5. karar: scripts/fifo_default_score.py (D1 hata yok, D2 geçersiz <= %0,5, D3 anomali 0)"
    echo "  toplam tahmini ~${EST_TOTAL} dk; + kurulum ~5 dk + sıfırlama payı 5 dk = ~$((EST_TOTAL + 10)) dk"
}
if [ "$PLAN" -eq 1 ]; then plan; exit 0; fi

LOGF="${TINY_AERO_FIFO_DEFAULT_LOG:-/tmp/tiny-aero-fifo-default.log}"
PIDFILE="${TINY_AERO_FIFO_DEFAULT_PIDFILE:-/tmp/tiny-aero-fifo-default.pid}"
if [ "$DETACH" -eq 1 ]; then
    if command -v setsid > /dev/null 2>&1; then
        nohup setsid bash "$SELF" ${ARGS[@]+"${ARGS[@]}"} > "$LOGF" 2>&1 < /dev/null &
    else
        nohup bash "$SELF" ${ARGS[@]+"${ARGS[@]}"} > "$LOGF" 2>&1 < /dev/null &
    fi
    echo "$!" > "$PIDFILE"
    echo "arka planda başladı (PID $!); günlük: $LOGF; tahmini ~${EST_TOTAL} dk"
    exit 0
fi

DAY="$(date +%Y-%m-%d)"
PREFIX=o1
BE="${TINY_AERO_BACKEND:-tidl}"
if [ "$DRY" -eq 1 ]; then
    export TINY_AERO_DRY_RUN=1
    PREFIX=dryrun; BE=cpu
fi
BASE="${TINY_AERO_BOARD_OUT:-$HERE/benchmarks/${PREFIX}_$DAY}"
OUT="$BASE/fifo_varsayilan"
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then   # never mix files of two sessions
    n=2; while [ -e "${OUT}_$n" ]; do n=$((n + 1)); done; OUT="${OUT}_$n"
fi
mkdir -p "$OUT/dinlenme"

if [ -f /opt/t3-edgeai-env ] && [ "$DRY" -eq 0 ]; then
    set +u
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env
    set -u
fi
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
# the DEFAULT live path is measured: nothing about the read mode / chain / alarm rule is inherited from the shell
unset TINY_AERO_SENSOR_CHAIN TINY_AERO_IMU_READ_MODE TINY_AERO_CHAIN_IMPL TINY_AERO_FIFO_DRAIN_SAMPLES \
      TINY_AERO_SWITCH_INTERVAL_MS TINY_AERO_ALARM_MODE TINY_AERO_DEVICE_ALARM

BG=()
cleanup() {
    local p
    for p in ${BG[@]+"${BG[@]}"}; do
        pkill -TERM -P "$p" 2>/dev/null || true
        kill -TERM "$p" 2>/dev/null || true
    done
    [ -f "$PIDFILE" ] && [ "$(head -1 "$PIDFILE" 2>/dev/null)" = "$$" ] && rm -f "$PIDFILE"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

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
        echo "varsayılan okuma kipi: $(python3 -c 'from tiny_aero.cli import DEFAULT_IMU_READ_MODE as m; print(m)' 2>&1)"
        echo "protokol: A $([ "$SKIP_SF" -eq 1 ] && echo atlandı || echo ADR-0029); B öğrenme ${LEARN_S} s + izleme ${REST_S} s"
        python3 -c "import onnxruntime as o; print('onnxruntime', o.__version__, o.get_available_providers())"
    } > "$OUT/ortam.txt" 2>&1
    cat "$OUT/ortam.txt"
    grep -q '^varsayılan okuma kipi: fifo$' "$OUT/ortam.txt" || { echo "HATA: CLI varsayılan okuma kipi fifo değil"; return 1; }
    [ "$DRY" -eq 1 ] || { [ -e /dev/spidev0.3 ] && [ "$(id -u)" -eq 0 ]; }
}

part_a() {  # the unchanged ADR-0029 board script, default read mode, into $OUT/sensor_ariza
    local flags=() rc
    [ "$DRY" -eq 1 ] && flags=(--dry-run)
    TINY_AERO_BOARD_OUT="$OUT" TINY_AERO_BACKEND="$BE" bash "$HERE/scripts/board_sensor_fault_check.sh" \
        ${flags[@]+"${flags[@]}"} > "$OUT/sensor_ariza_konsol.txt" 2>&1 &
    BG+=("$!")
    wait "$!"; rc=$?
    grep -E '^(ADR-0029|   K|   kaynak)' "$OUT/sensor_ariza_konsol.txt" || tail -5 "$OUT/sensor_ariza_konsol.txt"
    [ -f "$OUT/sensor_ariza/karar.json" ]   # KALDI (exit 1) is a result, not a step error; scored in step 5
    [ $rc -le 1 ]
}

learn() {
    python3 -m tiny_aero learn --backend "$BE" --seconds "$LEARN_S" --ignore-idle-gate \
        --out "$OUT/dinlenme/taban.json" --note "ADR-0034 rest, board still" > "$OUT/dinlenme/learn.txt" 2>&1 &
    BG+=("$!")
    wait "$!" || { tail -5 "$OUT/dinlenme/learn.txt"; return 1; }
    grep -E '^\{"saved"' "$OUT/dinlenme/learn.txt" | tail -1
    [ -f "$OUT/dinlenme/taban.json" ]
}

monitor() {
    [ -f "$OUT/dinlenme/taban.json" ] || { echo "   taban yok: izleme başlatılmadı (B EKSİK)"; return 1; }
    echo "   ${REST_S} s izleme başladı; bitiş ~$(date -d "+$((REST_S + 60)) seconds" +%H:%M 2>/dev/null || echo '?')"
    python3 -m tiny_aero live --backend "$BE" --baseline "$OUT/dinlenme/taban.json" --seconds "$REST_S" --quiet \
        --log "$OUT/dinlenme/izle.jsonl" > "$OUT/dinlenme/izle_konsol.txt" 2>&1 &
    BG+=("$!")
    wait "$!" || { tail -5 "$OUT/dinlenme/izle_konsol.txt"; return 1; }
    grep -E '^\{' "$OUT/dinlenme/izle_konsol.txt" | tail -1
}

SCORE_RC=2
verdict() {
    local sim=()
    [ "$DRY" -eq 1 ] && sim=(--allow-sim --rest-s "$REST_S")
    for f in "$OUT"/dinlenme/*.jsonl; do [ -f "$f" ] && gzip -f "$f"; done
    rm -f "$OUT/karar.json"
    python3 "$HERE/scripts/fifo_default_score.py" "$OUT" ${sim[@]+"${sim[@]}"}
    SCORE_RC=$?
    # a verdict code counts only if karar.json was written and says the same verdict: a scorer crash or a
    # foreign exit code is "puanlanamadı" (2), never a protocol KALDI (1)
    case "$SCORE_RC" in
        0|1|3)
            if ! python3 - "$OUT/karar.json" "$SCORE_RC" <<'PY'
import json, sys
k = json.load(open(sys.argv[1], encoding="utf-8"))
want = {"0": "GEÇTİ", "1": "KALDI", "3": "EKSİK"}[sys.argv[2]]
sys.exit(0 if isinstance(k, dict) and k.get("karar") == want else 1)
PY
            then
                echo "HATA: puanlayıcı kod $SCORE_RC döndü ama karar.json yok ya da kararla uyuşmuyor; puanlanamadı (2)"
                SCORE_RC=2
            fi ;;
        *) SCORE_RC=2 ;;
    esac
    [ "$SCORE_RC" -ne 2 ]
}

T0=$(date +%s)
plan
step "ortam" ortam
if [ "${STEPS[${#STEPS[@]}-1]}" != "| ortam | tamam |" ]; then
    echo "ortam denetimi geçmedi (root, /dev/spidev0.3 ve CLI varsayılanı fifo gerekli); koşu başlatılmadı." >&2
    exit 1
fi
if [ "$SKIP_SF" -eq 1 ]; then STEPS+=("| A: ADR-0029 FIFO ile yeni koşu | atlandı (kuru prova) |")
else step "A: ADR-0029 FIFO ile yeni koşu (SİMÜLASYON VERİSİ enjeksiyonu)" part_a; fi
step "B1: öğrenme (${LEARN_S} s)" learn
step "B2: dinlenme izleme (${REST_S} s)" monitor
step "karar (ADR-0034)" verdict
DUR_MIN=$(( ($(date +%s) - T0 + 30) / 60 ))

{
    echo
    echo "## Adımlar"
    echo
    if [ "$DRY" -eq 1 ]; then echo "**KURU ÇALIŞTIRMA: simüle IMU ve CPU; bu klasör O1 ölçümü DEĞİLDİR.**"
    else echo "T3 Gemstone O1 üzerinde \`scripts/board_fifo_default_check.sh\` ile üretildi (kart hareketsiz)."; fi
    echo
    echo "Toplam süre: $DUR_MIN dk (tahmin ~$EST_TOTAL dk). Ortam: ortam.txt."
    echo
    echo "| Adım | Durum |"
    echo "|---|---|"
    printf '%s\n' "${STEPS[@]}"
} >> "$OUT/OZET.md"
PKG="$(dirname "$OUT")/$(basename "$OUT")_${PREFIX}_$DAY.tar.gz"
tar -czf "$PKG" -C "$(dirname "$OUT")" "$(basename "$OUT")"
if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
    chown -R "$SUDO_USER" "$OUT" "$PKG" 2>/dev/null || true
fi
echo
cat "$OUT/OZET.md"
echo "toplam süre: $DUR_MIN dk"
echo "çıktılar: $OUT"
echo "paket   : $PKG ($(du -h "$PKG" | cut -f1)); bilgisayara: scp <kart>:$PKG ."
exit "$SCORE_RC"
