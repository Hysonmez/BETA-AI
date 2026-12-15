#!/usr/bin/env bash
# ADR-0027 kart denetimi: sensör zinciri v2 (ardupilot-1125, kaynaşık hızlı yol + 2 ioctl'lu boşaltma). Tek O1
# randevusu için, en çok 45 dk (tahmini ~29 dk, TIDL açılışları dâhil).
#
#   sudo bash scripts/remote_session.sh --setup          # önce, her randevuda (Edge AI paketi; gerekirse reboot)
#   sudo bash scripts/board_chain_v2_check.sh            # tam ölçüm; kart masada HAREKETSİZ durmalı
#   sudo bash scripts/board_chain_v2_check.sh --quick    # kısa prova (~7 dk); süreler kısa olduğu için KARAR VERMEZ
#   bash scripts/board_chain_v2_check.sh --dry-run       # kart olmadan: simüle IMU + CPU, kısa; kart sonucu DEĞİLDİR
#   ... --base64                                         # sonuç paketini ekrana da yaz (yalnızca web terminali varsa)
#
# Adımlar (ön kayıt: docs/adr/0027-sensor-chain-v2.md):
#   A. ön koşu, model yok: ardupilot-1125 v2, SPI {1, 4, 7} MHz x boşaltma {8, 12} çerçeve, her biri 40 s:
#      prerun_<spi>_<boşaltma>.json; seçim kuralı -> secim.json (board_chain_v2_check.py choose)
#   B. dinlenme, TIDL, FIFO: dlpf 600 s (CPU referansı, ADR-0023 ile aynı komut): rest_dlpf*, cpu_dlpf.json
#   C. dinlenme: ardupilot-1125 v2, seçilen ayarlar, 600 s (aday): rest_ardupilot-1125*, cpu_ardupilot-1125.json
#   D. aday ayarlarla öğren (30 s) + öz-test 8 Hz kare dalga: selftest_ardupilot-1125.jsonl / _ozet.json / _rc.txt
#   E. karar: ADR-0023 kural 2 (eşikler değişmeden) + v2/ayar denetimi -> karar.json, OZET.md, paket
# Tüm koşularda TINY_AERO_FIFO_EVENT_LOG=1: her FIFO sıfırlaması / okuma hatası konsol dosyasına bir satır yazar.
# Varsayılan zincir bu betikle DEĞİŞMEZ (ayrı commit, ADR-0023 kural 3).
#
# Kart kuralları: /boot'a ve imaja dokunulmaz, sistem ayarı değişmez, paket kurulmaz. Yazılan dosyalar yalnızca
# çıktı klasörü (repo içinde) ve /tmp'deki uyarım kontrol dosyasıdır; o dosya ve arka plan süreçleri çıkışta
# silinir/durdurulur. Çıktı: benchmarks/o1_<tarih>/zincir_v2/ (kısa prova: .../zincir_v2_prova/; kuru çalıştırma:
# benchmarks/dryrun_<tarih>/zincir_v2_prova/; $TINY_AERO_BOARD_OUT tarih klasörünün yerine geçer). Klasör doluysa
# _2, _3, ... eki alan yeni bir klasör açılır; hiçbir dosya silinmez.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SELF="$HERE/scripts/$(basename "${BASH_SOURCE[0]}")"
cd "$HERE"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SELF"; }
QUICK=0; DRY=0; B64=0
while [ $# -gt 0 ]; do
    case "$1" in
        --quick) QUICK=1 ;;
        --dry-run) DRY=1 ;;
        --base64) B64=1 ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
    shift
done
CAND=ardupilot-1125
SPIS="1000000 4000000 7000000"
DRAINS="8 12"

DAY="$(date +%Y-%m-%d)"
PREFIX=o1
BE="${TINY_AERO_BACKEND:-tidl}"
EXPECT=icm20948
if [ "$DRY" -eq 1 ]; then
    export TINY_AERO_DRY_RUN=1
    export TINY_AERO_DRY_RUN_ST_MG="${TINY_AERO_DRY_RUN_ST_MG:-400}"
    PREFIX=dryrun; BE=cpu; EXPECT="dryrun-sim:icm20948"; QUICK=1
fi
SUB=zincir_v2; [ "$QUICK" -eq 1 ] && SUB=zincir_v2_prova
OUT="${TINY_AERO_BOARD_OUT:-$HERE/benchmarks/${PREFIX}_$DAY}/$SUB"
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then   # never mix files of two sessions
    n=2; while [ -e "${OUT}_$n" ]; do n=$((n + 1)); done; OUT="${OUT}_$n"
fi
mkdir -p "$OUT"
if [ "$QUICK" -eq 1 ]; then
    PRE_S=8; REST_REF=60; REST_CAND=60; LEARN_S=15
    TIMELINE="8 off,6 square 8,6 off,6 square 8,6 off"
else
    PRE_S=40; REST_REF=600; REST_CAND=600; LEARN_S=30
    TIMELINE="15 off,10 square 8,10 off,10 square 8,15 off"
fi

if [ -f /opt/t3-edgeai-env ] && [ "$DRY" -eq 0 ]; then
    set +u
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env
    set -u
fi
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
# every step names its chain, read mode and v2 settings explicitly
unset TINY_AERO_SENSOR_CHAIN TINY_AERO_IMU_READ_MODE TINY_AERO_CHAIN_IMPL TINY_AERO_FIFO_DRAIN_SAMPLES \
      TINY_AERO_SWITCH_INTERVAL_MS
export TINY_AERO_FIFO_EVENT_LOG=1

CTL="$(mktemp "${TMPDIR:-/tmp}/tiny-aero-zincir-v2.XXXXXX")"; rm -f "$CTL"   # created by live --stimulus
BG=()
cleanup() {
    local p
    [ -w "$CTL" ] && printf 'off\n' > "$CTL" 2>/dev/null
    for p in ${BG[@]+"${BG[@]}"}; do kill "$p" 2>/dev/null || true; done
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
        echo "git: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo bilinmiyor)"
        echo "kip: $([ "$DRY" -eq 1 ] && echo 'KURU ÇALIŞTIRMA (simüle IMU, CPU)' || echo kart) / $([ "$QUICK" -eq 1 ] && echo kısa || echo tam)"
        echo "aday: $CAND v2; arka uç: $BE; ön koşu SPI {$SPIS} x boşaltma {$DRAINS}, her biri $PRE_S s"
        python3 -c "import onnxruntime as o; print('onnxruntime', o.__version__, o.get_available_providers())"
    } > "$OUT/ortam.txt" 2>&1
    cat "$OUT/ortam.txt"
    [ "$DRY" -eq 1 ] || { [ -e /dev/spidev0.3 ] && [ "$(id -u)" -eq 0 ]; }
}

prerun() {  # A: every grid point, then the pre-registered choice -> SPI, DRAIN
    local s d rc=0 line
    for s in $SPIS; do
        for d in $DRAINS; do
            echo "   ön koşu: SPI $s Hz, boşaltma $d çerçeve ($PRE_S s)"
            python3 "$HERE/scripts/board_chain_v2_check.py" prerun --spi-hz "$s" --drain "$d" --seconds "$PRE_S" \
                --out "$OUT/prerun_${s}_${d}.json" > "$OUT/prerun_${s}_${d}_konsol.txt" 2>&1 || rc=1
            grep -E '^\{|sensör' "$OUT/prerun_${s}_${d}_konsol.txt" | tail -2 | sed 's/^/   /'
        done
    done
    python3 "$HERE/scripts/board_chain_v2_check.py" choose "$OUT" > "$OUT/secim.txt" 2>&1 || return 1
    cat "$OUT/secim.txt"
    line="$(tail -1 "$OUT/secim.txt")"
    SPI="${line%% *}"; DRAIN="${line##* }"
    case "$SPI$DRAIN" in *[!0-9]*|"") return 1 ;; esac
    echo "   seçilen: SPI $SPI Hz, boşaltma $DRAIN çerçeve"
    return $rc
}

rest() {  # rest <zincir> <saniye> [env ...] -- [live seçenekleri ...]
    local c="$1" sec="$2"; shift 2
    local envs=() opts=()
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done
    [ "${1:-}" = "--" ] && shift
    opts=("$@")
    env ${envs[@]+"${envs[@]}"} python3 "$HERE/scripts/board_chain_check.py" cpu --out "$OUT/cpu_$c.json" -- \
        python3 -m tiny_aero live --backend "$BE" --imu-read-mode fifo --sensor-chain "$c" --seconds "$sec" --quiet \
        ${opts[@]+"${opts[@]}"} --log "$OUT/rest_$c.jsonl" > "$OUT/rest_${c}_konsol.txt" 2>&1 \
        || { tail -5 "$OUT/rest_${c}_konsol.txt"; return 1; }
    python3 "$HERE/scripts/live_summary.py" "$OUT/rest_$c.jsonl" "$OUT/rest_${c}_ozet.json" --expect-source "$EXPECT" \
        > /dev/null
    local rc=$?
    python3 - "$OUT/rest_${c}_ozet.json" "$OUT/cpu_$c.json" <<'PYEOF'
import json, sys
o = json.load(open(sys.argv[1])); c = json.load(open(sys.argv[2]))
print(f"   pencere {o['pencere']}  boşta {o['bosta_orani']}  hız {o['olculen_hiz_hz']}  olay {o['olay_durumlari']}  "
      f"sensör {o['sensor_stats']}  CPU %{c['cpu_percent_of_one_core']}")
PYEOF
    grep -c 'FIFO event' "$OUT/rest_${c}_konsol.txt" | sed 's/^/   FIFO olay satırı: /'
    return $rc
}

play_timeline() {  # writes the stimulus commands once the live process produces windows
    local log="$1" pid="$2" ph dur cmd
    while ! grep -q '"kind": *"window"' "$log" 2>/dev/null; do
        kill -0 "$pid" 2>/dev/null || return 1
        sleep 0.2
    done
    IFS=',' read -ra PHASES <<< "$TIMELINE"
    for ph in "${PHASES[@]}"; do
        ph="$(echo "$ph" | sed 's/^ *//; s/ *$//')"; dur="${ph%% *}"; cmd="${ph#* }"
        # shellcheck disable=SC2086
        TINY_AERO_STIMULUS_CONTROL="$CTL" bash "$HERE/scripts/stimulus.sh" $cmd > /dev/null || return 1
        echo "   $(date +%H:%M:%S) uyarım: $cmd ($dur s; öz-test, kart hareket etmez)"
        sleep "$dur"
    done
    TINY_AERO_STIMULUS_CONTROL="$CTL" bash "$HERE/scripts/stimulus.sh" off > /dev/null 2>&1 || true
}

selftest_run() {  # D: candidate v2 with the chosen settings
    local c="$CAND" bl="$OUT/baseline_$CAND.json" log="$OUT/selftest_$CAND.jsonl" total pid tl
    local V2=(TINY_AERO_CHAIN_IMPL=v2 "TINY_AERO_FIFO_DRAIN_SAMPLES=$DRAIN")
    env "${V2[@]}" python3 -m tiny_aero learn --backend "$BE" --imu-read-mode fifo --sensor-chain "$c" \
        --spi-hz "$SPI" --seconds "$LEARN_S" --ignore-idle-gate --out "$bl" \
        --note "ADR-0027 board check, board at rest" > "$OUT/learn_$c.txt" 2>&1 \
        || { tail -5 "$OUT/learn_$c.txt"; return 1; }
    total=$(echo "$TIMELINE" | tr ',' '\n' | awk '{ s += $1 } END { printf "%d", s + 5 }')
    rm -f "$CTL"
    env "${V2[@]}" python3 -m tiny_aero live --backend "$BE" --imu-read-mode fifo --sensor-chain "$c" \
        --spi-hz "$SPI" --baseline "$bl" --stimulus selftest --stimulus-control "$CTL" --seconds "$total" --quiet \
        --log "$log" > "$OUT/selftest_${c}_konsol.txt" 2>&1 &
    pid=$!; BG+=("$pid")
    play_timeline "$log" "$pid" & tl=$!; BG+=("$tl")
    wait "$pid"; local rc=$?
    kill "$tl" 2>/dev/null; wait "$tl" 2>/dev/null
    [ "$rc" -eq 0 ] || { tail -5 "$OUT/selftest_${c}_konsol.txt"; return "$rc"; }
    python3 "$HERE/scripts/rehearsal_summary.py" "$log" "$OUT/selftest_${c}_ozet.json" > /dev/null
    rc=$?
    echo "$rc" > "$OUT/selftest_${c}_rc.txt"   # the verdict needs this exit code (ADR-0023 rule 2)
    python3 - "$OUT/selftest_${c}_ozet.json" <<'PYEOF'
import json, sys
o = json.load(open(sys.argv[1]))
for s in o["segments"]:
    print(f"   {s['mode']:12s} cihaz anomalisi {s['device_anomaly_latency_s']} s sonra; bitiş (kapattıktan sonra) "
          f"{s['episode_end_after_off_s']} s")
print(f"   dinlenmede yanlış cihaz bölümü: {o['device_false_episodes_at_rest']}; sensör {o['sensor_stats']}")
PYEOF
    return $rc
}

verdict() {
    local q=(); [ "$QUICK" -eq 1 ] && q=(--quick)
    python3 "$HERE/scripts/board_chain_v2_check.py" verdict "$OUT" ${q[@]+"${q[@]}"} > "$OUT/karar.txt" 2>&1
    local rc=$?; cat "$OUT/karar.txt"
    [ "$QUICK" -eq 1 ] && { echo "   (kısa/kuru koşu: karar ADR-0027 için GEÇERSİZ, yalnızca prova)"; return 0; }
    return $rc
}

T0=$(date +%s)
SPI=""; DRAIN=""
step "ortam" ortam
step "A. ön koşu + ayar seçimi (ADR-0027)" prerun
if [ -z "$SPI" ] || [ -z "$DRAIN" ]; then
    echo "HATA: ön koşu ayar seçemedi; aday koşuları yapılmıyor"
    STEPS+=("| aday koşuları | YAPILMADI (ayar yok) |")
else
    step "B. dinlenme: dlpf ($REST_REF s, CPU referansı)" rest dlpf "$REST_REF"
    step "C. dinlenme: $CAND v2, SPI $SPI Hz, boşaltma $DRAIN ($REST_CAND s, aday)" \
        rest "$CAND" "$REST_CAND" TINY_AERO_CHAIN_IMPL=v2 "TINY_AERO_FIFO_DRAIN_SAMPLES=$DRAIN" -- --spi-hz "$SPI"
    step "D. öğren + öz-test 8 Hz: $CAND v2" selftest_run
fi
step "E. karar (ADR-0027: ADR-0023 kural 2 + v2/ayar)" verdict

{
    echo "# ADR-0027 sensör zinciri v2 kart denetimi ($DAY)"
    echo
    if [ "$DRY" -eq 1 ]; then
        echo "**KURU ÇALIŞTIRMA: simüle IMU ve CPU; bu klasör O1 ölçümü DEĞİLDİR.**"
    elif [ "$QUICK" -eq 1 ]; then
        echo "**KISA PROVA: süreler ön kayıttakinden kısa; karar ADR-0027 için geçersizdir.**"
    else
        echo "Bu klasördeki dosyalar T3 Gemstone O1 üzerinde \`scripts/board_chain_v2_check.sh\` ile üretildi (kart hareketsiz)."
    fi
    echo
    echo "Aday: \`$CAND\` v2, seçilen ayar: SPI ${SPI:-?} Hz, boşaltma ${DRAIN:-?} çerçeve (secim.json)."
    echo "Süre: $(( ($(date +%s) - T0) / 60 )) dk. Kural: docs/adr/0027-sensor-chain-v2.md."
    echo
    echo "| Adım | Durum |"
    echo "|---|---|"
    printf '%s\n' "${STEPS[@]}"
    echo
    echo "Ayrıntı: karar.json (kontroller, dinlenme ölçüleri, ön koşu seçimi, FIFO olayları). Sınıflandırıcı"
    echo "doğruluğu kartta ölçülmez (etiketli titreşim yok)."
} > "$OUT/OZET.md"
for f in "$OUT"/*.jsonl; do [ -f "$f" ] && gzip -f "$f"; done
PKG="$(dirname "$OUT")/$(basename "$OUT")_${PREFIX}_$DAY.tar.gz"
tar -czf "$PKG" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo
cat "$OUT/OZET.md"
echo "çıktılar: $OUT"
echo "paket   : $PKG ($(du -h "$PKG" | cut -f1)); bilgisayara: scp <kart>:$PKG ."
if [ "$B64" -eq 1 ]; then echo "---- base64 başı ----"; base64 "$PKG"; echo "---- base64 sonu ----"; fi
