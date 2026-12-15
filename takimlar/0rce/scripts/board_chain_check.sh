#!/usr/bin/env bash
# ADR-0023 kart denetimi: eğitim süzgecini kopyalayan sensör zinciri. Tek 1 saatlik O1 randevusu için
# (tahmini 30–40 dk, TIDL açılışları dâhil).
#
#   sudo bash scripts/remote_session.sh --setup          # önce, her randevuda (Edge AI paketi; gerekirse reboot)
#   sudo bash scripts/board_chain_check.sh               # tam ölçüm; kart masada HAREKETSİZ durmalı
#   sudo bash scripts/board_chain_check.sh --quick       # kısa prova (~9 dk); süreler kısa olduğu için KARAR VERMEZ
#                                                        # (karar.json "quick": true, "pass": false; ayrı klasör)
#   sudo bash scripts/board_chain_check.sh --skip-375    # ardupilot-375 bilgi koşusunu atla (~3,5 dk kazanır)
#   bash scripts/board_chain_check.sh --dry-run          # kart olmadan: simüle IMU + CPU, kısa; kart sonucu DEĞİLDİR
#   ... --base64                                         # sonuç paketini ekrana da yaz (yalnızca web terminali varsa)
#
# Adımlar (ön kayıt: docs/adr/0023-ardupilot-sensor-chain.md):
#   1. öz-test basamak tepkisi, 3 zincir (her biri ~12 s; model yüklenmez): step_<zincir>.json
#   2. dinlenme, TIDL, FIFO: dlpf 600 s (CPU referansı, adayla aynı süre), ardupilot-1125 600 s (aday):
#      rest_<zincir>.jsonl, rest_<zincir>_ozet.json, cpu_<zincir>.json
#   3. aday zincirle öğren (30 s) + öz-test 8 Hz kare dalga (60 s): selftest_<zincir>.jsonl / _ozet.json /
#      _rc.txt (rehearsal_summary.py çıkış kodu; kural 2 bunu ister)
#   4. ardupilot-375 dinlenme 180 s (bilgi amaçlı; öykünmede kuralı geçmedi, aday değil)
#   5. karar: board_chain_check.py verdict -> karar.json (ADR-0023 kural 2), OZET.md, paket
# Aday zincir öykünmeyle seçildi (benchmarks/dogrulama_2026-12-16/dlpf_zincir.json: yalnızca ardupilot-1125 kural 1'i
# geçti); --candidate ile değiştirilebilir. Varsayılan zincir bu betikle DEĞİŞMEZ (ayrı commit, ADR-0023 kural 3).
#
# Kart kuralları: /boot'a ve imaja dokunulmaz, sistem ayarı değişmez, paket kurulmaz. Yazılan dosyalar yalnızca
# çıktı klasörü (repo içinde) ve /tmp'deki uyarım kontrol dosyasıdır; o dosya ve arka plan süreçleri çıkışta
# silinir/durdurulur. Çıktı: benchmarks/o1_<tarih>/sensor_chain/ (kısa prova: .../sensor_chain_prova/; kuru
# çalıştırma: benchmarks/dryrun_<tarih>/sensor_chain_prova/). Klasör doluysa _2, _3, ... eki alan yeni bir klasör
# açılır: eski bir koşunun dosyaları yeni kararı etkilemez, hiçbir dosya silinmez.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SELF="$HERE/scripts/$(basename "${BASH_SOURCE[0]}")"
cd "$HERE"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SELF"; }
QUICK=0; DRY=0; B64=0; SKIP375=0; CAND=ardupilot-1125
while [ $# -gt 0 ]; do
    case "$1" in
        --quick) QUICK=1 ;;
        --dry-run) DRY=1 ;;
        --base64) B64=1 ;;
        --skip-375) SKIP375=1 ;;
        --candidate) shift; CAND="${1:-}" ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
    shift
done
case "$CAND" in ardupilot-1125|ardupilot-375) ;; *) echo "HATA: --candidate ardupilot-1125|ardupilot-375"; exit 2 ;; esac

DAY="$(date +%Y-%m-%d)"
PREFIX=o1
BE="${TINY_AERO_BACKEND:-tidl}"
EXPECT=icm20948
if [ "$DRY" -eq 1 ]; then
    export TINY_AERO_DRY_RUN=1
    export TINY_AERO_DRY_RUN_ST_MG="${TINY_AERO_DRY_RUN_ST_MG:-400}"
    PREFIX=dryrun; BE=cpu; EXPECT="dryrun-sim:icm20948"; QUICK=1
fi
SUB=sensor_chain; [ "$QUICK" -eq 1 ] && SUB=sensor_chain_prova
OUT="${TINY_AERO_BOARD_OUT:-$HERE/benchmarks/${PREFIX}_$DAY}/$SUB"
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then   # never mix files of two sessions
    n=2; while [ -e "${OUT}_$n" ]; do n=$((n + 1)); done; OUT="${OUT}_$n"
fi
mkdir -p "$OUT"
if [ "$QUICK" -eq 1 ]; then
    STEP_S=4; REST_REF=60; REST_CAND=60; REST_375=30; LEARN_S=15
    TIMELINE="8 off,6 square 8,6 off,6 square 8,6 off"
else
    # dlpf reference as long as the candidate: the CPU share includes start-up, so equal lengths weigh it equally
    STEP_S=10; REST_REF=600; REST_CAND=600; REST_375=180; LEARN_S=30
    TIMELINE="15 off,10 square 8,10 off,10 square 8,15 off"
fi

if [ -f /opt/t3-edgeai-env ] && [ "$DRY" -eq 0 ]; then
    set +u
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env
    set -u
fi
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
unset TINY_AERO_SENSOR_CHAIN TINY_AERO_IMU_READ_MODE   # every step names its chain and read mode explicitly

CTL="$(mktemp "${TMPDIR:-/tmp}/tiny-aero-zincir.XXXXXX")"; rm -f "$CTL"   # created by live --stimulus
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
        echo "aday: $CAND; arka uç: $BE"
        python3 -c "import onnxruntime as o; print('onnxruntime', o.__version__, o.get_available_providers())"
    } > "$OUT/ortam.txt" 2>&1
    cat "$OUT/ortam.txt"
    [ "$DRY" -eq 1 ] || { [ -e /dev/spidev0.3 ] && [ "$(id -u)" -eq 0 ]; }
}

step_resp() {  # step_resp <zincir>
    python3 "$HERE/scripts/board_chain_check.py" step --chain "$1" --seconds "$STEP_S" --hz 2 \
        --out "$OUT/step_$1.json" > "$OUT/step_$1.txt" 2>&1
    local rc=$?; tail -30 "$OUT/step_$1.txt"; return $rc
}

rest() {  # rest <zincir> <saniye>
    python3 "$HERE/scripts/board_chain_check.py" cpu --out "$OUT/cpu_$1.json" -- \
        python3 -m tiny_aero live --backend "$BE" --imu-read-mode fifo --sensor-chain "$1" --seconds "$2" --quiet \
        --log "$OUT/rest_$1.jsonl" > "$OUT/rest_$1_konsol.txt" 2>&1 || { tail -5 "$OUT/rest_$1_konsol.txt"; return 1; }
    python3 "$HERE/scripts/live_summary.py" "$OUT/rest_$1.jsonl" "$OUT/rest_$1_ozet.json" --expect-source "$EXPECT" \
        > /dev/null
    local rc=$?
    python3 - "$OUT/rest_$1_ozet.json" "$OUT/cpu_$1.json" <<'PYEOF'
import json, sys
o = json.load(open(sys.argv[1])); c = json.load(open(sys.argv[2]))
print(f"   pencere {o['pencere']}  boşta {o['bosta_orani']}  hız {o['olculen_hiz_hz']}  olay {o['olay_durumlari']}  "
      f"sensör {o['sensor_stats']}  CPU %{c['cpu_percent_of_one_core']}")
PYEOF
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

selftest_run() {  # selftest_run <zincir>
    local c="$1" bl="$OUT/baseline_$1.json" log="$OUT/selftest_$1.jsonl" total pid tl
    python3 -m tiny_aero learn --backend "$BE" --imu-read-mode fifo --sensor-chain "$c" --seconds "$LEARN_S" \
        --ignore-idle-gate --out "$bl" --note "ADR-0023 board check, board at rest" > "$OUT/learn_$c.txt" 2>&1 \
        || { tail -5 "$OUT/learn_$c.txt"; return 1; }
    total=$(echo "$TIMELINE" | tr ',' '\n' | awk '{ s += $1 } END { printf "%d", s + 5 }')
    rm -f "$CTL"
    python3 -m tiny_aero live --backend "$BE" --imu-read-mode fifo --sensor-chain "$c" --baseline "$bl" \
        --stimulus selftest --stimulus-control "$CTL" --seconds "$total" --quiet --log "$log" \
        > "$OUT/selftest_${c}_konsol.txt" 2>&1 &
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
    python3 "$HERE/scripts/board_chain_check.py" verdict "$OUT" --candidate "$CAND" ${q[@]+"${q[@]}"} \
        > "$OUT/karar.txt" 2>&1
    local rc=$?; cat "$OUT/karar.txt"
    [ "$QUICK" -eq 1 ] && { echo "   (kısa/kuru koşu: karar ADR-0023 için GEÇERSİZ, yalnızca prova)"; return 0; }
    return $rc
}

T0=$(date +%s)
step "ortam" ortam
for c in dlpf ardupilot-1125 ardupilot-375; do step "basamak tepkisi: $c" step_resp "$c"; done
step "dinlenme: dlpf ($REST_REF s, CPU referansı)" rest dlpf "$REST_REF"
step "dinlenme: $CAND ($REST_CAND s, aday)" rest "$CAND" "$REST_CAND"
step "öğren + öz-test 8 Hz: $CAND" selftest_run "$CAND"
OTHER=ardupilot-375; [ "$CAND" = ardupilot-375 ] && OTHER=ardupilot-1125
if [ "$SKIP375" -eq 0 ]; then step "dinlenme: $OTHER ($REST_375 s, bilgi)" rest "$OTHER" "$REST_375"; fi
step "karar (ADR-0023 kural 2)" verdict

{
    echo "# ADR-0023 sensör zinciri kart denetimi ($DAY)"
    echo
    if [ "$DRY" -eq 1 ]; then
        echo "**KURU ÇALIŞTIRMA: simüle IMU ve CPU; bu klasör O1 ölçümü DEĞİLDİR.**"
    elif [ "$QUICK" -eq 1 ]; then
        echo "**KISA PROVA: süreler ön kayıttakinden kısa; karar ADR-0023 için geçersizdir.**"
    else
        echo "Bu klasördeki dosyalar T3 Gemstone O1 üzerinde \`scripts/board_chain_check.sh\` ile üretildi (kart hareketsiz)."
    fi
    echo
    echo "Aday: \`$CAND\`. Süre: $(( ($(date +%s) - T0) / 60 )) dk. Kural: docs/adr/0023-ardupilot-sensor-chain.md."
    echo
    echo "| Adım | Durum |"
    echo "|---|---|"
    printf '%s\n' "${STEPS[@]}"
    echo
    echo "Ayrıntı: karar.json (kontroller, dinlenme ölçüleri, basamak tepkisi). Basamak tepkisi \"öz-test eyleyicisi"
    echo "dâhil tüm zincir\"dir. Sınıflandırıcı doğruluğu kartta ölçülmez (etiketli titreşim yok)."
} > "$OUT/OZET.md"
for f in "$OUT"/*.jsonl; do [ -f "$f" ] && gzip -f "$f"; done
PKG="$(dirname "$OUT")/$(basename "$OUT")_${PREFIX}_$DAY.tar.gz"
tar -czf "$PKG" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo
cat "$OUT/OZET.md"
echo "çıktılar: $OUT"
echo "paket   : $PKG ($(du -h "$PKG" | cut -f1)); bilgisayara: scp <kart>:$PKG ."
if [ "$B64" -eq 1 ]; then echo "---- base64 başı ----"; base64 "$PKG"; echo "---- base64 sonu ----"; fi
