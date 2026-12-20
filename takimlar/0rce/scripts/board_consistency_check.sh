#!/usr/bin/env bash
# ADR-0030 kart denetimi: dinlenmede sensörler arası tutarlılık (ivme normu, ivme <-> jiroskop, takılı eksen,
# jiroskop bias <-> kalıp sıcaklığı). En çok 10 dk (varsayılan dinlenme 480 s + açılış). Kart masada HAREKETSİZ.
#
#   sudo bash scripts/board_consistency_check.sh             # tam: 480 s canlı dinlenme, izleyici açık
#   sudo bash scripts/board_consistency_check.sh --seconds 300
#   bash scripts/board_consistency_check.sh --dry-run        # kart olmadan: simüle IMU + CPU, 20 s; SİMÜLASYON
#
# Ne yapar: varsayılan sensör zinciri ve okuma kipiyle (dlpf, poll; ADR-0034 2026-12-18'de KALDI, varsayılan poll kaldı) canlı koşu; Monitor(consistency=True) ile; enjeksiyon ve uyarım
# YOK. Ham örnekler kalıp sıcaklığıyla birlikte ham_sicaklik.csv.gz'ye yazılır (sonradan kart dışı denetim için).
# Bu koşu ADR-0030'un kararına girmez (karar kart dışı ön kayıtlı değerlendirmedir); kartta sıcaklıklı ilk kayıttır.
#
# Kart kuralları: /boot'a ve imaja dokunulmaz, sistem ayarı değişmez, paket kurulmaz. Yazılan tek yer çıktı
# klasörüdür (repo içinde); arka plan süreci yoktur. Çıktı: benchmarks/o1_<tarih>/tutarlilik/ (kuru çalıştırma:
# benchmarks/dryrun_<tarih>/tutarlilik_prova/; $TINY_AERO_BOARD_OUT tarih klasörünün yerine geçer). Klasör doluysa
# _2, _3, ... eki alan yeni klasör açılır; hiçbir dosya silinmez.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SELF="$HERE/scripts/$(basename "${BASH_SOURCE[0]}")"
cd "$HERE"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SELF"; }
DRY=0; SECONDS_REST=480
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1 ;;
        --seconds) shift; SECONDS_REST="${1:-}" ;;
        -h|--help) usage; exit 0 ;;
        *) usage; exit 2 ;;
    esac
    shift
done
case "$SECONDS_REST" in ''|*[!0-9]*) echo "--seconds tam sayı olmalı" >&2; exit 2 ;; esac
if [ "$SECONDS_REST" -gt 540 ] || [ "$SECONDS_REST" -lt 10 ]; then
    echo "--seconds 10..540 olmalı (toplam süre 10 dk sınırı)" >&2; exit 2
fi

DAY="$(date +%Y-%m-%d)"
PREFIX=o1; SUB=tutarlilik; BE="${TINY_AERO_BACKEND:-auto}"
if [ "$DRY" -eq 1 ]; then
    export TINY_AERO_DRY_RUN=1
    PREFIX=dryrun; SUB=tutarlilik_prova; BE=cpu; SECONDS_REST=20
else
    # a leaked TINY_AERO_DRY_RUN (e.g. sudo -E) would silently switch the sensor to the simulated IMU
    [ -n "${TINY_AERO_DRY_RUN:-}" ] && echo "not: TINY_AERO_DRY_RUN ortamda vardı, kart koşusu için kaldırıldı" >&2
    unset TINY_AERO_DRY_RUN
fi
OUT="${TINY_AERO_BOARD_OUT:-$HERE/benchmarks/${PREFIX}_$DAY}/$SUB"
if [ -d "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then   # never mix files of two sessions
    n=2; while [ -e "${OUT}_$n" ]; do n=$((n + 1)); done; OUT="${OUT}_$n"
fi
OUT_PARENT="$(dirname "$OUT")"
NEW_PARENT=0; [ -d "$OUT_PARENT" ] || NEW_PARENT=1
mkdir -p "$OUT"
# under sudo: give the output (and a date folder this run created) back to the calling user, also on early exit
give_back() {
    if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
        chown -R "$SUDO_USER" "$OUT" 2>/dev/null || true
        [ "$NEW_PARENT" -eq 1 ] && chown "$SUDO_USER" "$OUT_PARENT" 2>/dev/null || true
    fi
}
trap give_back EXIT

if [ -f /opt/t3-edgeai-env ] && [ "$DRY" -eq 0 ]; then
    set +u
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env
    set -u
fi
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
# default chain and read mode, stated explicitly; the monitor is switched on by the helper itself
unset TINY_AERO_SENSOR_CHAIN TINY_AERO_IMU_READ_MODE TINY_AERO_CONSISTENCY TINY_AERO_ALARM_MODE TINY_AERO_DEVICE_ALARM

{
    echo "tarih: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "kernel: $(uname -srm)"
    grep -E '^PRETTY_NAME=' /etc/os-release 2>/dev/null || true
    echo "python: $(python3 --version 2>&1)"
    echo "git: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo bilinmiyor)"
    echo "kip: $([ "$DRY" -eq 1 ] && echo 'KURU ÇALIŞTIRMA - SİMÜLASYON VERİSİ (simüle IMU, CPU)' || echo 'kart, gerçek sensör')"
    echo "dinlenme: $SECONDS_REST s; arka uç: $BE"
} > "$OUT/ortam.txt" 2>&1
cat "$OUT/ortam.txt"
if [ "$DRY" -eq 0 ] && { [ ! -e /dev/spidev0.3 ] || [ "$(id -u)" -ne 0 ]; }; then
    echo "HATA: /dev/spidev0.3 yok ya da root değil (sudo ile çalıştırın)" | tee -a "$OUT/ortam.txt" >&2
    exit 3
fi

echo "== $(date +%H:%M:%S) dinlenme koşusu ($SECONDS_REST s), kart hareketsiz kalmalı"
# hard limit: a blocked sensor read would otherwise keep the run waiting for max_windows forever
TO=""; command -v timeout >/dev/null 2>&1 && TO="timeout -k 10 600"
$TO python3 "$HERE/scripts/consistency_board.py" --out "$OUT" --seconds "$SECONDS_REST" --backend "$BE" \
    > "$OUT/konsol.txt" 2>&1
RC=$?
tail -n 3 "$OUT/konsol.txt"

# the label comes from what the helper actually read (ozet.json "simulated"), not from the --dry-run flag
SIM="$(python3 -c 'import json,sys; print(str(json.load(open(sys.argv[1])).get("simulated")).lower())' \
    "$OUT/ozet.json" 2>/dev/null || echo bilinmiyor)"
if [ "$RC" -eq 124 ] || [ "$RC" -eq 137 ]; then DURUM="ZAMAN AŞIMI (600 s sınırı, kod $RC)"
elif [ "$RC" -eq 0 ]; then DURUM=tamam; else DURUM="HATA (kod $RC)"; fi
{
    echo "# ADR-0030 dinlenme tutarlılığı ($DAY)"
    echo
    if [ "$SIM" = true ]; then
        echo "**SİMÜLASYON VERİSİ: simüle ICM-20948 (ozet.json simulated=true). Kart sonucu DEĞİLDİR.**"
    elif [ "$SIM" = false ]; then
        echo "T3 Gemstone O1 üzerinde \`scripts/board_consistency_check.sh\` ile üretildi (gerçek sensör, ozet.json simulated=false; kart hareketsiz, enjeksiyon yok)."
    else
        echo "**Veri kaynağı bilinmiyor (ozet.json yok ya da okunamadı); kart sonucu sayılmaz.**"
    fi
    echo
    echo "Dinlenme: $SECONDS_REST s. Durum: $DURUM."
    echo "Ayrıntı: ozet.json (bayrak açılışları, son tutarlılık görüntüsü, sıcaklık aralığı), konsol.txt."
    echo "Kural ve eşikler: docs/adr/0030-rest-cross-sensor-consistency.md (bu koşu karara girmez)."
} > "$OUT/OZET.md"
echo "çıktı: $OUT"
exit "$RC"
