#!/usr/bin/env bash
# Mac tarafı: karttaki scripts/board_pending.sh bitene kadar ssh ile bekler (bitiş işareti dosyasını yoklar).
#
#   bash scripts/wait_board_done.sh <ssh-hedefi> [--timeout 6000] [--interval 30]
#                                   [--done /tmp/tiny-aero-pending.done] [--pidfile /tmp/tiny-aero-pending.pid]
#
# <ssh-hedefi>: ~/.ssh/config'deki takma ad ya da kullanici@adres (betikte hiçbir adres yazılı değildir).
# Yoklama: bitiş işareti dosyası varsa içeriği yazılır ve çıkılır; yoksa PID dosyasındaki süreç `ps -p` ile denetlenir
# (komut satırına göre `pgrep -f` KULLANILMAZ: ssh üzerinden kendi yoklama komutuyla eşleşirdi). PID dosyası da süreç
# de yoksa (başlamadı ya da işaretsiz öldü) 3 ardışık yoklamadan sonra çıkılır. ssh hatası yoklamayı durdurmaz.
# Çıkış kodu: 0 bitti ve tüm adımlar tamam/atlandı; 1 bitti ama adım kaldı ya da kesildi; 2 kullanım; 3 zaman aşımı;
# 4 süreç bitiş işareti bırakmadan yok. $TINY_AERO_SSH ssh komutunun yerine geçer (test).
set -uo pipefail
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SELF"; }
HOST=""; TIMEOUT=6000; INTERVAL=30
DONE=/tmp/tiny-aero-pending.done; PIDFILE=/tmp/tiny-aero-pending.pid
while [ $# -gt 0 ]; do
    case "$1" in
        --timeout) shift; TIMEOUT="${1:-}" ;;
        --interval) shift; INTERVAL="${1:-}" ;;
        --done) shift; DONE="${1:-}" ;;
        --pidfile) shift; PIDFILE="${1:-}" ;;
        -h|--help) usage; exit 0 ;;
        -*) usage; exit 2 ;;
        *) [ -z "$HOST" ] || { usage; exit 2; }; HOST="$1" ;;
    esac
    shift
done
[ -n "$HOST" ] || { usage; exit 2; }
for v in "$TIMEOUT" "$INTERVAL"; do
    case "$v" in ''|*[!0-9]*) echo "--timeout/--interval tam sayı (saniye) olmalı" >&2; exit 2 ;; esac
done
[ "$INTERVAL" -ge 1 ] || INTERVAL=1
case "$DONE$PIDFILE" in *"'"*) echo "yol tek tırnak içeremez" >&2; exit 2 ;; esac
SSH="${TINY_AERO_SSH:-ssh}"
# one round trip: marker content (if any), then a state line
REMOTE="if [ -f '$DONE' ]; then cat '$DONE'; echo '@@bitti'; else p=\$(head -1 '$PIDFILE' 2>/dev/null); \
if [ -n \"\$p\" ] && ps -p \"\$p\" >/dev/null 2>&1; then echo \"@@calisiyor \$p\"; else echo '@@yok'; fi; fi"

t0=$(date +%s); gone=0
echo "bekleniyor: $HOST ($DONE), zaman aşımı $TIMEOUT s, aralık $INTERVAL s"
while :; do
    out="$($SSH -o BatchMode=yes -o ConnectTimeout=10 "$HOST" "$REMOTE" 2>/dev/null)"; rc=$?
    now=$(date +%s); el=$((now - t0))
    if [ "$rc" -ne 0 ] && ! printf '%s\n' "$out" | grep -q '^@@'; then
        echo "   $(date +%H:%M:%S) ssh başarısız (kod $rc), yeniden denenecek"
    elif printf '%s\n' "$out" | grep -q '^@@bitti'; then
        printf '%s\n' "$out" | grep -v '^@@'
        if printf '%s\n' "$out" | grep -q '^durum: tamam' && printf '%s\n' "$out" | grep -q '^hata_sayisi=0$'; then
            exit 0
        fi
        exit 1
    elif printf '%s\n' "$out" | grep -q '^@@calisiyor'; then
        gone=0
        echo "   $(date +%H:%M:%S) çalışıyor (PID $(printf '%s\n' "$out" | sed -n 's/^@@calisiyor //p'), $((el / 60)) dk)"
    else
        gone=$((gone + 1))
        echo "   $(date +%H:%M:%S) ne süreç ne bitiş işareti var ($gone/3)"
        if [ "$gone" -ge 3 ]; then echo "süreç bitiş işareti bırakmadan yok (başlatılmadı ya da öldü)" >&2; exit 4; fi
    fi
    if [ "$el" -ge "$TIMEOUT" ]; then echo "zaman aşımı ($TIMEOUT s)" >&2; exit 3; fi
    sleep "$INTERVAL"
done
