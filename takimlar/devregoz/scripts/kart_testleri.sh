#!/usr/bin/env bash
# Board tests (docs/testler.md) as one command each. Run as root on O1 (sudo su) from any folder.
#   bash scripts/kart_testleri.sh goruntu <görüntü_klasörü>          # I01 annotate, I04 CPU/TIDL bench (no camera)
#   bash scripts/kart_testleri.sh b01                                # B01 + B04 on test-seti (TIDL x3, CPU x3)
#   bash scripts/kart_testleri.sh h01 <kamera>                       # H01 60 s capture
#   bash scripts/kart_testleri.sh canli <B02|H04|B05> <kamera>       # demo + observer + summary
# Output: ~/devregoz-sonuc/<time>_<test>/ (copy to the PC with scp -r). Only one test runs at a time.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "HATA: root gerekli (sudo su)" >&2; exit 1; }
usage() { sed -n '2,8p' "$0" >&2; exit 2; }
T="$(cd "$(dirname "$0")/.." && pwd)"
TEST="${1:-}"; ARG="${2:-}"
case "$TEST" in b01) ;; goruntu|h01) [ -n "$ARG" ] || usage ;; canli) [[ "$ARG" =~ ^(B02|H04|B05)$ && -n "${3:-}" ]] || usage ;; *) usage ;; esac
[ "$TEST" = goruntu ] && ARG="$(realpath "$ARG")"
exec 9>/tmp/devregoz-test.lock; flock -n 9 || { echo "HATA: başka bir test çalışıyor" >&2; exit 1; }
# shellcheck disable=SC1091
source /opt/t3-edgeai-env
export PYTHONPATH="$T/src"
OUT="$HOME/devregoz-sonuc/$(date +%Y%m%d-%H%M%S)_$TEST"; mkdir -p "$OUT"; cd "$T"
bench() {  # bench <list>: CPU and TIDL in separate processes, same images, then compare (exit 1 without TIDL)
  python3 -m devregoz.bench run --mod tidl --liste "$1" --cikti "$OUT/tidl"
  python3 -m devregoz.bench run --mod cpu --liste "$OUT/cpu.txt" --cikti "$OUT/cpu"
  python3 -m devregoz.bench compare "$OUT/cpu/summary.json" "$OUT/tidl20/summary.json" | tee "$OUT/karsilastirma.json"
}
case "$TEST" in
  goruntu)
    python3 -m devregoz.annotate --goruntu "$ARG" --cikti "$OUT/annotate" --mod tidl
    grep -L '"saglayici": "TIDL"' "$OUT"/annotate/*.json | grep . && { echo "FAIL I01: TIDL olmayan sonuç var"; exit 1; }
    python3 scripts/bench_liste.py --goruntu "$ARG" --n 20 --tekrarla --cikti "$OUT/liste.txt"
    cp "$OUT/liste.txt" "$OUT/cpu.txt"; ln -s tidl "$OUT/tidl20"
    bench "$OUT/liste.txt" ;;
  b01)
    n=$(find test-seti/goruntuler -name '*.jpg' | wc -l); [ "$n" -gt 100 ] && n=100
    python3 scripts/bench_liste.py --goruntu test-seti/goruntuler --n "$n" --cikti "$OUT/liste.txt"
    python3 scripts/bench_liste.py --goruntu test-seti/goruntuler --n 20 --cikti "$OUT/cpu.txt"
    python3 -m devregoz.bench run --mod tidl --liste "$OUT/cpu.txt" --cikti "$OUT/tidl20"
    bench "$OUT/liste.txt" ;;
  h01) python3 scripts/kamera_test.py --kamera "$ARG" --cikti "$OUT/h01" ;;
  canli)
    S=60; [ "$ARG" = B05 ] && S=600
    python3 -m devregoz.demo --kaynak kamera --kamera "$3" > "$OUT/demo.log" 2>&1 & PID=$!
    trap 'kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true' EXIT
    for _ in $(seq 60); do curl -sf http://127.0.0.1:8080/durum 2>/dev/null | grep -q '"islenen_kare"' && break
      kill -0 "$PID" 2>/dev/null || { tail -5 "$OUT/demo.log"; echo "FAIL $ARG: demo kapandı"; exit 1; }; sleep 1; done
    echo "$ARG ölçülüyor: $S s (tarayıcıda tek istemci açık kalsın)"
    python3 scripts/observe.py --url http://127.0.0.1:8080/durum --pid "$PID" --seconds "$S" --out "$OUT/$ARG.csv"
    python3 scripts/olcum_ozet.py "$OUT/$ARG.csv" --test "$ARG" ;;
esac
echo "OK $TEST -> $OUT"
