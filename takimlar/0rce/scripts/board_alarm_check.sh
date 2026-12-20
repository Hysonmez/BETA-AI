#!/usr/bin/env bash
# ADR-0024 isteğe bağlı kart denetimi: sınıflandırıcı alarm kipleri (consecutive / ewma / cusum) hareketsiz kartta.
# Kart randevusunda zaman kalırsa çalıştırılır (ADR-0024 karta bağlı değildir; OOF sonuçları kart dışında üretildi).
#   bash scripts/board_alarm_check.sh                       # kart: canlı ICM-20948, TIDL, kip başına 120 s
#   bash scripts/board_alarm_check.sh --seconds 60 --backend cpu
#   bash scripts/board_alarm_check.sh --dry-run --seconds 10   # kart dışı: sentetik akış (yalnızca betik denemesi)
# Ölçülen: kip başına pencere sayısı, boşta (idle) pencere sayısı, ANOMALY / SUSPECTED_ANOMALY girişleri, geçersiz
# pencere, çıkarım gecikmesi p50/p99. Kip, TINY_AERO_ALARM_MODE ortam değişkeniyle seçilir; cli.py'ye ve /boot'a
# dokunulmaz. Çıktılar yalnızca --out klasörüne yazılır (varsayılan /tmp altında); kopyaladıktan sonra silin.
# SINIR: kart hareketsizken kural tabanlı boşta kapısı pencereleri "idle" yapar ve EWMA / CUSUM istatistiği her
# boşta penceresinde z = -6 alır. "0 ANOMALY" bu yüzden neredeyse kesindir: bu bir tesisat / gecikme duman
# testidir, EWMA / CUSUM davranışı hakkında kanıt değildir (idle_windows / windows oranı ozet.json'da yazılır).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${PY:-python3}"
SECONDS_PER_MODE=120
BACKEND="${TINY_AERO_BACKEND:-tidl}"
READ_MODE="${TINY_AERO_IMU_READ_MODE:-fifo}"
DRY=0
OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --seconds) SECONDS_PER_MODE="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    *) echo "HATA: bilinmeyen seçenek $1" >&2; exit 2 ;;
  esac
done
[[ "$SECONDS_PER_MODE" =~ ^[0-9]+$ ]] && [ "$SECONDS_PER_MODE" -ge 5 ] || { echo "HATA: --seconds >= 5 tam sayı" >&2; exit 2; }
case "$BACKEND" in tidl|cpu|auto) ;; *) echo "HATA: --backend tidl|cpu|auto" >&2; exit 2 ;; esac
OUT="${OUT:-/tmp/tiny-aero-alarm-check-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT"
cd "$HERE"
echo "== ADR-0024 alarm kipi denetimi: $([ $DRY = 1 ] && echo 'KURU (sentetik)' || echo 'canlı sensör'), backend $BACKEND, kip başına ${SECONDS_PER_MODE} s -> $OUT"
for mode in consecutive ewma cusum; do
  log="$OUT/live_${mode}.jsonl"
  echo "-- kip $mode"
  if [ "$DRY" = 1 ]; then
    TINY_AERO_ALARM_MODE="$mode" "$PY" -m tiny_aero synth --mode rest --seconds "$SECONDS_PER_MODE" --backend cpu \
      --quiet --log "$log" 2> "$OUT/stderr_${mode}.txt" || { echo "HATA: kip $mode çalışmadı" >&2; tail -5 "$OUT/stderr_${mode}.txt" >&2; exit 1; }
  else
    TINY_AERO_ALARM_MODE="$mode" TINY_AERO_IMU_READ_MODE="$READ_MODE" "$PY" -m tiny_aero live --backend "$BACKEND" \
      --seconds "$SECONDS_PER_MODE" --quiet --log "$log" 2> "$OUT/stderr_${mode}.txt" \
      || { echo "HATA: kip $mode çalışmadı" >&2; tail -5 "$OUT/stderr_${mode}.txt" >&2; exit 1; }
  fi
done
"$PY" - "$OUT" "$DRY" "$SECONDS_PER_MODE" "$BACKEND" <<'PYEOF'
import json, sys
from pathlib import Path

out, dry, secs, backend = Path(sys.argv[1]), sys.argv[2] == "1", int(sys.argv[3]), sys.argv[4]
res = {"protocol": "docs/adr/0024-evidence-accumulating-alarm.md (optional board check)", "dry_run": dry,
       "source": "synthetic rest stream" if dry else "live ICM-20948, board at rest", "seconds_per_mode": secs,
       "backend_requested": backend,
       "limitation": ("board at rest: idle-gated windows feed z = -6 to the EWMA/CUSUM statistic, so 0 ANOMALY is "
                      "almost guaranteed; a plumbing/latency smoke test, not evidence about EWMA/CUSUM behaviour"),
       "modes": {}}
for mode in ("consecutive", "ewma", "cusum"):
    win, inval, idle, lat, anom, susp, backends = 0, 0, 0, [], 0, 0, set()
    for line in (out / f"live_{mode}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["kind"] == "window":
            win += 1
            inval += 0 if r["valid"] else 1
            idle += r.get("predicted") == "idle"
            lat.append(r["latency_ms"])
            backends.add(r["backend"])
        elif r["kind"] == "event":
            anom += r["state"] == "ANOMALY"
            susp += r["state"] == "SUSPECTED_ANOMALY"
    lat.sort()
    q = lambda p: round(lat[min(len(lat) - 1, int(p * len(lat)))], 3) if lat else None  # noqa: E731
    res["modes"][mode] = {"windows": win, "invalid_windows": inval, "idle_windows": idle, "anomaly_entries": anom,
                          "suspected_entries": susp, "infer_ms_p50": q(0.5), "infer_ms_p99": q(0.99),
                          "backend_active": sorted(backends)}
(out / "ozet.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
PYEOF
echo "== bitti: $OUT/ozet.json (kopyaladıktan sonra: rm -rf '$OUT')"
