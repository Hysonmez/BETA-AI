#!/usr/bin/env bash
# ADR-0025 kart oturumu: TIDL ↔ CPU kesişimi, model genişliği × statik batch (12 gecikme sondası + jüri modeli
# çapa olarak). Tek randevuya sığacak biçimde süre bütçelidir (--plan planı yazar).
#
# Sondalar eğitilmemiştir (doğruluk iddiası yok). Paket repoda DEĞİLDİR (~10,8 MB); oturumdan önce bilgisayardan
# kartın ev dizinine kopyalanır ve SHA256'sı repodaki benchmarks/tidl_olcekleme/bundle_manifest.json ile denetlenir:
#   scp ~/code/tiny-aero-data/tidl_out/scaling/bundle/tidl_scaling_bundle.tar.gz <kullanici>@<kart>:
# Kartta, takım klasöründen:
#   sudo bash scripts/remote_session.sh --setup             # her randevuda: Edge AI paketi (gerekirse bir reboot)
#   sudo bash scripts/tidl_scaling_session.sh               # ölçüm (paket: ~/tidl_scaling_bundle.tar.gz)
#   bash scripts/tidl_scaling_session.sh --plan             # yalnızca süre planı; hiçbir şey ölçülmez
# Seçenekler:
#   --bundle <yol>     paket yolu (varsayılan: oturum kullanıcısının ev dizininde tidl_scaling_bundle.tar.gz)
#   --budget-s <s>     zamanlı koşul başına süre bütçesi (varsayılan 15, ADR-0025)
#   --no-anchor        jüri modelini (model/) çapa olarak ölçme
#   --keep-bundle      ölçümden sonra paketi silme (varsayılan: yalnızca başarılı oturumda, çıkış 0, silinir;
#                      başarısız oturumda paket yeniden denemek için kalır; açılmış kopya her durumda silinir)
#   --plan             süre planını yaz ve çık
#   -h | --help        bu metin
# Ortam değişkenleri: TINY_AERO_BOARD_OUT (çıktı üst klasörü; varsayılan benchmarks/o1_<tarih>),
#   TINY_AERO_PYTHON (python3), TINY_AERO_SCALING_MANIFEST (başka bir paket listesi; testler için),
#   TINY_AERO_DRY_RUN=1 (kart yok: TIDL denenmez, yalnızca CPU; çıktı
#   benchmarks/dryrun_<tarih>/; root istenmez; hiçbir zaman O1 sonucu sayılmaz).
# Kurallar: bu betik paket kurmaz, yeniden başlatmaz, /boot'a ve imaja dokunmaz; paketi /tmp altında geçici bir
# klasöre açar ve çıkarken siler. Arşivlenen dosyalarda mutlak yol kalmaz (ev dizini -> ~, takım klasörü ->
# <takim>, açılmış paket -> <paket>). Aynı anda demo/servis çalıştırılmaz (ölçümü bozar): çalışıyorsa betik durur.
# Aynı gün önceki bir çıktı klasörü varsa silinmez, tidl_olcekleme_onceki_<saat> adıyla kenara alınır.
# Çıkış kodu: 0 ölçüm yazıldı, 1 hata, 2 hatalı argüman, 3 paket SHA256 tutmadı.
# Sonuçları alma: betik sonunda yazılan tar + scp komutu.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="$HERE/scripts/$(basename "${BASH_SOURCE[0]}")"
cd "$HERE"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SELF"; }

BUDGET=15; ANCHOR=1; KEEP=0; PLAN=0; BUNDLE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --bundle) shift; BUNDLE="${1:-}"; [ -n "$BUNDLE" ] || { echo "HATA: --bundle boş"; exit 2; } ;;
        --budget-s) shift; BUDGET="${1:-}"
            [[ "$BUDGET" =~ ^[0-9]+$ ]] && [ "$BUDGET" -ge 2 ] && [ "$BUDGET" -le 120 ] \
                || { echo "HATA: --budget-s 2..120 arası tam sayı"; exit 2; } ;;
        --no-anchor) ANCHOR=0 ;;
        --keep-bundle) KEEP=1 ;;
        --plan) PLAN=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "HATA: bilinmeyen argüman: $1"; usage; exit 2 ;;
    esac
    shift
done

DRY=0
[ "${TINY_AERO_DRY_RUN:-}" = "1" ] && DRY=1
PREFIX=o1; [ "$DRY" -eq 1 ] && PREFIX=dryrun
DAY="$(date +%Y-%m-%d)"
OUT_PARENT="${TINY_AERO_BOARD_OUT:-$HERE/benchmarks/${PREFIX}_${DAY}}"
OUT="$OUT_PARENT/tidl_olcekleme"
PY="${TINY_AERO_PYTHON:-python3}"
MANIFEST="${TINY_AERO_SCALING_MANIFEST:-$HERE/benchmarks/tidl_olcekleme/bundle_manifest.json}"
op_home() {
    local h=""
    if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ] && command -v getent >/dev/null 2>&1; then
        h="$(getent passwd "$SUDO_USER" | cut -d: -f6)"
    fi
    echo "${h:-$HOME}"
}
OPHOME="$(op_home)"
[ -n "$BUNDLE" ] || BUNDLE="$OPHOME/tidl_scaling_bundle.tar.gz"
[ -f "$MANIFEST" ] || { echo "HATA: benchmarks/tidl_olcekleme/bundle_manifest.json yok"; exit 1; }
NVAR="$("$PY" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["varyantlar"]))' "$MANIFEST")" || exit 1
NTOT=$((NVAR + ANCHOR))
# planned estimate per (variant, backend): two timed conditions of ~BUDGET s each (warm-up <= 1/4 of it,
# timed calls ~3/4) + ~15 s for the child process, session creation and the busy-load start/stop. This is an
# ESTIMATE, not a bound: the pre-registered "at least 20 timed calls" rule makes a condition longer than BUDGET
# when one call takes more than 0.75 x BUDGET / 20 s (the slowest probe on the CPU, w8_b32 at ~760 MMAC per call).
# The hard limit is the child timeout, 4 x BUDGET + 240 s per (variant, backend) (tidl_perf.py --variant-timeout).
PER=$((2 * BUDGET + 15))
MEAS_S=$((NTOT * 2 * PER))
HARD_S=$((NTOT * 2 * (4 * BUDGET + 240)))
plan() {
    echo "== ADR-0025 oturum planı (tahmin; ölçüm değildir)"
    echo "  varyant           : $NVAR sonda + $ANCHOR çapa = $NTOT; arka uç 2 (tidl, cpu); koşul 2 (boşta, yük altında)"
    echo "  bütçe             : koşul başına ~$BUDGET s; (varyant, arka uç) başına ~$PER s"
    echo "  ölçüm (tahmin)    : ~$((MEAS_S / 60)) dk ($MEAS_S s); en az 20 çağrı kuralı yavaş varyantlarda bunu aşabilir"
    echo "  kesin üst sınır   : $HARD_S s (alt süreç zaman aşımı $((4 * BUDGET + 240)) s × $((NTOT * 2)); yalnızca takılmada)"
    echo "  paket denetimi    : < 1 dk (SHA256 + açma)"
    echo "  rapor + temizlik  : < 1 dk"
    echo "  oturum öncesi     : scp paketi (~10,8 MB) + remote_session.sh --setup (Edge AI; reboot gerekirse ~10-15 dk)"
}
plan
[ "$PLAN" -eq 1 ] && exit 0

if [ "$DRY" -eq 0 ] && [ "$(id -u)" -ne 0 ]; then
    echo "HATA: TIDL root ister: sudo bash scripts/tidl_scaling_session.sh $*"; exit 1
fi
if [ "$DRY" -eq 0 ]; then
    if [ ! -f /opt/t3-edgeai-env ]; then
        echo "HATA: Edge AI ortamı yok (/opt/t3-edgeai-env). Bu betik paket kurmaz ve yeniden başlatmaz."
        echo "      Önce: sudo bash scripts/remote_session.sh --setup"
        exit 1
    fi
    set +u
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env >/dev/null 2>&1
    set -u
fi
# a running live/serve process would load the cores during the measurement (board only: a dry run on a shared
# development machine must not depend on unrelated processes)
if [ "$DRY" -eq 0 ] && pgrep -f "tiny_aero (live|serve|demo)" >/dev/null 2>&1; then
    echo "HATA: çalışan bir tiny_aero live/serve süreci var; ölçümü bozar. Önce durdurun (scripts/demo_remote.sh --stop)."
    exit 1
fi
[ -f "$BUNDLE" ] || { echo "HATA: paket yok: $(basename "$BUNDLE") (önce scp ile ev dizinine kopyalayın)"; exit 1; }
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

T0=$(date +%s)
WORK="$(mktemp -d "${TMPDIR:-/tmp}/tiny-aero-olcekleme.XXXXXX")" || { echo "HATA: geçici klasör açılamadı"; exit 1; }
cleanup() {
    local code=$?
    rm -rf "$WORK"
    if [ "$code" -eq 0 ] && [ "$KEEP" -eq 0 ] && [ -f "$BUNDLE" ]; then
        rm -f "$BUNDLE"
        echo "paket silindi (--keep-bundle ile saklanır); açılmış kopya silindi"
    elif [ -f "$BUNDLE" ]; then
        echo "paket duruyor: $(basename "$BUNDLE") (yeniden denemek için; iş bitince: rm ~/$(basename "$BUNDLE")); açılmış kopya silindi"
    fi
}
trap cleanup EXIT
if [ -e "$OUT" ]; then  # an earlier run of the same day is kept, never wiped
    PREV="${OUT}_onceki_$(date +%H%M%S)"
    mv "$OUT" "$PREV" && echo "önceki çıktı kenara alındı: ${PREV#"$HERE"/}"
fi
mkdir -p "$OUT"

echo
echo "== paket denetimi ($(date +%H:%M:%S))"
# tarball SHA256 against the committed manifest, safe extraction (no absolute path, no '..', regular files and
# folders only), then every extracted file against its SHA256
if ! "$PY" - "$BUNDLE" "$MANIFEST" "$WORK" > "$OUT/paket_denetimi.json" <<'EOF'
import hashlib, json, sys, tarfile
from pathlib import Path
bundle, manifest, work = Path(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3])


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


res = {"paket_sha256": sha(bundle), "beklenen_sha256": manifest["paket_sha256"]}
res["paket_tutuyor"] = res["paket_sha256"] == res["beklenen_sha256"]
if res["paket_tutuyor"]:
    with tarfile.open(bundle, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            if m.name.startswith("/") or ".." in Path(m.name).parts or not (m.isfile() or m.isdir()):
                res["paket_tutuyor"] = False
                res["neden"] = f"güvensiz arşiv girdisi: {m.name}"
                break
        else:
            kw = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            tf.extractall(work, members=members, **kw)
if res["paket_tutuyor"]:
    root = work / "tidl_scaling_bundle"
    bad = [rel for rel, d in manifest["dosyalar"].items() if not (root / rel).is_file() or sha(root / rel) != d]
    res["dosya_sayisi"] = len(manifest["dosyalar"])
    res["tutmayan_dosyalar"] = bad
    res["paket_tutuyor"] = not bad
print(json.dumps(res, ensure_ascii=False, indent=1))
sys.exit(0 if res["paket_tutuyor"] else 3)
EOF
then
    cat "$OUT/paket_denetimi.json"
    echo "HATA: paket SHA256 denetimi geçmedi; ölçüm yapılmadı"
    exit 3
fi
echo "paket tamam: $NVAR sonda, SHA256 bundle_manifest.json ile aynı"
T1=$(date +%s)

echo
echo "== ölçüm: scripts/tidl_perf.py varyant döngüsü ($(date +%H:%M:%S))"
DIRS=()
[ "$ANCHOR" -eq 1 ] && DIRS+=(--model-dir "$HERE/model")
DIRS+=(--model-dir "$WORK/tidl_scaling_bundle/variants")
"$PY" "$HERE/scripts/tidl_perf.py" --out "$OUT/olcekleme_perf.json" "${DIRS[@]}" --time-budget-s "$BUDGET" \
    --no-profile 2>&1 | tee "$OUT/konsol.txt" | grep -E '^\[tidl_perf\] (\[|yazıldı)'
ST=("${PIPESTATUS[@]}")
rc="${ST[0]}"
T2=$(date +%s)

echo
echo "== rapor ($(date +%H:%M:%S))"
"$PY" "$HERE/training/tidl/scaling_grid.py" report --perf "$OUT/olcekleme_perf.json" --out "$OUT" \
    > "$OUT/rapor_konsol.txt" 2>&1 || { echo "UYARI: rapor yazılamadı (rapor_konsol.txt)"; [ "$rc" -eq 0 ] && rc=1; }
T3=$(date +%s)

COMMIT="$(git -c safe.directory='*' -C "$HERE" rev-parse HEAD 2>/dev/null || echo unknown)"
"$PY" - "$OUT/oturum.json" "$DRY" "$BUDGET" "$NTOT" "$COMMIT" "$T0" "$T1" "$T2" "$T3" "$MEAS_S" <<'EOF'
import json, sys
out, dry, budget, ntot, commit, t0, t1, t2, t3 = sys.argv[1:10]
meas_plan = int(sys.argv[10])
t0, t1, t2, t3 = (int(x) for x in (t0, t1, t2, t3))
try:
    load = open("/proc/loadavg").read().split()[:3]
except OSError:
    load = None
json.dump({"betik": "scripts/tidl_scaling_session.sh", "adr": "docs/adr/0025-tidl-scaling.md",
           "kuru_calistirma": dry == "1", "butce_s": int(budget), "varyant_sayisi": int(ntot),
           "repo_commit": commit, "planlanan_olcum_tahmini_s": meas_plan,
           "sure_s": {"paket_denetimi": t1 - t0, "olcum": t2 - t1, "rapor": t3 - t2, "toplam": t3 - t0},
           "yuk_ortalamasi_sonda": load}, open(out, "w"), ensure_ascii=False, indent=1)
EOF

# literal path scrubbing of every archived text file (same rule as board_session.sh)
"$PY" - "$OUT" "$WORK/tidl_scaling_bundle" "<paket>" "$WORK" "<paket_ust>" "$HERE" "<takim>" "$OPHOME" "~" <<'EOF'
import sys
from pathlib import Path
root = Path(sys.argv[1]); pairs = [(a, b) for a, b in zip(sys.argv[2::2], sys.argv[3::2]) if len(a) > 1]
pairs.sort(key=lambda p: -len(p[0]))
for f in root.rglob("*"):
    if f.is_file() and f.suffix in (".json", ".csv", ".log", ".txt", ".md"):
        t = f.read_text(encoding="utf-8", errors="replace"); n = t
        for a, b in pairs:
            n = n.replace(a, b)
        if n != t:
            f.write_text(n, encoding="utf-8")
EOF
if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
    chown -R "$SUDO_USER" "$OUT_PARENT" 2>/dev/null || true
fi
echo
[ -f "$OUT/OZET.md" ] && grep -E '^\*\*' "$OUT/OZET.md"
echo "süre: paket $((T1 - T0)) s, ölçüm $((T2 - T1)) s (tahmin ~$MEAS_S s), rapor $((T3 - T2)) s, toplam $((T3 - T0)) s"
echo "çıktılar: ${OUT#"$HERE"/}"
echo "kopyalama: tar czf ~/olcekleme_$DAY.tar.gz -C \"$(dirname "$OUT_PARENT")\" \"$(basename "$OUT_PARENT")/tidl_olcekleme\""
exit "$rc"
