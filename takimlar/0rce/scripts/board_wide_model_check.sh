#!/usr/bin/env bash
# ADR-0026 kart denetimi (kural D): geniş aday modelde TIDL, CPU'dan hızlı ve tutarlı mı? Tek randevuya sığar
# (3 modelle ölçüm tahmini ~9 dk: gecikme ~270 s + uyum ~270 s; kesin değer --plan ile; oturum hazırlığı hariç
# toplam < 45 dk).
#
# Paket repoda DEĞİLDİR; oturumdan önce bilgisayardan kartın ev dizinine kopyalanır, SHA256'sı repodaki
# benchmarks/dogrulama_2026-12-16/genis_model/bundle_manifest.json ile denetlenir:
#   scp ~/code/tiny-aero-data/tidl_out/wide_model/wide_model_bundle.tar.gz <kullanici>@<kart>:
# Kartta, takım klasöründen:
#   sudo bash scripts/remote_session.sh --setup            # her randevuda: Edge AI paketi (gerekirse bir reboot)
#   sudo bash scripts/board_wide_model_check.sh            # ölçüm (paket: ~/wide_model_bundle.tar.gz)
#   bash scripts/board_wide_model_check.sh --plan          # yalnızca süre planı; hiçbir şey ölçülmez
#   bash scripts/board_wide_model_check.sh --dry-run       # kart olmadan: TIDL denenmez, yalnızca CPU yarısı;
#                                                          # çıktı benchmarks/dryrun_<tarih>/; KART SONUCU DEĞİLDİR;
#                                                          # paket kuru çalıştırmada HİÇ silinmez
# Seçenekler:
#   --bundle <yol>   paket yolu (varsayılan: oturum kullanıcısının ev dizininde wide_model_bundle.tar.gz)
#   --budget-s <s>   zamanlı koşul başına süre bütçesi (varsayılan 15, ADR-0025 ile aynı)
#   --keep-bundle    ölçümden sonra paketi silme (varsayılan: yalnızca başarılı kart oturumunda silinir;
#                    --dry-run'da paket her zaman kalır, --keep-bundle gerekmez)
#   --plan           süre planını yaz ve çık
#   -h | --help      bu metin
# Adımlar (ön kayıt: docs/adr/0026-wide-model-accelerator.md, kural D):
#   1. paket denetimi (SHA256, güvenli açma) -> paket_denetimi.json
#   2. gecikme: scripts/tidl_perf.py varyant döngüsü, jüri modeli (çapa, model/) + aday; TIDL ve CPU; boşta ve
#      meşgul çekirdekler altında -> genis_perf.json
#   3. uyum: scripts/wide_model_check.py agree, paketteki 258 doğrulama penceresi (test değil), aday ve çapa
#      -> uyum_<model>.json
#   4. karar: scripts/wide_model_check.py verdict, paketteki her aday için -> karar_<model>.json, OZET_<model>.md;
#      paket listesindeki "aday" için ayrıca karar.json, OZET.md. Paket listesinde "bilgi_amacli": true ise (aday
#      kart dışı A–C'yi geçmedi) D yalnızca bilgi amaçlı yazılır; karar ve jüri modeli değişmez.
# Ortam değişkenleri: TINY_AERO_BOARD_OUT (çıktı üst klasörü; varsayılan benchmarks/o1_<tarih>),
#   TINY_AERO_PYTHON (python3), TINY_AERO_WIDE_MANIFEST (başka bir paket listesi; testler için),
#   TINY_AERO_DRY_RUN=1 (--dry-run ile aynı).
# Kart kuralları: paket kurmaz, yeniden başlatmaz, /boot'a ve imaja dokunmaz, sistem ayarı değiştirmez; paketi
# geçici bir klasöre açar ve çıkarken siler (paketin kendisi yalnızca başarılı kart oturumunda); çalışan live/serve süreci varsa durur. Arşivlenen metin dosyalarında
# mutlak yol kalmaz. Aynı gün önceki bir çıktı klasörü silinmez, genis_model_onceki_<saat> adıyla kenara alınır.
# Çıkış kodu: 0 ölçüm yazıldı, 1 hata, 2 hatalı argüman, 3 paket SHA256 tutmadı.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="$HERE/scripts/$(basename "${BASH_SOURCE[0]}")"
cd "$HERE"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SELF"; }

BUDGET=15; KEEP=0; PLAN=0; BUNDLE=""; DRY=0
[ "${TINY_AERO_DRY_RUN:-}" = "1" ] && DRY=1
while [ $# -gt 0 ]; do
    case "$1" in
        --bundle) shift; BUNDLE="${1:-}"; [ -n "$BUNDLE" ] || { echo "HATA: --bundle boş"; exit 2; } ;;
        --budget-s) shift; BUDGET="${1:-}"
            [[ "$BUDGET" =~ ^[0-9]+$ ]] && [ "$BUDGET" -ge 2 ] && [ "$BUDGET" -le 120 ] \
                || { echo "HATA: --budget-s 2..120 arası tam sayı"; exit 2; } ;;
        --keep-bundle) KEEP=1 ;;
        --plan) PLAN=1 ;;
        --dry-run) DRY=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "HATA: bilinmeyen argüman: $1"; usage; exit 2 ;;
    esac
    shift
done
if [ "$DRY" -eq 1 ]; then export TINY_AERO_DRY_RUN=1; fi
PREFIX=o1; [ "$DRY" -eq 1 ] && PREFIX=dryrun
DAY="$(date +%Y-%m-%d)"
OUT_PARENT="${TINY_AERO_BOARD_OUT:-$HERE/benchmarks/${PREFIX}_${DAY}}"
OUT="$OUT_PARENT/genis_model"
PY="${TINY_AERO_PYTHON:-python3}"
MANIFEST="${TINY_AERO_WIDE_MANIFEST:-$HERE/benchmarks/dogrulama_2026-12-16/genis_model/bundle_manifest.json}"
op_home() {
    local h=""
    if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ] && command -v getent >/dev/null 2>&1; then
        h="$(getent passwd "$SUDO_USER" | cut -d: -f6)"
    fi
    echo "${h:-$HOME}"
}
OPHOME="$(op_home)"
[ -n "$BUNDLE" ] || BUNDLE="$OPHOME/wide_model_bundle.tar.gz"
[ -f "$MANIFEST" ] || { echo "HATA: paket listesi yok: ${MANIFEST#"$HERE"/}"; exit 1; }
NMOD="$("$PY" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["modeller"]))' "$MANIFEST")" || exit 1
NTOT=$((NMOD + 1))  # + jury model anchor
PER=$((2 * BUDGET + 15))          # per (variant, backend): idle + under load + child start (estimate)
PERF_S=$((NTOT * 2 * PER))
AGREE_S=$((NTOT * 90))            # per model: CPU + TIDL session (probe child) + 258 calls each (estimate)
HARD_S=$((NTOT * 2 * (4 * BUDGET + 240) + NTOT * 600))
plan() {
    echo "== ADR-0026 kart denetimi planı (tahmin; ölçüm değildir)"
    echo "  model           : $NMOD aday + 1 çapa (jüri modeli) = $NTOT; arka uç 2 (tidl, cpu)"
    echo "  gecikme (tahmin): ~$((PERF_S / 60)) dk ($PERF_S s; koşul başına ~$BUDGET s, boşta + yük altında)"
    echo "  uyum (tahmin)   : ~$((AGREE_S / 60)) dk ($AGREE_S s; 258 doğrulama penceresi, model başına)"
    echo "  kesin üst sınır : $HARD_S s (alt süreç zaman aşımları; yalnızca takılmada)"
    echo "  paket + rapor   : < 1 dk"
    echo "  oturum öncesi   : scp paketi + remote_session.sh --setup (Edge AI; reboot gerekirse ~10-15 dk)"
}
plan
[ "$PLAN" -eq 1 ] && exit 0
if [ "$DRY" -eq 1 ]; then
    echo "!! KURU ÇALIŞTIRMA: TIDL denenmez, yalnızca CPU yarısı; çıktılar KART SONUCU DEĞİLDİR (ADR-0026 D yok)"
fi

if [ "$DRY" -eq 0 ] && [ "$(id -u)" -ne 0 ]; then
    echo "HATA: TIDL root ister: sudo bash scripts/board_wide_model_check.sh $*"; exit 1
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
    if pgrep -f "tiny_aero (live|serve|demo)" >/dev/null 2>&1; then
        echo "HATA: çalışan bir tiny_aero live/serve süreci var; ölçümü bozar. Önce durdurun (scripts/demo_remote.sh --stop)."
        exit 1
    fi
fi
[ -f "$BUNDLE" ] || { echo "HATA: paket yok: $(basename "$BUNDLE") (önce scp ile ev dizinine kopyalayın)"; exit 1; }
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

T0=$(date +%s)
WORK="$(mktemp -d "${TMPDIR:-/tmp}/tiny-aero-genis.XXXXXX")" || { echo "HATA: geçici klasör açılamadı"; exit 1; }
cleanup() {
    local code=$?
    rm -rf "$WORK"
    if [ "$code" -eq 0 ] && [ "$KEEP" -eq 0 ] && [ "$DRY" -eq 0 ] && [ -f "$BUNDLE" ]; then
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
    root = work / "wide_model_bundle"
    bad = [rel for rel, d in manifest["dosyalar"].items() if not (root / rel).is_file() or sha(root / rel) != d]
    res["dosya_sayisi"] = len(manifest["dosyalar"])
    res["tutmayan_dosyalar"] = bad
    res["paket_tutuyor"] = not bad
res["modeller"] = manifest.get("modeller")
res["aday"] = manifest.get("aday")
print(json.dumps(res, ensure_ascii=False, indent=1))
sys.exit(0 if res["paket_tutuyor"] else 3)
EOF
then
    cat "$OUT/paket_denetimi.json"
    echo "HATA: paket SHA256 denetimi geçmedi; ölçüm yapılmadı"
    exit 3
fi
B="$WORK/wide_model_bundle"
CAND_KEY="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["aday"])' "$MANIFEST")" || exit 1
[ -f "$B/models/$CAND_KEY/manifest.json" ] || { echo "HATA: pakette aday model yok: $CAND_KEY"; exit 1; }
CAND_ID="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_version"])' "$B/models/$CAND_KEY/manifest.json")"
INFO=()
if [ "$("$PY" -c 'import json,sys; print(int(bool(json.load(open(sys.argv[1])).get("bilgi_amacli"))))' "$MANIFEST")" = 1 ]; then
    INFO=(--informational)
    echo "not: aday kart dışı A–C kuralını geçmedi; D yalnızca bilgi amaçlı ölçülür (karar değişmez)"
fi
echo "paket tamam: aday $CAND_ID ($NMOD model), SHA256 bundle_manifest.json ile aynı"
T1=$(date +%s)

echo
echo "== gecikme: scripts/tidl_perf.py varyant döngüsü ($(date +%H:%M:%S))"
DIRS=(--model-dir "$HERE/model")
for d in "$B"/models/*/; do DIRS+=(--model-dir "${d%/}"); done
"$PY" "$HERE/scripts/tidl_perf.py" --out "$OUT/genis_perf.json" "${DIRS[@]}" --time-budget-s "$BUDGET" \
    --no-profile 2>&1 | tee "$OUT/konsol.txt" | grep -E '^\[tidl_perf\] (\[|yazıldı|.*ms/pencere)'
ST=("${PIPESTATUS[@]}")
rc="${ST[0]}"
T2=$(date +%s)

echo
echo "== uyum: TIDL ↔ CPU, 258 doğrulama penceresi ($(date +%H:%M:%S))"
TO=""; command -v timeout >/dev/null 2>&1 && TO="timeout 600"
for d in "$HERE/model" "$B"/models/*/; do
    d="${d%/}"; name="$(basename "$d")"; [ "$d" = "$HERE/model" ] && name="model_juri"
    $TO "$PY" "$HERE/scripts/wide_model_check.py" agree --model-dir "$d" --windows "$B/val_windows.npy" \
        --labels "$B/val_labels.npy" --out "$OUT/uyum_$name.json" 2>&1 | tail -n 3 | tee -a "$OUT/konsol.txt"
    s=("${PIPESTATUS[@]}")
    [ "${s[0]}" -eq 0 ] || { echo "UYARI: uyum ölçümü bitmedi: $name (çıkış ${s[0]})"; [ "$rc" -eq 0 ] && rc=1; }
done
T3=$(date +%s)

echo
echo "== karar ($(date +%H:%M:%S))"
for d in "$B"/models/*/; do  # rule D verdict for every bundled candidate; karar.json/OZET.md = manifest "aday"
    d="${d%/}"; key="$(basename "$d")"
    mid="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_version"])' "$d/manifest.json")" \
        || { [ "$rc" -eq 0 ] && rc=1; continue; }
    if "$PY" "$HERE/scripts/wide_model_check.py" verdict --perf "$OUT/genis_perf.json" --agree "$OUT/uyum_$key.json" \
        --candidate "$mid" --out "$OUT/karar_$key.json" --ozet "$OUT/OZET_$key.md" ${INFO[@]+"${INFO[@]}"}; then
        if [ "$key" = "$CAND_KEY" ]; then
            cp "$OUT/karar_$key.json" "$OUT/karar.json" && cp "$OUT/OZET_$key.md" "$OUT/OZET.md"
        fi
    else
        [ "$rc" -eq 0 ] && rc=1
    fi
done
T4=$(date +%s)

COMMIT="$(git -c safe.directory='*' -C "$HERE" rev-parse HEAD 2>/dev/null || echo unknown)"
"$PY" - "$OUT/oturum.json" "$DRY" "$BUDGET" "$NTOT" "$COMMIT" "$T0" "$T1" "$T2" "$T3" "$T4" "$PERF_S" "$AGREE_S" <<'EOF'
import json, sys
out, dry, budget, ntot, commit = sys.argv[1:6]
t0, t1, t2, t3, t4, perf_s, agree_s = (int(x) for x in sys.argv[6:13])
try:
    load = open("/proc/loadavg").read().split()[:3]
except OSError:
    load = None
d = {"betik": "scripts/board_wide_model_check.sh", "adr": "docs/adr/0026-wide-model-accelerator.md",
     "kuru_calistirma": dry == "1", "butce_s": int(budget), "model_sayisi": int(ntot), "repo_commit": commit,
     "tahmin_s": {"gecikme": perf_s, "uyum": agree_s},
     "sure_s": {"paket_denetimi": t1 - t0, "gecikme": t2 - t1, "uyum": t3 - t2, "karar": t4 - t3, "toplam": t4 - t0},
     "yuk_ortalamasi_son": load}
if dry == "1":
    d["uyari"] = "KURU ÇALIŞTIRMA: TIDL denenmedi; O1 sonucu ve ADR-0026 (D) sonucu DEĞİLDİR"
json.dump(d, open(out, "w"), ensure_ascii=False, indent=1)
EOF

# literal path scrubbing of every archived text file (same rule as tidl_scaling_session.sh)
"$PY" - "$OUT" "$B" "<paket>" "$WORK" "<paket_ust>" "$HERE" "<takim>" "$OPHOME" "~" <<'EOF'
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
for f in "$OUT"/OZET_*.md; do [ -f "$f" ] && { echo "$(basename "$f"):"; grep -E '^\*\*' "$f"; }; done
echo "süre: paket $((T1 - T0)) s, gecikme $((T2 - T1)) s (tahmin ~$PERF_S s), uyum $((T3 - T2)) s, toplam $((T4 - T0)) s"
echo "çıktılar: ${OUT#"$HERE"/}"
echo "kopyalama: tar czf ~/genis_model_$DAY.tar.gz -C \"$(dirname "$OUT_PARENT")\" \"$(basename "$OUT_PARENT")/genis_model\""
exit "$rc"
