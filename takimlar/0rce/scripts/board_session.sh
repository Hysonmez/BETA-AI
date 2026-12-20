#!/usr/bin/env bash
# Bir sonraki randevu için tek komutlu ölçüm oturumu (gerçek T3 Gemstone O1). Sırayla:
#   1) Temiz resmî çalıştırma: GitHub main dalının TAZE klonu ($HOME altında geçici klasör), resmî
#      olcum/kontrol.py ve root olarak olcum/calistir.py (çıktı klasörü takım klasörünün DIŞINDA, /tmp altında).
#      ozet.json/ozet.csv, sonuc.json, durum.json, kurulum.log, calistirma.log, klonun commit'i ve
#      'commit_disi_degisiklik' alanı -> benchmarks/o1_<tarih>/resmi_calistir_temiz/
#   2) FIFO okuma modu dayanıklılık testi (varsayılan 900 s = 15 dk; kart hareketsiz):
#      python3 -m tiny_aero live --backend tidl --seconds 900 --imu-read-mode fifo
#      ham kayıt + training/soak_summary.py özeti + 2026-12-11 (poll modu) ile karşılaştırma
#      -> benchmarks/o1_<tarih>/dayaniklilik_fifo/
#   3) Hızlandırıcı ölçümü: scripts/tidl_perf.py (TIDL ↔ CPU gecikme p50/p99, titreşim (jitter), boşta ve
#      çekirdekler meşgulken; ONNX Runtime profili) -> benchmarks/o1_<tarih>/tidl_perf/
#   Sonunda benchmarks/o1_<tarih>/OZET.md: adım durumları ve ana sayılar (yalnızca bu dosyalardan okunur).
#
# Kullanım (takım klasöründen; dayanıklılık testi tek başına --soak-seconds kadar sürer):
#   sudo bash scripts/board_session.sh                    # üç adım
#   sudo bash scripts/board_session.sh --skip-soak        # dayanıklılık testi hariç
#   sudo bash scripts/board_session.sh --skip-official --skip-perf --soak-seconds 300
# Seçenekler:
#   --skip-official | --skip-soak | --skip-perf   adımı atla
#   --soak-seconds <s>      dayanıklılık süresi (varsayılan 900)
#   --repo-url <url>        klonlanacak depo (varsayılan https://github.com/sametyilmaztemel/challenge-01.git)
#   --branch <ad>           klonlanacak dal (varsayılan main)
#   --keep-clone            temiz klonu ve calistir.py çıktısını silme (yol ekrana yazılır)
#   -h | --help             bu metin
# Ortam değişkenleri: TINY_AERO_BOARD_OUT (çıktı klasörü), TINY_AERO_CLONE_BASE (klon yeri; varsayılan
#   oturum kullanıcısının ev dizini), TINY_AERO_PERF_ARGS (tidl_perf.py'ye ek argümanlar),
#   TINY_AERO_PYTHON (python3), TINY_AERO_DRY_RUN=1 (kart yok: simüle IMU, CPU; çıktı dryrun_<tarih>/,
#   root istenmez; hiçbir zaman O1 sonucu sayılmaz).
#
# Bu betik HİÇBİR ZAMAN yeniden başlatmaz ve paket kurmaz. Edge AI paketi yoksa ya da TIDL açılmıyorsa önce:
#   sudo bash scripts/remote_session.sh --setup    (kod 10: sudo systemctl reboot, yeniden bağlan, --setup tekrar)
# Aynı anda demo çalıştırılmaz (ikisi de aynı IMU'yu kullanır). Bir adım başarısız olursa diğerleri yine
# çalışır; her adımın durumu OZET.md'de yazar. Çıkış kodu: 0 tüm seçilen adımlar tamam, 1 bir adım hatalı,
# 2 hatalı argüman.
# Sonuçları kopyalama: tar czf ~/oturum_<tarih>.tar.gz -C benchmarks o1_<tarih>   (sonra scp ile bilgisayara)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="$HERE/scripts/$(basename "${BASH_SOURCE[0]}")"
TEAM="$(basename "$HERE")"
cd "$HERE"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$SELF"; }

DO_OFFICIAL=1; DO_SOAK=1; DO_PERF=1; KEEP=0
SOAK_S=900
URL="https://github.com/sametyilmaztemel/challenge-01.git"
BRANCH=main
while [ $# -gt 0 ]; do
    case "$1" in
        --skip-official) DO_OFFICIAL=0 ;;
        --skip-soak) DO_SOAK=0 ;;
        --skip-perf) DO_PERF=0 ;;
        --keep-clone) KEEP=1 ;;
        --soak-seconds) shift; SOAK_S="${1:-}"
            [[ "$SOAK_S" =~ ^[0-9]+$ ]] && [ "$SOAK_S" -gt 0 ] || { echo "HATA: --soak-seconds pozitif tam sayı ister"; exit 2; } ;;
        --repo-url) shift; URL="${1:-}"; [ -n "$URL" ] || { echo "HATA: --repo-url boş"; exit 2; } ;;
        --branch) shift; BRANCH="${1:-}"; [[ "$BRANCH" =~ ^[A-Za-z0-9._/-]+$ ]] || { echo "HATA: --branch geçersiz"; exit 2; } ;;
        -h|--help) usage; exit 0 ;;
        *) echo "HATA: bilinmeyen argüman: $1"; usage; exit 2 ;;
    esac
    shift
done

DRY=0
[ "${TINY_AERO_DRY_RUN:-}" = "1" ] && DRY=1
PREFIX=o1; [ "$DRY" -eq 1 ] && PREFIX=dryrun
DAY="$(date +%Y-%m-%d)"
OUT="${TINY_AERO_BOARD_OUT:-$HERE/benchmarks/${PREFIX}_${DAY}}"
PY="${TINY_AERO_PYTHON:-python3}"
op_home() {
    local h=""
    if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ] && command -v getent >/dev/null 2>&1; then
        h="$(getent passwd "$SUDO_USER" | cut -d: -f6)"
    fi
    echo "${h:-$HOME}"
}
OPHOME="$(op_home)"
CLONE_BASE="${TINY_AERO_CLONE_BASE:-$OPHOME}"

if [ "$DRY" -eq 0 ] && [ "$(id -u)" -ne 0 ]; then
    echo "HATA: TIDL ve resmî betik root ister: sudo bash scripts/board_session.sh $*"; exit 1
fi
if [ "$DRY" -eq 0 ] && { [ "$DO_SOAK" -eq 1 ] || [ "$DO_PERF" -eq 1 ]; }; then
    if [ ! -f /opt/t3-edgeai-env ]; then
        echo "HATA: Edge AI ortamı yok (/opt/t3-edgeai-env). Bu betik paket kurmaz ve yeniden başlatmaz."
        echo "      Önce: sudo bash scripts/remote_session.sh --setup"
        exit 1
    fi
fi
if [ -f /opt/t3-edgeai-env ] && [ "$DRY" -eq 0 ]; then
    set +u
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env >/dev/null 2>&1
    set -u
fi
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
mkdir -p "$OUT"

as_operator() {  # run as the sudo user when possible (clone owned by them; git never sees a root-owned repo)
    if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
        if command -v runuser >/dev/null 2>&1; then runuser -u "$SUDO_USER" -- "$@"; else sudo -n -u "$SUDO_USER" "$@"; fi
    else
        "$@"
    fi
}
# literal path scrubbing for archived text files: temp folders and the operator's home never reach a commit
SCRUB_PY='import sys
from pathlib import Path
root = Path(sys.argv[1]); pairs = [(a, b) for a, b in zip(sys.argv[2::2], sys.argv[3::2]) if a]
pairs.sort(key=lambda p: -len(p[0]))
for f in root.rglob("*"):
    if f.is_file() and f.suffix in (".json", ".csv", ".log", ".txt", ".md"):
        t = f.read_text(encoding="utf-8", errors="replace"); n = t
        for a, b in pairs:
            n = n.replace(a, b)
        if n != t:
            f.write_text(n, encoding="utf-8")'
scrub() {  # scrub <dir> <from> <to> ...
    "$PY" -c "$SCRUB_PY" "$@"
}

declare -a STEPS=()
FAILED=0
step() {  # step <ad> <fonksiyon>: run, record, go on
    local name="$1"; shift
    echo
    echo "== $name ($(date +%H:%M:%S))"
    local rc=0
    "$@" || rc=$?
    if [ "$rc" -eq 0 ]; then STEPS+=("| $name | tamam |"); else STEPS+=("| $name | HATA (kod $rc) |"); FAILED=1; fi
}

# ------------------------------------------------------------------------------------------ 1) official
official() {
    local dst="$OUT/resmi_calistir_temiz" clone cikti rc=0 head
    clone="$(mktemp -d "$CLONE_BASE/tiny-aero-temiz.XXXXXX")" || { echo "HATA: $CLONE_BASE altında geçici klasör açılamadı"; return 1; }
    # calistir.py output (with its venv work copy) goes to /tmp: outside the team folder and off the 2 GB /home quota
    cikti="$(mktemp -d "${TMPDIR:-/tmp}/tiny-aero-calistir.XXXXXX")" || { rm -rf "$clone"; return 1; }
    if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
        chown "$SUDO_USER" "$clone" 2>/dev/null || true
    fi
    echo "klon        : $URL ($BRANCH) -> geçici klasör"
    # blobless clone: full history (calistir.py reads 'git log -- .'), file contents fetched on checkout
    if ! as_operator git clone -q --filter=blob:none --branch "$BRANCH" "$URL" "$clone/repo" 2>"$clone/clone.err"; then
        rm -rf "$clone/repo"
        as_operator git clone -q --branch "$BRANCH" "$URL" "$clone/repo" 2>"$clone/clone.err" || {
            echo "HATA: klonlanamadı: $(tail -1 "$clone/clone.err")"; rm -rf "$clone" "$cikti"; return 1; }
    fi
    head="$(git -c safe.directory='*' -C "$clone/repo" rev-parse HEAD)"
    echo "commit      : $head"
    rm -rf "$dst"; mkdir -p "$dst"
    [ -d "$clone/repo/takimlar/$TEAM" ] || { echo "HATA: klonda takimlar/$TEAM yok"; rm -rf "$clone" "$cikti"; return 1; }
    echo "== kontrol.py"
    (cd "$clone/repo" && "$PY" olcum/kontrol.py --takim "$TEAM") > "$dst/kontrol.txt" 2>&1 || rc=$?
    cat "$dst/kontrol.txt"
    echo "== calistir.py (root, internetsiz; çıktı takım klasörünün dışında)"
    # root reading an operator-owned clone: git would refuse it ("dubious ownership") and calistir.py would
    # record commit=null; command-line level safe.directory is the documented way to allow it
    (cd "$clone/repo" && env GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*' \
        "$PY" olcum/calistir.py --takim "$TEAM" --cikti "$cikti") 2>&1 | tee "$dst/calistir_konsol.txt"
    local crc="${PIPESTATUS[0]}"
    [ "$crc" -ne 0 ] && rc="$crc"
    (cd "$cikti" && find . \( -name '*.json' -o -name '*.csv' -o -name '*.log' -o -name '*.txt' \) -not -path './.calisma/*' -print) \
        | while read -r f; do mkdir -p "$dst/$(dirname "$f")"; cp "$cikti/$f" "$dst/$f"; done
    "$PY" - "$dst" "$head" "$URL" "$BRANCH" "$TEAM" > "$dst/temiz_calistirma.json" <<'EOF' || rc=1
import json, sys
from pathlib import Path
dst, head, url, branch, team = sys.argv[1:6]
p = Path(dst) / "ozet.json"
t = {}
if p.is_file():
    o = json.loads(p.read_text(encoding="utf-8"))
    t = next((x for x in o.get("takimlar", []) if x.get("takim") == team), {})
    # calistir.py records the board host name (platform.node()); it never reaches an archived file
    if isinstance(o.get("ortam"), dict) and "makine" in o["ortam"]:
        o["ortam"]["makine"] = "<kaldirildi>"
        p.write_text(json.dumps(o, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
s = t.get("sonuc") or {}
print(json.dumps({
    "kaynak_depo": url, "dal": branch, "klon_commit": head,
    "calistir_commit": t.get("commit"), "commit_disi_degisiklik": t.get("commit_disi_degisiklik"),
    "durum": t.get("durum"), "hata": t.get("hata"), "metrik_adi": s.get("metrik_adi"),
    "metrik_degeri": s.get("metrik_degeri"), "tidl_aktif": (s.get("ek_metrikler") or {}).get("tidl_aktif"),
    "temiz": t.get("durum") == "basarili" and t.get("commit_disi_degisiklik") is False,
    "not": "ozet.json içindeki ortam.makine (kartın ana makine adı) arşivlenirken '<kaldirildi>' yapıldı",
}, ensure_ascii=False, indent=1))
EOF
    local home_pair=()
    [ "${#OPHOME}" -gt 1 ] && home_pair=("$OPHOME" "~")
    scrub "$dst" "$clone/repo" "<temiz_klon>" "$clone" "<temiz_klon_ust>" "$cikti" "<cikti>" ${home_pair[@]+"${home_pair[@]}"}
    if [ "$KEEP" -eq 1 ]; then echo "saklandı    : $clone (klon), $cikti (calistir.py çıktısı)"
    else rm -rf "$clone" "$cikti"; fi
    cat "$dst/temiz_calistirma.json"
    "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("durum") == "basarili" else 3)' \
        "$dst/temiz_calistirma.json" || { [ "$rc" -eq 0 ] && rc=3; }
    return "$rc"
}

# ------------------------------------------------------------------------------------------ 2) FIFO soak
soak() {
    local dst="$OUT/dayaniklilik_fifo" be=tidl rc=0
    [ "$DRY" -eq 1 ] && be=cpu
    rm -rf "$dst"; mkdir -p "$dst"
    echo "kart masada hareketsiz; $SOAK_S s canlı izleme, arka uç $be, IMU okuma modu fifo"
    "$PY" -m tiny_aero live --backend "$be" --seconds "$SOAK_S" --quiet --imu-read-mode fifo \
        --log "$dst/live_fifo.jsonl" > "$dst/konsol.txt" 2>&1 || rc=$?
    tail -3 "$dst/konsol.txt"
    if [ ! -s "$dst/live_fifo.jsonl" ]; then
        echo "HATA: kayıt boş (kod $rc)"; [ "$rc" -eq 0 ] && rc=1; return "$rc"
    fi
    "$PY" "$HERE/training/soak_summary.py" "$dst/live_fifo.jsonl" "$dst/ozet.json" > "$dst/ozet_konsol.txt" 2>&1 || rc=$?
    # the same metrics from both RAW logs (this run and the committed 2026-12-11 poll-mode soak)
    "$PY" - "$dst" "$HERE/benchmarks/o1_2026-12-11/dayaniklilik_15dk/live_tidl_15dk.jsonl.gz" "$DRY" > "$dst/karsilastirma.json" <<'EOF' || rc=$?
import collections, gzip, json, sys
from pathlib import Path
import numpy as np
dst, ref, dry = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "1"
NON_ALARM = ("normal", "idle", "unknown")


def records(path: Path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            try:
                d = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict):
                yield d


def metrics(path: Path) -> dict:
    wins, events, summary = [], [], {}
    for d in records(path):
        k = d.get("kind")
        if k == "window":
            wins.append(d)
        elif k == "event":
            events.append(d)
        elif k == "summary":
            summary = d
    n = len(wins)
    invalid = [w for w in wins if not w.get("valid")]
    lat = [w["latency_ms"] for w in wins if isinstance(w.get("latency_ms"), (int, float))]
    samples, elapsed = summary.get("samples"), summary.get("elapsed_s")
    return {"pencere": n, "gecersiz_pencere": len(invalid), "gecersiz_oran": len(invalid) / n if n else None,
            "gecersiz_nedenleri": dict(collections.Counter(i for w in invalid for i in w.get("issues") or [])),
            "etkin_ornekleme_hz": samples / elapsed if samples and elapsed else None,
            # a false alarm on a still board = a VALID window labelled as an anomaly class
            "gecerli_pencerede_alarm_etiketi": sum(1 for w in wins if w.get("valid")
                                                   and w.get("predicted") not in NON_ALARM),
            "anomaly_durumuna_gecis": sum(1 for e in events if e.get("state") == "ANOMALY"),
            "cikarim_ort_ms": float(np.mean(lat)) if lat else None,
            "cikarim_p99_ms": float(np.percentile(lat, 99)) if lat else None,
            "tepe_bellek_mb": summary.get("peak_rss_mb"), "sure_s": elapsed,
            "kaynak": wins[0].get("source") if wins else None, "arka_uc": wins[0].get("backend") if wins else None,
            "ozet_kaydi_var": bool(summary)}


konsol = (dst / "konsol.txt").read_text(encoding="utf-8", errors="replace")
out = {"fifo": metrics(dst / "live_fifo.jsonl"),
       "fifo_okuma_modu_kullanildi": "IMU read mode: fifo" in konsol,
       "kuru_calistirma": dry}
if ref.is_file():
    out["poll_2026_12_11"] = metrics(ref)
    out["poll_kaynak"] = "benchmarks/o1_2026-12-11/dayaniklilik_15dk/live_tidl_15dk.jsonl.gz"
out["yontem_notu"] = ("İki sütun da ham kayıtlardan bu betikle aynı yöntemle yeniden hesaplandı: süre = "
                     "summary kaydındaki elapsed_s, p99 = pencere latency_ms değerlerinin numpy yüzdeliği. "
                     "Bu yüzden poll (2026-12-11) sütunu, o klasördeki ozet.json/README ile son basamakta "
                     "farklı olabilir (ör. süre 907,5 / 907,2 s); bu bir çelişki değil, hesap yöntemi farkıdır.")
if dry:
    out["uyari"] = "KURU ÇALIŞTIRMA: simüle IMU, CPU; O1 sonucu DEĞİLDİR"
print(json.dumps(out, ensure_ascii=False, indent=1))
EOF
    gzip -f "$dst/live_fifo.jsonl"
    cat "$dst/karsilastirma.json"
    return "$rc"
}

# ------------------------------------------------------------------------------------------ 3) accelerator
perf() {
    local dst="$OUT/tidl_perf" rc=0
    mkdir -p "$dst"
    # shellcheck disable=SC2086
    "$PY" "$HERE/scripts/tidl_perf.py" --out "$dst/tidl_perf.json" ${TINY_AERO_PERF_ARGS:-} > "$dst/konsol.txt" 2>&1 || rc=$?
    grep '^\[tidl_perf\]' "$dst/konsol.txt" | tail -4
    return "$rc"
}

echo "== tiny-aero kart oturumu $DAY ($([ "$DRY" -eq 1 ] && echo 'KURU ÇALIŞTIRMA: simüle IMU, CPU' || echo 'gerçek kart'))"
echo "çıktı       : ${OUT#"$HERE"/}"
[ "$DO_OFFICIAL" -eq 1 ] && step "temiz klonda resmî kontrol.py + calistir.py" official
[ "$DO_SOAK" -eq 1 ] && step "FIFO okuma modu dayanıklılık testi ($SOAK_S s)" soak
[ "$DO_PERF" -eq 1 ] && step "hızlandırıcı ölçümü (tidl_perf.py)" perf
[ "${#STEPS[@]}" -gt 0 ] || { echo "HATA: tüm adımlar atlandı"; exit 2; }

# every archived text file, not only the official step: absolute paths (operator home, team folder) never
# reach a file meant for benchmarks/ (tidl_perf console, TIDL/EP error text, soak console)
SCRUB_PAIRS=("$HERE" "<takim>")
[ "${#OPHOME}" -gt 1 ] && SCRUB_PAIRS+=("$OPHOME" "~")
scrub "$OUT" "${SCRUB_PAIRS[@]}" || echo "UYARI: yol temizliği başarısız"

{
    echo "# Kart oturumu ölçümleri ($DAY)"
    echo
    if [ "$DRY" -eq 1 ]; then
        echo "**KURU ÇALIŞTIRMA: simüle IMU ve CPU; bu klasör O1 doğrulaması DEĞİLDİR.**"
    else
        echo "Bu klasördeki dosyalar \`scripts/board_session.sh\` ile üretildi. Kartın kimliği ve Edge AI sürümleri"
        echo "her alt klasörün kendi kaydındadır (\`resmi_calistir_temiz/ozet.json\` → \`ortam\`, \`tidl_perf/tidl_perf.json\` → \`ortam\`;"
        echo "kartın ana makine adı ve mutlak yollar arşivlenmeden önce kaldırılır)."
    fi
    echo
    echo "| Adım | Durum |"
    echo "|---|---|"
    printf '%s\n' "${STEPS[@]}"
    echo
    "$PY" - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])


def load(rel):
    p = out / rel
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except json.JSONDecodeError:
        return None


def f(x, nd=3):
    return "-" if not isinstance(x, (int, float)) else f"{x:.{nd}f}"


t = load("resmi_calistir_temiz/temiz_calistirma.json")
if t:
    print("## Temiz resmî çalıştırma (`resmi_calistir_temiz/`)\n")
    print(f"- durum: **{t.get('durum')}**, {t.get('metrik_adi')} = {t.get('metrik_degeri')}, tidl_aktif = {t.get('tidl_aktif')}")
    print(f"- klon commit: `{t.get('klon_commit')}`; calistir.py commit: `{t.get('calistir_commit')}`; "
          f"commit_disi_degisiklik: {t.get('commit_disi_degisiklik')}\n")
k = load("dayaniklilik_fifo/karsilastirma.json")
if k:
    print("## FIFO okuma modu dayanıklılık testi (`dayaniklilik_fifo/`)\n")
    print("| | FIFO (bu oturum) | poll (2026-12-11) |\n|---|---|---|")
    a, b = k.get("fifo") or {}, k.get("poll_2026_12_11") or {}
    rows = [("Pencere", "pencere", 0), ("Geçersiz pencere", "gecersiz_pencere", 0), ("Geçersiz oran", "gecersiz_oran", 4),
            ("Etkin örnekleme (Hz)", "etkin_ornekleme_hz", 1),
            ("Geçerli pencerede alarm etiketi (yanlış alarm)", "gecerli_pencerede_alarm_etiketi", 0),
            ("ANOMALY durumuna geçiş", "anomaly_durumuna_gecis", 0), ("Çıkarım ort. (ms)", "cikarim_ort_ms", 3),
            ("Çıkarım p99 (ms)", "cikarim_p99_ms", 3), ("Tepe bellek (MB)", "tepe_bellek_mb", 1), ("Süre (s)", "sure_s", 1)]
    for name, key, nd in rows:
        print(f"| {name} | {f(a.get(key), nd)} | {f(b.get(key), nd)} |")
    print(f"\nFIFO modu kayıtta doğrulandı (konsol satırı): {k.get('fifo_okuma_modu_kullanildi')}\n")
    if k.get("yontem_notu"):
        print(f"Not: {k['yontem_notu']}\n")
p = load("tidl_perf/tidl_perf.json")
if p:
    print("## Hızlandırıcı ölçümü (`tidl_perf/tidl_perf.json`)\n")
    print("| Arka uç | Koşul | p50 (ms) | p99 (ms) | std (ms) | süreç CPU / çağrı (ms) |\n|---|---|---|---|---|---|")
    for be, r in (p.get("arka_uclar") or {}).items():
        if r.get("durum") != "olculdu":
            print(f"| {be.upper()} | {r.get('durum')}: {r.get('neden')} | | | | |")
            continue
        for cond, label in (("bosta", "boşta"), ("yuk_altinda", "meşgul çekirdekler")):
            c = r.get(cond) or {}
            if "p50_ms" in c:
                print(f"| {be.upper()} | {label} | {f(c['p50_ms'])} | {f(c['p99_ms'])} | {f(c['std_ms'])} | "
                      f"{f(c.get('process_cpu_ms_per_run'))} |")
    print(f"\nO1 TIDL ölçümü: {p.get('o1_tidl_olcumu')}" + (f" — {p['uyari']}" if p.get("uyari") else "") + "\n")
EOF
} > "$OUT/OZET.md"
if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
    chown -R "$SUDO_USER" "$OUT" 2>/dev/null || true
fi
echo
cat "$OUT/OZET.md"
echo "çıktılar: ${OUT#"$HERE"/}"
echo "kopyalama: tar czf ~/oturum_$DAY.tar.gz -C \"$(dirname "$OUT")\" \"$(basename "$OUT")\""
exit "$FAILED"
