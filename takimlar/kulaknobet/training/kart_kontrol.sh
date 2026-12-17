#!/usr/bin/env bash
# Board gate on the T3-GEM-O1 in one go (PERSEMBE §1-§5 + latency + optional hall calibration). Run as ROOT.
# Normally started by the PC script staging/_wsl/kart_hazirla.sh, which copies everything into $GELEN first:
#   sudo bash kart_kontrol.sh --gelen ~/kn_kurulum [--repo /root/challenge-01] [--kayit ~/kn_kurulum/kayit]
# $GELEN holds: kn.bundle (git bundle) and/or kn_repo.tar.gz (git archive), referans_tahminler.csv + referans_sonuc.json
# (PC host-emulation predictions/result of the same model), beklenen_baslik.txt (net.bin header hex from the compile summary).
# Results: $GELEN/sonuc/ (kart_kontrol.log, ozet.txt, kart_gecikme.json, jury outputs, prediction comparison).
# Never deletes: an existing repo folder is moved to <repo>.onceki-<timestamp>.
set -uo pipefail
GELEN="" REPO=/root/challenge-01 KAYIT="" DAL=kulaknobet
while [ $# -gt 0 ]; do
    case "$1" in
        --gelen) GELEN="$2"; shift 2 ;;
        --repo) REPO="$2"; shift 2 ;;
        --kayit) KAYIT="$2"; shift 2 ;;
        --dal) DAL="$2"; shift 2 ;;
        *) echo "unknown argument: $1"; exit 2 ;;
    esac
done
[ -n "$GELEN" ] && [ -d "$GELEN" ] || { echo "--gelen <folder from kart_hazirla.sh> required"; exit 2; }
[ "$(id -u)" -eq 0 ] || { echo "run as root (sudo bash $0 ...)"; exit 2; }
GELEN=$(cd "$GELEN" && pwd)
SON="$GELEN/sonuc"; mkdir -p "$SON"
LOG="$SON/kart_kontrol.log"; OZET="$SON/ozet.txt"; : > "$OZET"
exec > >(tee -a "$LOG") 2>&1
adim() { echo; echo "==================== $* ($(date +%T))"; }
sonuc() { printf '%-34s %s\n' "$1" "$2" | tee -a "$OZET"; }

adim "0. environment"
if [ -f /opt/t3-edgeai-env ]; then
    # shellcheck disable=SC1091
    source /opt/t3-edgeai-env; sonuc "edgeai env" "loaded"
else
    sonuc "edgeai env" "FAIL /opt/t3-edgeai-env missing (t3-gem-o1-edgeai not installed?)"
fi
grep PRETTY /etc/os-release; uname -a
dpkg -l 2>/dev/null | grep -iE "t3-gem-o1-edgeai|t3-onnxruntime|arm-tidl|edgeai" | awk '{print $2, $3}'
grep -h overlays /boot/uEnv.txt 2>/dev/null
grep -q "k3-am67a-t3-gem-o1-edgeai-apps" /boot/uEnv.txt 2>/dev/null && sonuc "edgeai overlay" "OK" || sonuc "edgeai overlay" "FAIL/unknown (check /boot/uEnv.txt)"
dmesg 2>/dev/null | grep -i c7x | tail -3
nproc; free -m | head -2; df -h / | tail -1
PROV=$(python3 -c "import onnxruntime as o; print(o.__file__, o.__version__, o.get_available_providers())" 2>&1)
echo "$PROV"; python3 -c "import numpy; print('numpy', numpy.__version__)"
echo "$PROV" | grep -q TIDLExecutionProvider && sonuc "TIDL provider available" "OK" || sonuc "TIDL provider available" "FAIL"
which git arecord amixer gpioinfo unshare ip 2>&1 | sed 's/^/  /'
# the jury venv (calistir.py: python3 -m venv --system-site-packages --without-pip) must see numpy, or
# degerlendir.py crashes and still writes a "valid" sonuc.json with metric 0 (seen in the 17 Dec WSL rehearsal)
JV=$(mktemp -d)
if python3 -m venv --system-site-packages --without-pip "$JV/v" 2>/dev/null; then
    if "$JV/v/bin/python3" -c "import numpy; print('jury-venv numpy', numpy.__version__, numpy.__file__)"; then
        sonuc "numpy in a jury-style venv" "OK"
    else
        NV=$(python3 -c "import numpy; print(numpy.__version__)" 2>/dev/null || echo "?")
        sonuc "numpy in a jury-style venv" "FAIL -> add 'numpy==$NV' to requirements.txt, commit, rerun kart_hazirla.sh"
    fi
    if "$JV/v/bin/python3" -c "import onnxruntime as o; print('jury-venv onnxruntime', o.__file__, o.get_available_providers())"; then
        sonuc "TI onnxruntime in jury venv" "OK"
    else
        sonuc "TI onnxruntime in jury venv" "FAIL (system t3-onnxruntime not visible; NEVER pip-install onnxruntime)"
    fi
else
    sonuc "jury-style venv" "FAIL python3 -m venv (python3-venv missing?)"
fi
rm -rf "$JV"

adim "1. fresh repo from the PC (jury-like)"
if [ -e "$REPO" ]; then
    ESKI="$REPO.onceki-$(date +%Y%m%d-%H%M%S)"; mv "$REPO" "$ESKI"; echo "existing $REPO moved to $ESKI"
fi
if command -v git >/dev/null && [ -f "$GELEN/kn.bundle" ]; then
    git clone -q -b "$DAL" "$GELEN/kn.bundle" "$REPO" && sonuc "repo" "git clone of bundle ($(git -C "$REPO" log -1 --format=%h))"
elif [ -f "$GELEN/kn_repo.tar.gz" ]; then
    mkdir -p "$REPO" && tar -xzf "$GELEN/kn_repo.tar.gz" -C "$REPO" && sonuc "repo" "extracted tarball (no git on the board)"
else
    sonuc "repo" "FAIL nothing to install"; exit 1
fi
TAKIM="$REPO/takimlar/kulaknobet"
cd "$TAKIM" || exit 1

adim "2. model checksums"
(cd model && sha256sum -c SHA256SUMS) && sonuc "model SHA256SUMS" "OK" || sonuc "model SHA256SUMS" "FAIL"
python3 -c "import json; print('model_kimligi esik', json.load(open('src/esik.json')).get('model_kimligi'), '| norm', json.load(open('src/normalizasyon.json')).get('model_kimligi'))"

adim "3. net.bin header (tools/firmware match; community tip)"
BEK=$(cat "$GELEN/beklenen_baslik.txt" 2>/dev/null || echo "")
BIZ=$(python3 -c "import glob; p=glob.glob('model/tidl_artifacts/*tidl_net.bin'); print(open(p[0],'rb').read(4)[::-1].hex() if p else '')")
python3 - <<'EOF'
import glob
for p in sorted(glob.glob('/opt/model_zoo/**/*tidl_net.bin', recursive=True))[:3]:
    print('model_zoo', p, open(p, 'rb').read(4)[::-1].hex())
EOF
echo "ours $BIZ expected $BEK"
[ -n "$BIZ" ] && [ "$BIZ" = "$BEK" ] && sonuc "net.bin header" "OK $BIZ" || sonuc "net.bin header" "CHECK ours=$BIZ expected=$BEK"

adim "4. TIDL session with our artifacts (compile/runtime compatibility), core_number 1 and 2"
python3 - <<'EOF' && sonuc "TIDL session loads artifacts" "OK" || sonuc "TIDL session loads artifacts" "FAIL (see [cikarim] lines)"
import sys
sys.path.insert(0, 'src')
import numpy as np
from cikarim import Cikarici
ok = True
for core in (1, 2):
    c = Cikarici('model/model.onnx', 'model/tidl_artifacts', cekirdek=core)
    out = c(np.zeros((1, 1, 96, 64), np.float32))
    print('core', core, c.saglayici, 'logits', out)
    ok &= c.tidl_aktif == 1 and np.isfinite(out).all()
    c.kapat()
sys.exit(0 if ok else 1)
EOF

adim "5. per-window latency on the board (TIDL vs CPU)"
python3 training/kart_gecikme.py --n 1000 --cpu-n 200 --rapor "$SON/kart_gecikme.json" 2> "$SON/kart_gecikme.stderr"
RC=$?
[ $RC -eq 0 ] && sonuc "latency test" "OK (kart_gecikme.json)" || sonuc "latency test" "FAIL rc=$RC"

adim "6. jury run: olcum/calistir.py (offline, as root)"
cd "$REPO" || exit 1
T0=$(date +%s)
python3 olcum/calistir.py --takim kulaknobet --sakla
echo "wall $(( $(date +%s) - T0 )) s"
SD=$(ls -td sonuclar/*/ 2>/dev/null | head -1)
if [ -n "$SD" ]; then
    cp -r "$SD" "$SON/jury_sonuclar"
    cat "$SD"/ozet.csv; cat "$SD"/kulaknobet/durum.json 2>/dev/null; cat "$SD"/kulaknobet/cikti/sonuc.json 2>/dev/null
    grep -E "provider in use|TIDL session|WARNING|MISMATCH|configuration|\[sonuc\]|bitti" "$SD"/kulaknobet/calistirma.log
    # "basarili" only means a schema-valid sonuc.json was written (it is, even when evaluation crashed with metric 0):
    # PASS needs samples, TIDL active, consistent config and the same metric as the PC reference
    python3 - "$SD/kulaknobet/durum.json" "$GELEN/referans_sonuc.json" <<'EOF' | tee -a "$OZET"
import json, sys
d = json.load(open(sys.argv[1]))
s = d.get("sonuc") or {}
e = s.get("ek_metrikler") or {}
try:
    ref = json.load(open(sys.argv[2]))["metrik_degeri"]
except OSError:
    ref = None
sorun = []
if d.get("durum") != "basarili":
    sorun.append(f"durum {d.get('durum')}: {d.get('hata')}")
if not s.get("ornek_sayisi"):
    sorun.append("0 samples (evaluation crashed? read calistirma.log)")
if e.get("tidl_aktif") != 1:
    sorun.append("tidl_aktif != 1 (ran on CPU)")
if e.get("yapilandirma_uyumu") != 1:
    sorun.append("yapilandirma_uyumu != 1 (model/esik/normalizasyon ids differ)")
if ref is not None and abs(s.get("metrik_degeri", 0) - ref) > 0.005:
    sorun.append(f"metric {s.get('metrik_degeri')} != PC reference {ref}")
print(f"{'jury run (calistir.py)':34s} {'OK' if not sorun else 'FAIL ' + '; '.join(sorun)}")
print(f"{'  jury numbers':34s} F1 {s.get('metrik_degeri')} n {s.get('ornek_sayisi')} calistirma_sn {d.get('calistirma_sn')} "
      f"(PC TIDL emulation 287-362 s; limit 1800 s) "
      f"gecikme {s.get('gecikme_ort_ms')}/{s.get('gecikme_p95_ms')} ms tidl_hizlanma_x {e.get('tidl_hizlanma_x')}")
EOF
else
    sonuc "jury run (calistir.py)" "FAIL no sonuclar/ folder"
fi

adim "7. same predictions as PC host emulation"
REF="$GELEN/referans_tahminler.csv"; KRT="$SD/kulaknobet/cikti/tahminler.csv"
if [ -f "$REF" ] && [ -f "$KRT" ]; then
    python3 - "$REF" "$KRT" <<'EOF' | tee "$SON/tahmin_karsilastirma.txt"
import csv, sys
a, b = ({r['dosya']: r for r in csv.DictReader(open(f))} for f in sys.argv[1:3])
ortak = sorted(set(a) & set(b))
fark = [k for k in ortak if a[k]['tahmin'] != b[k]['tahmin']]
dl = max(abs(float(a[k]['logit_drone']) - float(b[k]['logit_drone'])) for k in ortak)
print(f"{len(ortak)} windows (pc {len(a)}, board {len(b)}) | decision mismatches: {len(fark)} {fark[:5]} | max |logit diff| {dl:.4g}")
sys.exit(0 if not fark and len(ortak) == len(a) == len(b) else 1)
EOF
    [ "${PIPESTATUS[0]}" -eq 0 ] && sonuc "board = PC emulation" "OK" || sonuc "board = PC emulation" "MISMATCH (see tahmin_karsilastirma.txt)"
else
    sonuc "board = PC emulation" "SKIPPED (no reference or no board predictions)"
fi

if [ -n "$KAYIT" ]; then
    adim "8. hall calibration scored ON THE BOARD (salon_kalibrasyon.py)"
    cd "$TAKIM" || exit 1
    python3 training/salon_kalibrasyon.py skorla --kayit "$KAYIT" --mekan hall-a --cikti "$SON/skorlar_hall_a_kart.csv" \
        && python3 training/salon_kalibrasyon.py analiz --skorlar "$SON/skorlar_hall_a_kart.csv" --esik src/esik.json \
               --rapor "$SON/salon_rapor_kart.json" --yeni-esik "$SON/esik_salon_kart.json" \
        && sonuc "hall calibration (board)" "done (see salon_rapor_kart.json)" || sonuc "hall calibration (board)" "FAIL"
fi

echo; echo "==================== SUMMARY"; cat "$OZET"
echo "results: $SON"
