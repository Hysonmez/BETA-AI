#!/usr/bin/env bash
# Kart paketinin donanimsiz testi. Paket PC TIDL emulasyonunda, sahte remoteproc ve dmesg kaydiyla calisir.
# Karta baglanmaz; reboot, remoteproc ve IPC islemi yoktur.
# docker run --rm -v <tidl-derleme>:/is:ro -v <paket-cozum>:/pc:ro -v <cikti>:/cikti -v <bu klasor>:/test:ro \
#   tidl-derle:11_00_06_00 bash /test/kart_disi_test.sh <paket_sha256>
set -u
BEKLENEN=${1:?paket sha256}
pip3 install -q --force-reinstall --no-deps \
  https://software-dl.ti.com/jacinto7/esd/tidl-tools/11_00_00_00/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl 2>&1 \
  | grep -v "Running pip as"
T=/tmp/kt
rm -rf "$T" && mkdir -p "$T/bin"
OZ=/cikti/test_ozet.txt
: > "$OZ"
not() { echo "$*" | tee -a "$OZ"; }

cat > "$T/ortam" << 'EOF'
export TIDL_TOOLS_PATH=/is/tools_11_00_00_00/tidl_tools
export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH
EOF
rproc() {
  rm -rf "$1"
  local i=0 ad durum
  for ad in 7e000000.dsp 7e200000.dsp 78400000.r5f; do
    mkdir -p "$1/remoteproc$i"
    echo "$ad" > "$1/remoteproc$i/name"
    echo "fw$i" > "$1/remoteproc$i/firmware"
    durum=running
    [ "$i" = 1 ] && [ -n "${2:-}" ] && durum=$2
    echo "$durum" > "$1/remoteproc$i/state"
    i=$((i + 1))
  done
}
rproc "$T/rp"
rproc "$T/rp_kapali" offline
printf '[    1.0] remoteproc remoteproc0: Booting fw image j722s-c71_0-fw\n' > "$T/dmesg_temiz"
cp "$T/dmesg_temiz" "$T/dmesg_kirli"
printf '[ 900.0] omap-mailbox 29000000.mailbox: failed to send mailbox message\n' >> "$T/dmesg_kirli"
# SAHTE_D_P=1: "ps -p" sorgusu sureci D durumunda gosterir (sonlanmayan surec benzetimi).
# SAHTE_D_PASIF=1: "ps -eo pid=,stat=,args=" listesine bir cekirdek is parcacigi ve bir kullanici sureci D olarak eklenir.
cat > "$T/bin/ps" << 'EOF'
#!/bin/bash
if [ "${SAHTE_D_P:-0}" = 1 ] && [[ " $* " == *" -p "* ]]; then
  case "$*" in *wchan*) echo "D    rpmsg_eptdev_read" ;; *) echo "D" ;; esac
  exit 0
fi
/usr/bin/ps "$@"
r=$?
if [ "${SAHTE_D_PASIF:-0}" = 1 ] && [ "$*" = "-eo pid=,stat=,args=" ]; then
  echo "99998 D    [kworker/0:1+events]"
  echo "99999 D    python3 takili_sahte.py"
fi
exit $r
EOF
chmod +x "$T/bin/ps"

not "=== paket"
(cd /pc && echo "$BEKLENEN  o1-tidl-cozum.tar.gz" | sha256sum -c -) | tee -a "$OZ"
mkdir -p "$T/ref" && tar -xzf /pc/o1-tidl-cozum.tar.gz -C "$T/ref"
(cd "$T/ref/o1-tidl-cozum" && sha256sum -c MANIFEST.sha256 --quiet && echo "MANIFEST OK $(wc -l < MANIFEST.sha256) dosya") | tee -a "$OZ"
(cd "$T/ref/o1-tidl-cozum" && bash -n calistir.sh && bash -n 00_pasif_durum.sh \
  && python3 -m py_compile tidl_tek.py v19_olc.py v19_karsilastir.py && echo "bash -n ve py_compile OK") | tee -a "$OZ"
rm -rf "$T/ref/o1-tidl-cozum/__pycache__"

# Zoo modeli kartta. PC'de yerine V19 aday_a konur; yalniz G1/G4 akisini sinar.
mkdir -p "$T/zoo/model"
cp "$T/ref/o1-tidl-cozum/model/v19_best_sekilli.onnx" "$T/zoo/model/yolox_nano_lite_416x416_20220214_model.onnx"
cp -r "$T/ref/o1-tidl-cozum/aday_a" "$T/zoo/artifacts"

ac() {
  rm -rf "$T/$1" && mkdir -p "$T/$1" && tar -xzf /pc/o1-tidl-cozum.tar.gz -C "$T/$1"
  echo "$T/$1/o1-tidl-cozum"
}
manifest() {
  (cd "$1" && find . -type f ! -name MANIFEST.sha256 ! -path './sonuc/*' -printf '%P\0' | sort -z | xargs -0 sha256sum > MANIFEST.sha256)
}
kos() {
  local p=$1
  shift
  env PATH="$T/bin:$PATH" ZOO="$T/zoo" O1_ORTAM="$T/ortam" O1_RPROC="${RP:-$T/rp}" O1_DMESG="cat ${DM:-$T/dmesg_temiz}" \
    bash "$p/calistir.sh" "$@" > "$p.cikti" 2>&1
}
son_kosu() { ls -d "$1"/sonuc/*/ 2>/dev/null | sort | tail -n1; }
denetle() {
  local ad=$1 p=$2 kod=$3 beklenen_kod=$4 beklenen_karar=$5 isaret=$6 r karar
  r=$(son_kosu "$p")
  karar=$(head -n1 "$r/karar.txt" 2>/dev/null || echo "-")
  local i=yok
  [ -n "$r" ] && [ -e "$r/c7x_is_gonderildi" ] && i=var
  if [ "$kod" = "$beklenen_kod" ] && [[ "$karar" == "$beklenen_karar"* ]] && [ "$i" = "$isaret" ]; then
    not "GECTI $ad cikis=$kod karar=\"$karar\" c7x_is=$i"
  else
    not "KALDI $ad cikis=$kod (beklenen $beklenen_kod) karar=\"$karar\" (beklenen $beklenen_karar) c7x_is=$i (beklenen $isaret)"
  fi
  if [ -n "$r" ]; then
    mkdir -p "/cikti/$ad"
    (cd "$r" && find . -type f ! -name '*.npz' ! -name 'ort_profil*' -printf '%P\0' | xargs -0 -r cp --parents -t "/cikti/$ad")
  fi
  cp "$p.cikti" "/cikti/$ad/konsol.txt" 2> /dev/null || { mkdir -p "/cikti/$ad" && cp "$p.cikti" "/cikti/$ad/konsol.txt"; }
}

not "=== T01 arguman denetimi"
p=$(ac t01)
kos "$p" aday_c 2; k1=$?
kos "$p" aday_a 3; k2=$?
if [ $k1 = 2 ] && [ $k2 = 2 ] && [ ! -d "$p/sonuc" ]; then not "GECTI T01 aday_c=$k1 cekirdek3=$k2 sonuc klasoru yok"; else not "KALDI T01 $k1 $k2"; fi

not "=== T02 paket butunlugu bozuk"
p=$(ac t02)
echo "# degisti" >> "$p/v19_olc.py"
kos "$p" aday_a 2
denetle T02_butunluk "$p" $? 1 PAKET_BUTUNLUK_HATASI yok

not "=== T03 G0 dmesg mailbox hatasi"
p=$(ac t03)
DM=$T/dmesg_kirli kos "$p" aday_a 2
denetle T03_g0_mailbox "$p" $? 1 G0_BASARISIZ yok
grep -h '^mailbox_hata' "/cikti/T03_g0_mailbox/pasif_once/durum.txt" | tee -a "$OZ"

not "=== T04 G0 C7x_2 running degil"
p=$(ac t04)
RP=$T/rp_kapali kos "$p" aday_a 2
denetle T04_g0_rproc "$p" $? 1 "G0_BASARISIZ: iki C7x" yok

not "=== T05 G0 kullanici sureci D durumunda (cekirdek is parcacigi sayilmaz)"
p=$(ac t05)
SAHTE_D_PASIF=1 kos "$p" aday_a 2
denetle T05_g0_d_durumu "$p" $? 1 G0_BASARISIZ yok
grep -h '^d_durumu' "/cikti/T05_g0_d_durumu/pasif_once/durum.txt" | tee -a "$OZ"

not "=== T06 ayni acilis: onceki kosu BASARILI ise engel yok, baska acilis kaydi engel degil"
p=$(ac t06)
mkdir -p "$p/sonuc/00000000-000000-aday_a-c2" "$p/sonuc/00000000-000001-aday_a-c2"
cat /proc/sys/kernel/random/boot_id > "$p/sonuc/00000000-000000-aday_a-c2/boot_id.txt"
touch "$p/sonuc/00000000-000000-aday_a-c2/c7x_is_gonderildi"
echo BASARILI > "$p/sonuc/00000000-000000-aday_a-c2/karar.txt"
echo "baska-acilis" > "$p/sonuc/00000000-000001-aday_a-c2/boot_id.txt"
touch "$p/sonuc/00000000-000001-aday_a-c2/c7x_is_gonderildi"
DM=$T/dmesg_kirli kos "$p" aday_a 2
denetle T06_engel_yok "$p" $? 1 G0_BASARISIZ yok

not "=== T07 CPU donusu: aday_b allowedNode.txt alt graf 0 (TIDL'de hicbir dugum yok)"
p=$(ac t07)
printf '0\n' > "$p/aday_b/allowedNode.txt"
manifest "$p"
kos "$p" aday_b 2
denetle T07_cpu_donusu "$p" $? 1 G2_BASARISIZ var
r=$(son_kosu "$p")
python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('T07 g2 tidl_aktif', d.get('tidl_aktif'), d.get('tidl_dogrulama'), 'profil', d.get('profil_dugum_saglayici'))" \
  "$r/g2_tek/olcum_tidl.json" 2>&1 | tee -a "$OZ"
grep -h '^g2 cikis' "$p.cikti" | tee -a "$OZ"

not "=== T08 ayni acilista basarisiz kosudan sonra tekrar engeli"
kos "$p" aday_a 2
denetle T08_ayni_acilis_engeli "$p" $? 1 AYNI_ACILIS_ENGELI yok
[ -e "$(son_kosu "$p")/g1_zoo.log" ] && not "KALDI T08 G1 calisti" || not "GECTI T08 G1 calismadi"

not "=== T09/T10 sure asimi: TERM yok sayilir (KILL ile biter) ve KILL sonrasi D durumu benzetimi"
p9=$(ac t09)
p10=$(ac t10)
for p in "$p9" "$p10"; do
  cat > "$p/tidl_tek.py" << 'EOF'
import signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
print("[adim 0.0s] takili sahte surec, TERM yok sayilir", flush=True)
time.sleep(3600)
EOF
  manifest "$p"
done
b9=$(date +%s)
kos "$p9" aday_a 2 &
j9=$!
SAHTE_D_P=1 kos "$p10" aday_a 2 &
j10=$!
wait $j9; k9=$?; s9=$(($(date +%s) - b9))
wait $j10; k10=$?; s10=$(($(date +%s) - b9))
denetle T09_sure_asimi_kill "$p9" $k9 1 G1_BASARISIZ var
l9=/cikti/T09_sure_asimi_kill/g1_zoo.log
grep -h -E 'SURE_ASIMI|SUREC_KALDI' "$l9" | tee -a "$OZ"
if grep -q SURE_ASIMI "$l9" && ! grep -q SUREC_KALDI "$l9" && ! pgrep -f "$p9/tidl_tek.py" > /dev/null \
  && [ "$s9" -ge 140 ] && [ "$s9" -le 200 ]; then
  not "GECTI T09 TERM yok sayildi, KILL ile sonlandi, toplam ${s9}s (120 + 20 s TERM beklemesi)"
else
  not "KALDI T09 sure ${s9}s"
fi
denetle T10_surec_kaldi "$p10" $k10 1 G1_BASARISIZ var
grep -h -E 'SURE_ASIMI|SUREC_KALDI' "/cikti/T10_surec_kaldi/g1_zoo.log" | tee -a "$OZ"
if [ -s "$(son_kosu "$p10")/kalan_surecler.txt" ] && grep -q SUREC_KALDI "/cikti/T10_surec_kaldi/g1_zoo.log" && [ "$s10" -le 220 ]; then
  not "GECTI T10 kalan_surecler.txt yazildi, betik beklemeden bitti: ${s10}s"
else
  not "KALDI T10 kalan_surecler.txt veya SUREC_KALDI yok, sure ${s10}s"
fi
grep -h 'Sonlanmayan' "$p10.cikti" | tee -a "$OZ"

not "=== T11 tam akis aday_a C7x_2 (PC emulasyonu)"
p=$(ac t11)
b=$(date +%s)
kos "$p" aday_a 2
k=$?
not "T11 sure $(($(date +%s) - b))s"
denetle T11_tam_akis "$p" $k 0 BASARILI var
grep -h -E '^(g1_zoo|g4_zoo|g2|cpu) cikis|tidl_dogrulama|^zoo p95|^(test-seti|kutu-test-seti):|^bellek' "$p.cikti" | tee -a "$OZ"
r=$(son_kosu "$p")
python3 - "$r" << 'EOF' | tee -a "$OZ"
import json, sys
from pathlib import Path
r = Path(sys.argv[1])
for mod in ("cpu", "tidl"):
    d = json.loads((r / "g3_{0}/olcum_{0}.json".format(mod)).read_text())
    for ad, s in d["setler"].items():
        print("T11 {0} {1}: n={2} F1={3:.5f} dogru/fazla/kacan={4}/{5}/{6} fps_uctan={7:.2f} uctan_p95_ms={8:.1f} model_p95_ms={9:.1f}".format(
            mod, ad, s["ornek"], s["kutu_f1"], s["dogru"], s["fazla"], s["kacan"], s["fps_uctan"], s["uctan_p95_ms"], s["model_p95_ms"]))
    print("T11 {0} olcum_yolu={1} ek_model_cagrisi={2} VmHWM_MiB={3:.1f} tidl_aktif={4} tidl_dogrulama={5}".format(
        mod, d["uctan_olcumu"], d.get("tespit_ek_model_cagrisi"), d["vm_son"]["VmHWM"] / 2 ** 20, d.get("tidl_aktif"),
        d.get("tidl_dogrulama")))
c = json.loads((r / "g3_cpu/olcum_cpu.json").read_text())["setler"]["kutu-test-seti"]
juri = (1296, 2, 1)
print("{0} T13 CPU tespit() juri ciktisiyla ayni: dogru/fazla/kacan {1} beklenen {2} (degerlendir.py F1 0.99884)".format(
    "GECTI" if (c["dogru"], c["fazla"], c["kacan"]) == juri else "KALDI", (c["dogru"], c["fazla"], c["kacan"]), juri))
EOF

not "=== T12 v19_karsilastir CPU donusunu ve mod karisikligini reddeder"
cp -r "$r/g3_tidl" "$T/sahte_tidl"
python3 - "$T/sahte_tidl/olcum_tidl.json" << 'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
d["tidl_aktif"] = False
json.dump(d, open(sys.argv[1], "w"))
EOF
python3 "$p/v19_karsilastir.py" "$r/g3_cpu" "$T/sahte_tidl" "$T/x.json" > "$T/t12a" 2>&1; ka=$?
python3 "$p/v19_karsilastir.py" "$r/g3_tidl" "$r/g3_tidl" "$T/y.json" > "$T/t12b" 2>&1; kb=$?
if [ $ka != 0 ] && [ $kb != 0 ] && [ ! -e "$T/x.json" ] && [ ! -e "$T/y.json" ]; then
  not "GECTI T12 tidl_aktif=false cikis=$ka ($(tail -n1 "$T/t12a")); cpu yerine tidl cikis=$kb ($(tail -n1 "$T/t12b"))"
else
  not "KALDI T12 $ka $kb"
fi
not "=== bitti"
grep -c '^GECTI' "$OZ" | xargs echo "GECTI sayisi:" | tee -a "$OZ"
grep -c '^KALDI' "$OZ" | xargs echo "KALDI sayisi:" | tee -a "$OZ"
