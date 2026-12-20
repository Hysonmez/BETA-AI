#!/usr/bin/env bash
# Organizator onayli yeniden baslatmadan SONRA calistirilir. Reboot, remoteproc ve IPC mudahalesi yapmaz.
# root: sudo -n env HOME="$HOME" bash calistir.sh [aday] [cekirdek]
#   aday: aday_a (varsayilan, 11_00_00_00 saf 8-bit) | aday_b (dikkat zinciri ARM'da)
#   cekirdek: TIDL core_number, varsayilan 2 (C7x_2). Diger C7x'e dokunulmaz.
# Akis: G0 pasif saglik -> G1 zoo tek cekirdek -> G2 V19 tek goruntu (debug 1) -> G3 CPU/TIDL 341 goruntu
#       -> G4 zoo tekrar -> pasif kayit. Herhangi bir kapida takilma/hata olursa durur; C7x'e yeni is gondermez.
# Ayni acilista C7x'e is gondermis ve basarisiz ya da yarida kalmis bir kosu varsa calismaz.
# ZOO, O1_ORTAM, O1_RPROC ve O1_DMESG yalniz kart disi testte degistirilir.
set -u
P=$(cd "$(dirname "$0")" && pwd)
ADAY=${1:-aday_a}
C=${2:-2}
case "$ADAY" in aday_a | aday_b) ;; *) echo "aday: aday_a | aday_b" >&2; exit 2 ;; esac
case "$C" in 1 | 2) ;; *) echo "cekirdek: 1 | 2" >&2; exit 2 ;; esac
ZOO=${ZOO:-/opt/model_zoo/ONR-OD-8200-yolox-nano-lite-mmdet-coco-416x416}
ZOO_MODEL=$ZOO/model/yolox_nano_lite_416x416_20220214_model.onnx
ZOO_TEKRAR=20
R=$P/sonuc/$(date +%Y%m%d-%H%M%S)-$ADAY-c$C
mkdir -p "$R"
exec > >(tee -a "$R/calistir.log") 2>&1
source "${O1_ORTAM:-/opt/t3-edgeai-env}" >/dev/null 2>&1
export PYTHONDONTWRITEBYTECODE=1
cd "$P"
BOOT=$(cat /proc/sys/kernel/random/boot_id)
echo "$BOOT" > "$R/boot_id.txt"

durum() { bash "$P/00_pasif_durum.sh" "$R/$1"; }
sayi() { grep -E "^$2=" "$R/$1/durum.txt" | cut -d= -f2; }
dur() {
  echo "KARAR: $1"
  echo "$1" > "$R/karar.txt"
  durum pasif_son >/dev/null
  [ -s "$R/kalan_surecler.txt" ] && echo "Sonlanmayan surecler: $(tr '\n' ' ' < "$R/kalan_surecler.txt"). Tekrar oldurmeye calisilmadi."
  if [ -e "$R/c7x_is_gonderildi" ]; then
    echo "C7x'e yeni is gonderilmedi. Bu acilista tekrar kosu engellenir; kurtarma organizator onayli yeniden baslatmayla yapilir."
  fi
  (cd "$R" && find . -type f ! -name sha256.txt | sort | xargs sha256sum > sha256.txt)
  exit 1
}
mailbox_sabit() {
  [ "$(sayi "$1" mailbox_hata)" = "0" ] && [ "$(sayi "$1" rpmsg_timeout)" = "0" ] && [ "$(sayi "$1" d_durumu)" = "0" ]
}
bitti_mi() {
  local s
  s=$(ps -o stat= -p "$1" 2>/dev/null | tr -d ' ')
  [ -z "$s" ] || [ "${s#Z}" != "$s" ]
}
# timeout(1) sonlanmayan (D durumundaki) sureci bekleyip betigi kilitleyebilir; bu sarmalayici beklemez.
sinirli() {
  local sure=$1 log=$2 pid t=0
  shift 2
  setsid "$@" > "$log" 2>&1 < /dev/null &
  pid=$!
  while ! bitti_mi "$pid"; do
    if [ "$t" -ge "$sure" ]; then
      echo "SURE_ASIMI ${sure}s pid=$pid durum=$(ps -o stat=,wchan:32= -p "$pid")" | tee -a "$log"
      kill -TERM -- "-$pid" 2> /dev/null || kill -TERM "$pid" 2> /dev/null
      for _ in $(seq 20); do bitti_mi "$pid" && { wait "$pid" 2> /dev/null; return 124; }; sleep 1; done
      kill -KILL -- "-$pid" 2> /dev/null || kill -KILL "$pid" 2> /dev/null
      for _ in $(seq 10); do bitti_mi "$pid" && { wait "$pid" 2> /dev/null; return 137; }; sleep 1; done
      echo "SUREC_KALDI pid=$pid durum=$(ps -o stat=,wchan:32= -p "$pid")" | tee -a "$log"
      echo "$pid" >> "$R/kalan_surecler.txt"
      return 125
    fi
    sleep 1
    t=$((t + 1))
  done
  wait "$pid"
}
cagrilar() {
  echo "$(grep -c 'In TIDL_subgraphRtInvoke' "$1") $(grep -c 'TIDL_subgraphRtInvoke done' "$1")"
}
tidl_json() {
  python3 - "$1" << 'EOF'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print("tidl_dogrulama", json.dumps(d.get("tidl_dogrulama"), ensure_ascii=False))
sys.exit(0 if d.get("tidl_aktif") is True else 1)
EOF
}
zoo() {
  local ad=$1 k bas son
  sinirli 120 "$R/$ad.log" python3 -u tidl_tek.py --model "$ZOO_MODEL" --artifacts "$ZOO/artifacts" --cekirdek "$C" \
    --debug 1 --tekrar "$ZOO_TEKRAR" --cikti "$R/$ad.json"
  k=$?
  grep '^\[adim' "$R/$ad.log"
  read -r bas son <<< "$(cagrilar "$R/$ad.log")"
  echo "$ad cikis=$k subgraphRtInvoke basla=$bas bitti=$son"
  [ "$k" -eq 0 ] && [ "$son" -eq "$bas" ] && [ "$son" -ge $((ZOO_TEKRAR + 1)) ] && tidl_json "$R/$ad.json"
}

echo "=== kimlik $(date -Iseconds) aday=$ADAY cekirdek=$C boot_id=$BOOT"
hostname; uname -r; id -un
echo "=== butunluk"
sha256sum -c MANIFEST.sha256 --quiet || dur "PAKET_BUTUNLUK_HATASI"
echo "paket OK"
echo "=== ayni acilista onceki kosu"
for d in "$P"/sonuc/*/; do
  d=${d%/}
  [ "$d" = "$R" ] && continue
  [ "$(cat "$d/boot_id.txt" 2>/dev/null)" = "$BOOT" ] && [ -e "$d/c7x_is_gonderildi" ] || continue
  k=$(head -n1 "$d/karar.txt" 2>/dev/null || echo "KARAR_YOK_YARIDA_KALDI")
  [ "$k" = "BASARILI" ] || dur "AYNI_ACILIS_ENGELI: $(basename "$d") $k; yeniden baslatma olmadan C7x'e is gonderilmez"
done
echo "engel yok"

echo "=== G0 pasif saglik"
durum pasif_once
mailbox_sabit pasif_once || dur "G0_BASARISIZ: mailbox/rpmsg hatasi veya D durumu var; kart temiz acilmamis"
[ "$(grep -c '^rproc .*\.dsp .* running$' "$R/pasif_once/durum.txt")" -eq 2 ] || dur "G0_BASARISIZ: iki C7x remoteproc running degil"

touch "$R/c7x_is_gonderildi"
echo "=== G1 zoo saglik C7x core_number=$C"
zoo g1_zoo
k=$?
durum pasif_g1 > /dev/null
[ $k -eq 0 ] && mailbox_sabit pasif_g1 || dur "G1_BASARISIZ: resmi model bu cekirdekte saglikli degil veya TIDL'de kosmadi"
python3 -c "import json;d=json.load(open('$R/g1_zoo.json'));print('zoo p95_ms', round(d['tidl_p95_ms'],2), d['saglayicilar'])"

echo "=== G2 V19 $ADAY tek goruntu debug_level=1 C7x core_number=$C"
sinirli 120 "$R/g2_tek.log" python3 -u v19_olc.py --aktarim "$P/aktarim" --mod tidl --model "$P/model/v19_best_sekilli.onnx" \
  --artifacts "$P/$ADAY" --cekirdek "$C" --debug 1 --tek --test-seti "$P/test-seti" --cikti "$R/g2_tek"
k=$?
grep '^\[adim' "$R/g2_tek.log"
read -r bas son <<< "$(cagrilar "$R/g2_tek.log")"
echo "g2 cikis=$k subgraphRtInvoke basla=$bas bitti=$son"
durum pasif_g2 > /dev/null
[ $k -eq 0 ] && [ "$son" -gt 0 ] && [ "$son" -eq "$bas" ] && mailbox_sabit pasif_g2 && tidl_json "$R/g2_tek/olcum_tidl.json" \
  || dur "G2_BASARISIZ: V19 $ADAY cikis=$k basla=$bas bitti=$son; son tamamlanan alt graf g2_tek.log icinde"

echo "=== G3a CPU 341 goruntu, juri yolu tespit() (C7x kullanilmaz)"
sinirli 1500 "$R/g3_cpu.log" python3 -u v19_olc.py --aktarim "$P/aktarim" --mod cpu --model "$P/model/v19_best.onnx" \
  --tespit --test-seti "$P/test-seti" --test-seti "$P/kutu-test-seti" --cikti "$R/g3_cpu"
k=$?
echo "cpu cikis=$k"
[ $k -eq 0 ] || dur "G3A_CPU_BASARISIZ: cikis=$k; CPU olcumu olmadan karsilastirma yapilmaz"

echo "=== G3b TIDL 341 goruntu, juri yolu tespit(), debug_level=0 C7x core_number=$C"
sinirli 900 "$R/g3_tidl.log" python3 -u v19_olc.py --aktarim "$P/aktarim" --mod tidl --model "$P/model/v19_best_sekilli.onnx" \
  --artifacts "$P/$ADAY" --cekirdek "$C" --debug 0 --tespit --test-seti "$P/test-seti" --test-seti "$P/kutu-test-seti" \
  --cikti "$R/g3_tidl"
k=$?
grep '^\[adim' "$R/g3_tidl.log"
durum pasif_g3 > /dev/null
[ $k -eq 0 ] && mailbox_sabit pasif_g3 && tidl_json "$R/g3_tidl/olcum_tidl.json" \
  || dur "G3_BASARISIZ: TIDL 341 goruntu cikis=$k"
python3 v19_karsilastir.py "$R/g3_cpu" "$R/g3_tidl" "$R/karsilastirma.json" || dur "KARSILASTIRMA_BASARISIZ"

echo "=== G4 zoo tekrar (cekirdek hala saglikli mi)"
zoo g4_zoo
k=$?
durum pasif_son > /dev/null
[ $k -eq 0 ] && mailbox_sabit pasif_son || dur "G4_BASARISIZ: V19 sonrasi zoo"

echo "BASARILI" > "$R/karar.txt"
(cd "$R" && find . -type f ! -name sha256.txt | sort | xargs sha256sum > sha256.txt)
echo "KARAR: BASARILI. Sonuc: $R"
