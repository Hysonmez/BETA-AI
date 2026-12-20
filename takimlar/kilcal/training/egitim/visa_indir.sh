#!/usr/bin/env bash
# VisA (Amazon, CC BY 4.0, ~1.9 GB) tar dosyasını paralel aralıklı indirip açar.
#   bash visa_indir.sh <hedef_klasor> [parca_sayisi]
# Sonuç: <hedef>/visa/ altında 12 kategori + split_csv (öğretmen damıtması ve ceza kaybı tüm kategorileri
# kullanır). Yalnız PCB1-4 için:
#   TUM=0 bash visa_indir.sh <hedef>
set -euo pipefail
HEDEF=${1:?hedef klasör}
N=${2:-16}
URL=https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
mkdir -p "$HEDEF/parcalar" "$HEDEF/visa"
BOYUT=$(curl -sI "$URL" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}')
PARCA=$(( (BOYUT + N - 1) / N ))
echo "boyut $BOYUT, $N parça"
for i in $(seq 0 $((N - 1))); do
  bas=$(( i * PARCA )); son=$(( bas + PARCA - 1 )); [ $son -ge $BOYUT ] && son=$((BOYUT - 1))
  dosya=$(printf "%s/parcalar/p%02d" "$HEDEF" "$i")
  beklenen=$(( son - bas + 1 ))
  ( touch "$dosya"
    for deneme in $(seq 1 50); do
      var=$(stat -c %s "$dosya")
      [ "$var" -ge "$beklenen" ] && break
      # kaldığı yerden devam; 60 sn boyunca 1 KB/s altı = asılı bağlantı, yeniden dene
      curl -sS --speed-limit 1024 --speed-time 60 -r "$((bas + var))-$son" "$URL" >> "$dosya" || sleep 5
    done ) &
done
wait
cat "$HEDEF"/parcalar/p* > "$HEDEF/VisA_20220922.tar"
[ "$(stat -c %s "$HEDEF/VisA_20220922.tar")" -eq "$BOYUT" ] || { echo "boyut tutmadı" >&2; exit 1; }
rm -rf "$HEDEF/parcalar"
if [ "${TUM:-1}" = 1 ]; then
  tar -xf "$HEDEF/VisA_20220922.tar" -C "$HEDEF/visa"
else
  tar -xf "$HEDEF/VisA_20220922.tar" -C "$HEDEF/visa" --wildcards 'pcb1/*' 'pcb2/*' 'pcb3/*' 'pcb4/*' 'split_csv/*'
fi
ls "$HEDEF/visa"
echo TAMAM
