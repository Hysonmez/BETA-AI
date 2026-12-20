#!/usr/bin/env bash
# STEAD (Mousavi vd. 2019, CC BY 4.0) veri setini SeisBench biçiminde, kesilirse kaldığı yerden devam
# ederek indirir. SeisBench STEAD için parça parça indirme sunmadığından tüm dosya iner:
# waveforms.hdf5 ~91 GB, metadata.csv ~0.4 GB (Content-Length, 17.12.2026).
#
#   nohup bash training/stead_indir.sh > /workspace/stead_indir.log 2>&1 &
#
# İndirilen dosyalar SeisBench'in önbellek düzenindedir; SEISBENCH_CACHE_ROOT=/workspace/seisbench ile
# `seisbench.data.STEAD()` indirmeden açar. Veri repoya konmaz.
set -euo pipefail

KOK=${SEISBENCH_CACHE_ROOT:-/workspace/seisbench}
HEDEF="$KOK/datasets/stead"
ADRES=https://hifis-storage.desy.de/Helmholtz/HelmholtzAI/SeisBench/datasets/stead
mkdir -p "$HEDEF"

bos=$(df --output=avail -B1G "$HEDEF" | tail -1 | tr -d ' ')
if [ "$bos" -lt 95 ]; then
    echo "UYARI: $HEDEF üzerinde yalnızca ${bos} GB boş; en az 95 GB gerekli" >&2
fi

for dosya in metadata.csv waveforms.hdf5; do
    echo "$(date '+%F %T') indiriliyor: $dosya"
    wget -c --tries=20 --retry-connrefused --waitretry=10 --progress=dot:giga -O "$HEDEF/$dosya" "$ADRES/$dosya"
done
ls -la "$HEDEF"
echo "$(date '+%F %T') TAMAM"
