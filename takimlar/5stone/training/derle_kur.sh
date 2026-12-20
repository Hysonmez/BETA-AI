#!/usr/bin/env bash
# TIDL derleme ortamını kurar (Ubuntu 22.04, x86_64, Python 3.10; root ile).
# Kullanım: bash derle_kur.sh <TI dosyalarının klasörü> [kurulum klasörü]
# TI dosyaları (sürüm 11_00_06_00): onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl, tidl_tools.tar.gz (AM67A)
set -euo pipefail
indirilen="$1"
hedef="${2:-/root/tidl}"

[ "$(uname -m)" = x86_64 ] || { echo "x86_64 bilgisayar gerekir"; exit 1; }
. /etc/os-release
[ "$VERSION_ID" = 22.04 ] || { echo "Ubuntu 22.04 gerekir (bulunan: $VERSION_ID)"; exit 1; }

mkdir -p "$hedef"
# apt gerekmez: derleyicinin kütüphaneleri Ubuntu 22.04'te hazır gelir (aşağıda denetlenir), pip PyPA'dan alınır
python3 -m venv --without-pip "$hedef/ortam"
curl -fsSL --retry 5 https://bootstrap.pypa.io/get-pip.py -o "$hedef/get-pip.py"
"$hedef/ortam/bin/python" "$hedef/get-pip.py" -q
"$hedef/ortam/bin/pip" install -q numpy==1.23.0 protobuf==3.20.3 onnx==1.14.0 opencv-python-headless==4.8.1.78 \
    "$indirilen/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl"
tar -xzf "$indirilen/tidl_tools.tar.gz" -C "$hedef"
cd "$hedef/tidl_tools"
[ -e libvx_tidl_rt.so.1.0 ] || ln -s libvx_tidl_rt.so libvx_tidl_rt.so.1.0
printf 'export SOC=am67a\nexport TIDL_TOOLS_PATH=%s\nexport LD_LIBRARY_PATH=%s:${LD_LIBRARY_PATH:-}\n' \
    "$hedef/tidl_tools" "$hedef/tidl_tools" > "$hedef/ayar.sh"
. "$hedef/ayar.sh"
for f in libvx_tidl_rt.so tidl_model_import_onnx.so libtidl_onnxrt_EP.so; do
    ! ldd "$f" | grep "not found" || { echo "$f için sistem kütüphanesi eksik"; exit 1; }
done
"$hedef/ortam/bin/python" -c "
import onnxruntime as o
p = o.get_available_providers(); print(p)
assert 'TIDLCompilationProvider' in p, 'TIDL derleyicisi yüklenmedi'"
echo "Kurulum tamam: $hedef"
