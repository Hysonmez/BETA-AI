#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
exec 2>&1
python3 -B -u - "${1:-}" <<'PY'
import sys,platform,hashlib,importlib.util
from pathlib import Path
print('Python',sys.version,platform.system(),platform.machine())
manifest=Path('dosyalar.sha256')
if manifest.exists():
    items=manifest.read_text().splitlines()
    for line in items:
        expected,name=line.split('  ',1)
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:
            raise SystemExit('SHA-256 farklı '+name)
    print('SHA-256 OK',len(items))
else:
    print('Kaynak klasörü, SHA-256 listesi yok. Kart için paketlenmiş kopyayı kullanın.')
import numpy as np, onnxruntime as ort
print('NumPy',np.__version__,'ONNX Runtime',ort.__version__,ort.get_available_providers())
for lib in ('cv2','PIL'):print(lib,importlib.util.find_spec(lib) is not None)
print('C7x sürümü doğrulanmadı. --tidl ile TI tanı çıktısında sürüm satırını kontrol edin.')
if sys.argv[1]=='--tidl':
    import os
    sys.path.insert(0,'src')
    os.environ['AQUA_DEBUG']='1'
    from algila import CNN
    d=CNN('tidl8')
    with np.load('test-seti/yapay/dolum.npz',allow_pickle=False) as a:
        print(d.measure(a['rgb'][0],float(a['span'])))
    print('TIDL doğrulanan çağrı',d.calls)
PY
