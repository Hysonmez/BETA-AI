"""Isolate the accelerator process. Publish only a fully completed run."""
from pathlib import Path
import os
import platform
import subprocess
import sys
import tempfile
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[1]

def select(mode):
    if mode in ('cpu','tidl8','tidl16'):
        return mode,'Elle seçildi'
    if mode!='auto':
        raise ValueError('AQUA_MOTOR auto, cpu, tidl8 veya tidl16 olmalı')
    if 'TIDLExecutionProvider' not in ort.get_available_providers():
        return 'cpu','TIDL sağlayıcısı bulunamadı'
    if platform.machine().lower() not in ('aarch64','arm64') or platform.system()!='Linux':
        return 'cpu','Otomatik TIDL için ARM64 Linux gerekiyor'
    if not all((ROOT/'model/tidl8'/name).is_file() for name in
               ('subgraph_0_tidl_net.bin','subgraph_0_tidl_io_1.bin')):
        return 'cpu','TIDL8 model dosyaları eksik'
    return 'tidl8','ARM64 Linux, sağlayıcı ve derleme dosyaları bulundu'

def evaluate(source,out):
    requested=os.environ.get('AQUA_MOTOR','auto')
    mode,reason=select(requested)
    out.mkdir(exist_ok=True,parents=True)
    error=''
    while True:
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            print('Motor',mode,'|',reason,flush=True)
            env=dict(os.environ,AQUA_MOTOR=mode,AQUA_REQUESTED=requested,
                     AQUA_REASON=reason,AQUA_ERROR=error)
            try:
                p=subprocess.run([sys.executable,'-B',str(ROOT/'src/prova.py'),source,tmp],
                                 stderr=subprocess.PIPE,env=env,timeout=300,check=True)
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as e:
                detail=(e.stderr or b'').decode(errors='replace').strip().splitlines()
                error=detail[-1][-500:] if detail else 'Çıkış kodu '+str(getattr(e,'returncode','zaman aşımı'))
                if mode=='cpu' or os.environ.get('AQUA_STRICT')=='1':
                    raise SystemExit(error)
                print('TIDL denemesi başarısız |',error,file=sys.stderr)
                mode,reason='cpu','TIDL çalışmadı, tüm kayıtlar CPU ile yeniden işlendi'
                continue
            for f in sorted(Path(tmp).rglob('*')):
                if f.is_file():
                    dest=out/f.relative_to(tmp)
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    f.replace(dest)
            return

if __name__=='__main__':
    evaluate(*map(Path,sys.argv[1:]))
