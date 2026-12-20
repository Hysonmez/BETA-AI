"""Stage minimal, location-free arrays for a local offline TI emulator. Does not contact the O1."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import numpy as np


def stage(archive,out):
    here=Path(__file__).resolve().parent
    sys.path.insert(0,str(here.parent/'arsiv'))
    import margin_ti16 as m
    out.mkdir(exist_ok=False,parents=True)
    (out/'a1').mkdir()
    shutil.copy(archive/'a1/cpu.onnx',out/'a1')
    shutil.copytree(archive/'range4/a1',out/'range4/a1',ignore=shutil.ignore_patterns('tempDir','cal.npy'))
    for filename in ('host_ti16.py','margin_ti16.py'):
        shutil.copy(here/filename,out)
    for filename in ('archive_ti16.py','pack_ti16.py'):
        shutil.copy(here.parent/'arsiv'/filename,out)
    for name in ('src','training'):
        (out/name).mkdir()
    for name,mod in sorted(sys.modules.items()):
        if name in ('src','training') or name.startswith(('src.','training.')):
            p=Path(mod.__file__).resolve().relative_to(Path.cwd().resolve())
            if p.suffix!='.py' or p.parent not in (Path('src'),Path('training')):
                raise ValueError('unexpected module')
            shutil.copy(p,out/p)
    # Only block indices, triaxial rates, scalar RMS and relative times.
    manifest={}
    for group in m.GROUPS:
        series=list(m.stream(group))
        manifest[group]=[]
        for i,(key,ix,g,y,t) in enumerate(series):
            m.check(ix,g,y,t)
            file=out/f'{group}-{i}.npz'
            np.savez_compressed(file,ix=ix,g=g,y=y,t=t)
            manifest[group].append((key,file.name,m.digest(file)))
    (out/'series.json').write_text(json.dumps(manifest,indent=2)+'\n')


def emulate():
    import margin_ti16 as m
    folder=Path('emulator')
    folder.mkdir()
    cpu,ref=m.open_net('.','cpu',1)
    ti,net=m.open_net('range4','tidl16',1,host=True)
    logs={'cpu':ref,'ti':net,'first':{},'runner':m.digest('margin_ti16.py')}
    manifest=json.loads(Path('series.json').read_text())
    for group,n in m.GROUPS.items():
        parts=[]
        for key,name,sha in manifest[group]:
            if m.digest(name)!=sha:
                raise RuntimeError('changed series')
            with np.load(name,allow_pickle=False) as f:
                parts.append((key,f['ix'],f['g'],f['y'],f['t']))
        for mode in m.MODES:
            data,sig=m.replay(mode,parts,cpu,ti)
            result=data['rows'][:,:2]
            if mode=='cpu':
                reference=result
            if len(result)!=n or logs['first'].setdefault(group,sig)!=sig:
                raise RuntimeError('nonmatching data')
            print('HOST_OK',group,mode,n,int((result==reference).all(1).sum()),flush=True)
            np.savez_compressed(folder/f'{group}-{mode}.npz',**data)
    (folder/'info.json').write_text(json.dumps(logs,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',nargs=2,type=Path)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if bool(a.prepare)==bool(a.execute):
        p.error('select --prepare or --execute')
    elif a.execute:
        emulate()
    else:
        stage(*a.prepare)
