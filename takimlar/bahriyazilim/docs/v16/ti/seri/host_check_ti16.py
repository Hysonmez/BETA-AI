"""Inspect x86 emulator decisions separately from any O1 records."""
from pathlib import Path
import argparse
import json
import re
import numpy as np
from verify_ti16 import m, require, audit_mode, decisions, zipped_csv, checksum


def report(host,out):
    host,out=map(Path,(host,out))
    meta=json.loads((host/'emulator/info.json').read_text())
    require(re.search(r'Offloaded Nodes\s*-\s*10,\s*Total Nodes\s*-\s*10',(host/'host.log').read_text(errors='replace')),
            'host TI backend missing')
    require(meta['runner']==checksum(m.__file__),'different runner')
    rows=[]
    for group in m.GROUPS:
        series=list(m.stream(group))
        y=np.concatenate([g[3] for g in series])
        t=np.concatenate([g[4] for g in series])
        data={}
        for mode in m.MODES:
            with np.load(host/'emulator'/f'{group}-{mode}.npz',allow_pickle=False) as z:
                data[mode]=audit_mode(z,mode,y,t)
        rows.extend(decisions(group,mode,d,data['cpu'],data['tidl']) for mode,d in data.items())
    out.mkdir(exist_ok=True,parents=True)
    zipped_csv(out/'host-decisions.csv',rows)
    (out/'host-identity.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('host')
    p.add_argument('out')
    report(**vars(p.parse_args()))
