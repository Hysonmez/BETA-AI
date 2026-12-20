"""Cross-architecture comparison for the full stream, not a device speed measurement."""
from pathlib import Path
import argparse
import json
import re
import numpy as np

from verify_ti16 import m, require, audit_mode, zipped_csv, checksum


def compare(host,board,out):
    host,board,out=map(Path,(host,board,out))
    meta=json.loads((host/'emulator/info.json').read_text())
    device=json.loads((board/'info.json').read_text())
    require(re.search(r'Offloaded Nodes\s*-\s*10,\s*Total Nodes\s*-\s*10',(host/'host.log').read_text(errors='replace')),
            'host TI backend missing')
    require(device['runner']==meta['runner']==checksum(m.__file__),'runner')
    for backend in ('ti','cpu'):
        for name in ('model','runtime','artifacts','batch'):
            require(device[backend].get(name)==meta[backend].get(name),'different '+name)
    records=[]
    for group,n in m.GROUPS.items():
        parts=list(m.stream(group))
        truth=np.concatenate([a[3] for a in parts])
        dt=np.concatenate([a[4] for a in parts])
        for mode in m.MODES:
            name=f'{group}-{mode}.npz'
            with np.load(host/'emulator'/name,allow_pickle=False) as raw:
                emu=audit_mode(raw,mode,truth,dt)
            with np.load(board/name,allow_pickle=False) as raw:
                arm=audit_mode(raw,mode,truth,dt)
            if mode=='cpu':
                ref=emu
            host_row=emu[0]
            board_row=arm[0]
            paired=(host_row[:,:2]==board_row[:,:2])
            shared=(emu[1][:,:,0]>0)&(arm[1][:,:,0]>0)
            same=(emu[1][:,:,4]==arm[1][:,:,4])&shared
            records.append(dict(group=group,mode=mode,n=n,
                                same_first_tensor_hash=meta['first'][group]==device['first'][group],
                                host_matches_cpu=int((host_row[:,:2]==ref[0][:,:2]).all(1).sum()),
                                paired_timing=int(paired[:,0].sum()),paired_advice=int(paired[:,1].sum()),
                                paired_both=int(paired.all(1).sum()),shared_steps=int(shared.sum()),
                                shared_cpu_flags=int(same.sum()),
                                max_mark_delta=float(np.abs(emu[2][shared]-arm[2][shared]).max())
                                                if mode not in ('cpu','tidl') else None,
                                max_estimate_delta=float(np.abs(host_row[:,5]-board_row[:,5]).max()),
                                max_upper_delta=float(np.abs(host_row[:,6]-board_row[:,6]).max()),
                                max_probability_delta=float(np.abs(host_row[:,7]-board_row[:,7]).max()),
                                host_cpu=int(emu[1][:,:,4].sum()),
                                device_cpu=int(arm[1][:,:,4].sum())))
    out.mkdir(exist_ok=True,parents=True)
    zipped_csv(out/'host-vs-board.csv',records)
    (out/'host-identity.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    for row in records:
        print(row['group'],row['mode'],row['paired_both'],row['n'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('host','board','out'):
        p.add_argument(k)
    compare(**vars(p.parse_args()))
