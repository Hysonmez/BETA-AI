"""Validate serial decision replays locally without modifying downloaded files."""
from pathlib import Path
from contextlib import redirect_stdout
import argparse
import io
import json
import re
import tempfile
import numpy as np
from audit_archive_ti16 import read_rows
from audit_guard_ti16 import verify_info
from sequential_ti16 import describe


def compare(archive,root,out):
    archive,root,out=map(Path,(archive,root,out))
    original={key:(info,z) for key,info,z in read_rows(root/'result-validate',archive)}
    base=root/'result-sequence'
    machine={}
    with tempfile.TemporaryDirectory() as local:
        work=Path(local)
        for mode,key in [('cpu','cpu1'),('x2','x2b1'),('x4','x4b1')]:
            d=base/mode
            meta=json.loads((d/'info.json').read_text())
            verify_info(meta,original[key][0])
            if meta['count']!=3286 or meta['modes']!=['raw','adapt','hybrid']:
                raise ValueError('missing tasks')
            if mode!='cpu' and not re.search(r'Offloaded Nodes\s*-\s*10,\s*Total Nodes\s*-\s*10',(base/(mode+'.log')).read_text(errors='replace')):
                raise ValueError('offload not verified')
            (work/mode).symlink_to(d.resolve(),target_is_directory=True)
            with np.load(d/'scores.npz',allow_pickle=False) as f:
                lengths,raw=f['lengths'].astype(int),f['scores']
            if len(raw)!=meta['total_predictions']:
                raise ValueError('damaged predictions')
            first=raw[np.cumsum(lengths)-lengths]
            machine[mode]=dict(**meta,vs_batched_initial_max=float(np.max(abs(first-original[key][1]['main']))))
        with redirect_stdout(io.StringIO()):
            describe(work,'.')
        local=json.loads((work/'paired.json').read_text())
        original=json.loads((base/'paired.json').read_text())
        if local['all_cpu_policies_matching_v14']!=3286:
            raise ValueError('failed to reproduce base model V1.4')
        if original.get('all_cpu_policies_matching_v14')=='not provided':
            original['all_cpu_policies_matching_v14']=local['all_cpu_policies_matching_v14']
        if local!=original:
            raise ValueError('downloaded serial comparison differs')
    out.mkdir(exist_ok=True,parents=True)
    (out/'sequence.json').write_text(json.dumps(local,indent=2,allow_nan=False)+'\n')
    (out/'sequence-identities.json').write_text(json.dumps(machine,indent=2,allow_nan=False)+'\n')
    print('VERIFIED',local['all_cpu_policies_matching_v14'],'tasks')
    for k,v in local['methods'].items():
        print(k,v['shared_predictions'],'common, raw/adapt/hybrid timing and approval matches',
              *[v[m]['both_matches'] for m in ('raw','adapt','hybrid')])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('archive','root','out'):
        p.add_argument(name)
    compare(**vars(p.parse_args()))
