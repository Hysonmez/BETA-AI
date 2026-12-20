"""Verify that the shadow path cannot silently change the primary baseline."""
import json
import numpy as np
from src.task import ROOT
from src.evaluate10 import measure,UNSEEN

def check_nominal(rows,group,model):
    if group=='canoe':
        reference=[]
        for key in UNSEEN:
            with np.load(ROOT/'data'/f'blind10-{key}.npz',allow_pickle=False) as z:
                baseline=measure(model,key,[z[k] for k in ('ix','t','g','speed')])
            reference.extend((r['ix'],r['slot'],r['decision'],r['measured']) for r in baseline)
    else:
        name='reserved' if group=='seen' else group
        source=json.loads((ROOT/'docs/results12.json').read_text())[name]['adaptive-0']['rows']
        reference=[(r['origin'],r['primary_slot'],r['primary'],r['primary_actual']) for r in source]
    if len(rows)!=len(reference):
        raise ValueError('missing examples')
    for r,(ix,s,d,v) in zip(rows,reference):
        if (ix!=r['origin'] or s!=r['slot'] or (d=='oner')!=(r['gru_slot']>=0)
                or abs(v-r['observed'])>1.e-4):
            raise ValueError('baseline mismatch')
