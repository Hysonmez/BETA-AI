"""Audit the actual integrated batch-one Team on H2OmniX 01–05 only.

Never choose a phase from the results. The 50 starts reuse the same recording.
Only decisions, relative timing and post-decision checks are retained.
"""
import argparse
from pathlib import Path
import json
import hashlib
import platform

import numpy as np
import onnxruntime as ort
from .joint_hf19 import dm_input
from .replay19 import Team, series, stats, cases, clips, verify, COLS, ROOT
from .replay_hf19 import write_csv, DEADLINE

FIELDS=['ix','slot','yes','first','selected','delay','possible','model','base_yes',
        'hf_prob','hf_upper','reason','reachable','earlier','sparse','wave',
        'strong','lead_ms','max_step_ms','last_step_ms']


def build(h,t,ix):
    end=(ix+1)*10
    a=h[end[:,None]+np.arange(-200,90)]
    g=a.reshape(-1,29,10,3).mean(2).astype('f')
    target=end[:,None]+10+np.arange(10)*10
    h2=h[target[:,:,None]+np.arange(10)]
    y=np.sqrt(np.square(h2).sum(3).mean(2))
    done=t[target+9]
    dt=done-done[:,:1]
    raw=a[:,120:280].astype('f')
    lead=1000*(t[target[:,:9]]-t[target[:,:9]-11])
    if np.any(lead<=20):
        raise ValueError('insufficient full lead')
    np.testing.assert_allclose(raw.reshape(-1,16,10,3).mean(2),g[:,12:28],atol=3.e-5,rtol=2.e-5)
    return g,y,dt,(raw,lead)


def audit(dm,out):
    digest=verify()
    team=Team('full')
    trace={}
    phases=[[] for _ in range(50)]
    hits={}
    idx=[COLS.index(k) for k in FIELDS]
    for key,ix0,g0,y0,dt0 in cases('prior'):
        i=int(key[-2:])
        if i not in range(1,6):
            raise ValueError('unexpected record')
        h,t=dm_input(dm,i)
        for phase in range(50):
            ix=np.arange(19+phase,len(h)//10-11,50)
            g,y,dt,raw=build(h,t,ix)
            if phase==0:
                expected=clips('prior',key,ix0,g0,y0,dt0)
                np.testing.assert_array_equal(ix,ix0)
                np.testing.assert_allclose(g,g0,rtol=2.e-5,atol=2.e-5)
                np.testing.assert_allclose(y,y0,rtol=2.e-5,atol=2.e-5)
                np.testing.assert_allclose(dt,dt0,atol=1.e-5)
                np.testing.assert_array_equal(raw[0],expected[0])
                np.testing.assert_allclose(raw[1],expected[1],atol=.00001)
                g,y,dt,raw=g0,y0,dt0,expected
            rows=series(team,key,ix,g,y,dt,raw)
            phases[phase].append(rows)
            trace[f'{key}.{phase:02d}']=rows[:,idx]
            for r in rows[rows[:,2]>0]:
                target=int(r[0]+r[1]+2)
                result=hits.setdefault((i,target),dict(voyage=i,block=target,phases=[],
                      actual=r[6],lead_ms=r[36],prob=r[21],upper=r[23],wrong=bool(r[6]>1.5),late=0))
                result['phases'].append(phase)
                result['late']+=int(r[7]>DEADLINE)
        print('done',key,flush=True)
    records=[dict(phase=i,**stats(np.concatenate(r))) for i,r in enumerate(phases)]
    raw=np.concatenate([np.concatenate(r) for r in phases])
    with np.load(ROOT/'docs/v16/predictability/blocks.npz',allow_pickle=False) as data:
        for (i,k),r in hits.items():
            np.testing.assert_allclose(data[f'{i}_speed'][k],r['actual'],atol=.00002)
            r.update({field:float(data[f'{i}_{field}'][k]) for field in ('imu2','imu3','alt','skew2','skew3')})
    meta=dict(lock=digest,machine=platform.machine(),numpy=np.__version__,runtime=ort.__version__,
              python=platform.python_version(),engine='CPUExecutionProvider',mode='full',
              columns=FIELDS,primary=records[0],all=stats(raw),unique=list(hits.values()),
              sparse=int(raw[:,30].sum()),sparse_yes=int((raw[:,2]*raw[:,30]).sum()),
              phases_with_offer=sum(r['yes']>0 for r in records),
              phases_with_error=sum(r['wrong']>0 for r in records),
              routed_models=np.bincount(raw[:,10].astype('i'),minlength=3).tolist())
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'numeric.npz',**trace)
    write_csv(out/'phase.csv',records)
    (out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(meta['all'],meta['routed_models'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dm',type=Path)
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    audit(args.dm,args.dest)
