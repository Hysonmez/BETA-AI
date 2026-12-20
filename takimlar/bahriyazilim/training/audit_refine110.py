"""Read-only checks. Optionally repeat the frozen agreement probes at 50 offsets."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from src.refine110 import ROOT, DOC, Predictor
from src.wave17 import Network
from src.hf19 import Predictor as Short
from .agreement_refine110 import evaluate,mask,totals
from .flow_refine110 import read,DATA,all_records,targets,dmdata
from .replay_refine110 import locked,score,gate,result,write

A=DOC/'agreement'


def integrity():
    locked()
    for row in (A/'agreement.sha256').read_text().splitlines():
        sha,key=row.split('  ')
        f=next(folder/key for folder in (A,DOC,ROOT/'training') if (folder/key).is_file())
        if hashlib.sha256(f.read_bytes()).hexdigest()!=sha:
            raise ValueError(key)
    meta=json.loads((A/'policy.json').read_text())
    p=meta['choice']['p']
    records={}
    with gzip.open(A/'cal.csv.gz','rt') as f:
        for row in csv.DictReader(f):
            values=[float(row[k]) for k in ('mu','upper','prob','rms_history','hf_mu','hf_upper',
                                           'hf_prob','wave_mu','actual')]
            r=records.setdefault((row['group'],row['key']),[])
            assert int(row['end_exclusive'])==len(r)*10+200
            r.append(values)
    data=[(g,key,np.array(v)[:,:8],np.array(v)[:,8]) for (g,key),v in records.items()]
    assert meta['summary']==totals(data,p)
    return p


def check():
    p=integrity()
    summary=json.loads((DOC/'replay/summary.json').read_text())['summary']
    by_group={}
    net=Predictor()
    for invalid in (np.zeros((199,6)),np.zeros((201,6)),np.zeros((200,3)),np.full((200,6),np.nan),
                    np.full((200,6),np.inf),np.full((200,6),2001.)):
        try:
            net.infer(invalid)
        except ValueError:
            continue
        raise AssertionError('accepted invalid history')
    with np.load(DOC/'replay/trace.npz',allow_pickle=False) as z:
        sources=json.loads((DATA/'manifest.json').read_text())
        assert set(sources)==set(z.files)
        for key,m in sources.items():
            ix,x,y,dt,lead=read(key)
            # Check an arbitrary suffix cannot reach a past forecast.
            n=0
            for step in range(9):
                start=10*step
                end=start+200
                old=net.infer(x[n,start:end])
                new=x[n].copy()
                new[end:]=np.nan
                assert old==net.infer(new[start:end])
            expect=z[key]
            assert expect.shape==(len(ix),9,4)
            hist=np.stack([x[:,10*j:10*j+200] for j in range(9)],1).reshape(-1,200,6)
            bat=score(net,hist)[0].reshape(expect.shape)
            np.testing.assert_allclose(bat,expect,atol=2.e-4,rtol=2.e-4)
            for k,flag in gate(bat).items():
                np.testing.assert_array_equal(flag,gate(expect)[k])
                report,_=result(expect,flag,ix,y,dt,lead)
                row=by_group.setdefault(m['group']+'.'+k,dict(n=0,yes=0,wrong=0,correct=0,late=0))
                for item in row:
                    row[item]+=report[item]
    for kind,values in by_group.items():
        assert all(summary[kind][k]==v for k,v in values.items())
    assert set(by_group)==set(summary)
    print('Verified inputs, traces, operating points and agreement calibration.',len(sources),p)


def phases(dm,waves,dest):
    p=integrity()
    models=Predictor(),Short(),Network()
    rows=[]
    selected={}
    def streams():
        for group,key,h,t,ix,_ in all_records(dm,waves):
            yield group,key,h,t,ix
        for s in (2,3):
            for i in range(1,6):
                h,t,ix,_=dmdata(dm,i,s)
                yield f'prior-imu{s}',f'DMIAN-{i:02d}',h,t,ix
    for group,key,h,t,ix in streams():
        ends=(ix[:,None]+1+np.arange(9))*10
        keep,index=np.unique(ends,return_inverse=True)
        z=evaluate(models,h,keep)
        y,dt,_=targets(h,t,ix)
        phase=(ix-19)%50
        for method,flag in mask(z,p).items():
            if method not in ('base','paired','watch','wave_short','both'):
                continue
            seen=selected.setdefault(group+'.'+method,{})
            signs=flag[index.reshape(ends.shape)]
            for offset in range(50):
                i=np.flatnonzero((phase==offset)&signs.any(1))
                j=signs[i].argmax(1)
                wrong=y[i,j]>1.50
                late=dt[i,j]>.9000001
                rows.append(dict(group=group,key=key,method=method,phase=offset,
                    n=int((phase==offset).sum()),yes=len(i),wrong=int(wrong.sum()),
                    late=int(late.sum()),correct=int((~wrong&~late).sum())))
                for target,bad in zip(ix[i]+j+2,wrong|late):
                    pair=(key,int(target))
                    if seen.setdefault(pair,bool(bad))!=bool(bad):
                        raise ValueError('inconsistent repeated target')
    totals={}
    primary=json.loads((A/'replay.json').read_text())
    for tag,hits in selected.items():
        group,method=tag.split('.')
        sel=[r for r in rows if r['group']==group and r['method']==method]
        if tag in primary:
            for k,v in primary[tag].items():
                assert v==sum(row[k] for row in sel if row['phase']==0)
        totals[tag]=dict(distinct=len(hits),distinct_bad=sum(hits.values()),
                         **{k:sum(r[k] for r in sel) for k in ('n','yes','correct','wrong','late')})
    (dest/'shifts.json').write_text(json.dumps(totals,indent=2)+'\n')
    write(dest/'shifts.csv',rows)
    print({k:v for k,v in totals.items() if k.startswith('prior.')})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',type=Path,nargs=2)
    parser.add_argument('--dest',type=Path,default=A)
    args=parser.parse_args()
    check()
    if args.phase:
        phases(*args.phase,args.dest)
