"""Join device traces; preserve measured latency per row. No refitting."""
from pathlib import Path
import argparse, json,shutil
import numpy as np
from .check19 import summary,parity,require
from .replay19 import ALL,DOC,ROOT,stats,cases,verify
from .rapid19 import check_bundle

def load(folder,names,mode):
    rows={}
    meta=None
    for name in names:
        src=folder/name
        m=json.loads((src/'metrics.json').read_text())
        require(m['mode']==mode and m['lock']==verify() and m['machine']=='aarch64',name)
        if meta is not None:
            for k in ('columns','runtime','board','machine','engine','numpy'):
                require(m[k]==meta[k],k)
        else:meta=m
        with np.load(src/'trace.npz',allow_pickle=False) as f:
            for k in f.files:
                require(k not in rows,k)
                rows[k]=f[k]
    return rows,meta

def assemble(folder,dest,local):
    check_bundle()
    ref,meta=load(folder,('run1','run2','run3','run4'),'full')
    opt,fast=load(folder,('fast1','fast3','fast4','fast5'),'fused')
    official=folder/'official/bahriyazilim'
    primary=official/'cikti/decisions19.npz'
    with np.load(primary,allow_pickle=False) as f:a=f['decisions']
    start=0
    for k,ix,*_ in cases('legacy'):
        end=start+len(ix)
        name='v19.legacy.'+k
        require(name not in opt,name)
        opt[name]=a[start:end]
        parity(ref[name],opt[name])
        start=end
    require(start==len(a)==3286,'legacy')
    require(set(ref)==set(opt),'missing groups')
    diff=max(parity(ref[k],opt[k]) for k in ref)
    if local:
        with np.load(local/'trace.npz',allow_pickle=False) as own:
            require(set(ref)==set(own.files),'local groups')
            print('Device vs host deviation',max(parity(own[k],opt[k]) for k in ref))
    print('fused vs reference',diff)
    dest.mkdir(parents=True,exist_ok=True)
    fast['sources']={'legacy':'official single-process','prior/seen/holdout':'fast1 concurrent','external/fresh':'fast3 concurrent','novel/mito/canoe17':'fast4 concurrent','seafar':'fast5 concurrent'}
    for rows,data,prefix in [(opt,fast,''),(ref,meta,'reference-')]:
        data['summary']={}
        for group in ALL:
            tag='v19.'+group
            report=stats(np.concatenate([rows[tag+'.'+key] for key,*_ in cases(group)]))
            data['summary'][tag]=report
            print(prefix+group,report['correct'],report['wrong'],report['over20'],report['lead_failures'])
        np.savez_compressed(dest/(prefix+'trace.npz'),**rows)
        (dest/(prefix+'metrics.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    with np.load(ROOT/'docs/v18/board/trace.npz',allow_pickle=False) as f:
        (dest.parent/'comparisons.csv').write_text(summary(opt,f))
    shutil.copyfile(primary,dest/'official.npz')
    shutil.copyfile(official/'durum.json',dest/'v19-durum.json')
    for p in ('flow1','flow2','stable19'):
        for k in ('summary','events'):
            shutil.copyfile(folder/p/(k+'.json'),dest/(p+'-'+k+'.json'))
    logs=[(folder/('imu'+str(n)+'.log')).read_text().splitlines()[-1] for n in (1,2,3)]
    if not all(s.startswith('RuntimeError: ICM-20948') for s in logs):raise ValueError('review sensor output')
    (dest/'imu-errors.txt').write_text('\n'.join(logs)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--destination',type=Path,default=DOC/'board')
    p.add_argument('--local',type=Path)
    a=p.parse_args()
    assemble(a.source,a.destination,a.local)
