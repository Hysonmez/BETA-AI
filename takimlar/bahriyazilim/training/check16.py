"""Validate the packaged V1.6 paths, without fitting weights or downloading data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .check13 import compare
from .choose16 import CONFIG,train_only
from .replay16 import ROOT, ALL, streams, check, describe, run
from . import observed16
from .analysis16 import DOC, export, data, gates

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    return json.loads(path.read_text())

def require(cond,msg):
    if not cond:raise ValueError(msg)

def verify_locks():
    paths=['locked','trial','holdout','fast/pre','fast/weights','benefit/v14']
    checked=0
    for name in paths:
        for line in (DOC/(name+'.sha256')).read_text().splitlines():
            if not line.strip() or line.startswith('#'):continue
            ref,path=line.split(maxsplit=1)
            f=(ROOT/path).resolve()
            require(ROOT in f.parents and f.is_file() and sha(f)==ref,'integrity '+path)
            checked+=1
    print(checked,'file hashes OK')
    for item in load(DOC/'fast/cuts.json'):
        require(sha(DOC/'fast'/item['cut'])==item['cut_hash'],item['cut'])
    card=load(DOC/'board/metrics.json')
    require(card['lock']==sha(DOC/'locked.sha256'),'card model')
    return card

def as_rows(f):
    with f.open() as stream:return list(csv.DictReader(stream))

def compare_csv(a,b):
    x,y=as_rows(a),as_rows(b)
    require(len(x)==len(y) and x[0].keys()==y[0].keys(),a.name)
    for i,(r,s) in enumerate(zip(x,y)):
        for key,v in r.items():
            if v==s[key]:continue
            if key not in ('gain','wait_ms','precision','recall','rms') and not key.endswith(('_hi','_lo')):
                raise ValueError((a.name,i,key,v,s[key]))
            np.testing.assert_allclose(float(v),float(s[key]),atol=1.e-5,rtol=1.e-6)

def card_summary(card):
    groups=as_rows(DOC/'groups.csv')
    table={(r['group'],r['mode']):r for r in groups if r['protocol']=='normal'}
    for row in groups:
        for k in ('n','high_mu','missed_slot','margin','opportunities','yes','correct','wrong','late','both'):
            row[k]=int(row[k])
        require(row['yes']==row['correct']+row['wrong']+row['late']-row['both'],'approval count')
        require(row['opportunities']==row['correct']+row['missed_slot']+row['high_mu']+row['margin'],'opportunity count')
        row['gain']=float(row['gain'])
    compare(load(DOC/'decision.json')['gate'],gates(groups))
    count=0
    with np.load(DOC/'board/trace.npz',allow_pickle=False) as raw,np.load(DOC/'choices.npz',allow_pickle=False) as picks:
        expected=set()
        for group in ALL:
            parts={'gru':[],'stop':[]}
            for name,ix,G,Y,T in streams(group):
                check(ix,G,Y,T)
                for model in parts:
                    tag=f'{model}.{group}.{name}'
                    expected.add(tag)
                    x=raw[tag]
                    require(x.shape==(len(ix),10) and np.isfinite(x).all() and np.all(x[:,9]>0),'shape')
                    np.testing.assert_array_equal(x[:,:3],picks[tag])
                    np.testing.assert_array_equal(x[:,0],ix)
                    j=x[:,1].astype(int)
                    require(np.all((j>=0)&(j<=(8 if model=='stop' else 9))),'slot')
                    np.testing.assert_array_equal(x[:,2],x[:,4]<=1.50)
                    np.testing.assert_allclose(x[:,5],Y[:,0],atol=1.e-6)
                    np.testing.assert_allclose(x[:,6],Y[np.arange(len(Y)),j],atol=1.e-6)
                    np.testing.assert_allclose(x[:,7],T[np.arange(len(T)),j],atol=1.e-6)
                    np.testing.assert_array_equal(x[:,8],((Y<=1.5)&(T<=.9000001)).any(1))
                    count+=len(x)
                    parts[model].append(x)
            for model,arr in parts.items():
                val=describe(np.concatenate(arr))
                compare(card['summary'][f'{model}.{group}'],val)
                tab=table[group,'gru' if model=='gru' else 'v16']
                for k in ('n','correct','wrong','yes','late','opportunities'):require(val[k]==tab[k],k)
                np.testing.assert_allclose(val['gain'],tab['gain'],atol=1.e-5)
        require(set(raw.files)==set(picks.files)==expected,'unregistered trace')
    require(count==15954,'missing target')
    for name,method in [('pr15-durum','gru'),('v16-durum','v16')]:
        res=load(DOC/f'board/{name}.json')
        require(res['durum']=='basarili' and res['sonuc']['ornek_sayisi']==3286,name)
        np.testing.assert_allclose(res['sonuc']['metrik_degeri'],table['legacy',method]['gain'],atol=1.e-6)
    print(count,'board decisions and score definitions verified')

def compare_raw(trace):
    with np.load(DOC/'board/trace.npz',allow_pickle=False) as ref,np.load(trace,allow_pickle=False) as test:
        require(set(ref.files)==set(test.files),'datasets')
        worst=0.
        for k in ref.files:
            x,y=ref[k],test[k]
            np.testing.assert_array_equal(x[:,:3],y[:,:3],err_msg=k)
            np.testing.assert_allclose(x[:,3:9],y[:,3:9],atol=1.e-4,rtol=2.e-6,err_msg=k)
            worst=max(worst,float(abs(x[:,3:5]-y[:,3:5]).max()))
        print('exact times and decisions, maximum absolute forecast difference',worst)

def main(full):
    if not __debug__:raise RuntimeError('tests require Python without -O')
    card=verify_locks()
    card_summary(card)
    with TemporaryDirectory() as work:
        p=Path(work)
        observed16.compute(p/'obs')
        for f in ('requests.csv','summary.csv'):
            compare_csv(DOC/'observed'/f,p/'obs'/f)
        if full:
            compare(load(CONFIG),json.loads(json.dumps(train_only())))
            run(p/'repeat',('gru','stop'),ALL)
            compare_raw(p/'repeat/trace.npz')
            with np.load(DOC/'board/trace.npz',allow_pickle=False) as ref:export(data(),p/'audit',ref)
            for name in ('groups','paired','voyages'):
                compare_csv(DOC/f'{name}.csv',p/'audit'/f'{name}.csv')
            compare(load(DOC/'decision.json'),load(p/'audit/decision.json'))
            from .fast16 import compute
            from .quota16 import run as rank
            compare(load(DOC/'fast/results.json'),compute())
            rows=list(rank())
            with (p/'quota.csv').open('w',newline='') as h:
                writer=csv.DictWriter(h,fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            compare_csv(DOC/'fast/quota.csv',p/'quota.csv')
    if (DOC/'pace/report.json').exists():
        from .pace16 import score
        report=load(DOC/'pace/report.json')
        require(report['meta']['paced'] is True,'paced marker')
        compare(report['results'],score(DOC/'pace/trace.jsonl'))
    if (DOC/'health/long16/summary.json').exists():
        from .health16 import check_guarded, process, dump
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            a,t=process(DOC/'health/long16')
            dump(out,a,t)
            compare(load(DOC/'health/audit.json'),a)
            if (DOC/'health/liveguard').exists():check_guarded(DOC/'health/liveguard')
    print('STABIL V1.6 OK')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    main(p.parse_args().full)
