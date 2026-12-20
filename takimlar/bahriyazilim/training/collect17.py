"""Merge three raw, scope-limited O1 CPU replays without changing decision data."""
import argparse,csv,hashlib,json,shutil
from pathlib import Path
import numpy as np
from .replay17 import OLD,NEW,DOC,verify,cases,baseline
from .panel17 import extract

def read(f):
    return json.loads(f.read_text())
def dump(f,d):
    f.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def merge(folder):
    board=DOC/'board'
    board.mkdir(exist_ok=True)
    rows={}
    stats={}
    scope={}
    meta={}
    for sub in ('reference','wave','other'):
        d=folder/sub
        f=d/'trace.npz'
        m=read(d/'metrics.json')
        if sub!='reference' and m['lock']!=verify():raise ValueError('wrong lock')
        for key in ('machine','numpy','runtime','engine','python'):
            if key in meta and meta[key]!=m[key]:raise ValueError(key)
            meta[key]=m[key]
        if sub=='reference':meta['columns']=m['columns']
        scope[sub]=dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest(),lock=m.get('lock'))
        with np.load(f,allow_pickle=False) as z:
            for target,source in [(rows,z),(stats,m['summary'])]:
                for key in source:
                    a,b=key.split('.',1)
                    k={'gru':'v14','stop':'v16'}.get(a,a)+'.'+b
                    if k in target:raise ValueError('duplicate')
                    target[k]=source[key]
    meta.update(lock=verify(),board='O1-11',sources=scope,summary=stats)
    if len(stats)!=27 or len(rows)!=3*sum(len(list(cases(g))) for g in OLD+NEW):raise ValueError('incomplete')
    extract(rows,meta)
    if sum(len(v) for v in rows.values())!=34170:raise ValueError('missing decisions')
    official=read(folder/'official/bahriyazilim/durum.json')
    result=official['sonuc']
    s=stats['v17.legacy']
    if official['durum']!='basarili' or not np.isclose(result['metrik_degeri'],s['gain']):raise ValueError('scoring')
    for k,q in [('late','late'),('wrong','wrong'),('approved','yes'),('on_time_correct','correct')]:
        if result['ek_metrikler'][k]!=s[q]:raise ValueError('official '+k)
    # Compare the unmodified evaluation harness with the direct CPU application.
    original=read(folder/'official/bahriyazilim/cikti/kararlar.json')['rows']
    if len(original)!=3286:raise ValueError('incorrect n')
    labels={(r['key'],r['ix']):(r['slot'],int(r['yes'])) for r in original}
    for k,a in rows.items():
        if k.startswith('v17.legacy.'):
            for row in a:
                if labels[k.split('.',2)[2],int(row[0])]!=tuple(row[1:3]):raise ValueError('official decision')
    np.savez_compressed(board/'trace.npz',**rows)
    dump(board/'metrics.json',meta)
    dump(board/'v17-durum.json',official)
    dump(board/'duration.json',read(folder/'duration/summary.json'))
    (board/'identity.txt').write_text((folder/'identity.log').read_text())
    h=DOC/'high/o1'
    h.mkdir(parents=True,exist_ok=True)
    for f in ['summary.json','trace.csv']:shutil.copyfile(folder/'high'/f,h/f)
    tab=[]
    for k,a in rows.items():
        name,group,key=k.split('.',2)
        tab.append(dict(method=name,group=group,source=key,**baseline.describe(a)))
    with (board/'voyages.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=tab[0].keys())
        w.writeheader()
        w.writerows(tab)
    print('34,170 trace rows and 3,286 competition decisions verified')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    merge(p.parse_args().folder)
