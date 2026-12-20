"""Validate saved real-device decisions against immutable targets and the previous policy."""
import argparse,csv,io,json,tempfile
from pathlib import Path
import numpy as np
from .rapid19 import check_bundle,run as rapid
from .replay19 import ALL,COLS,DOC,ROOT,stats,cases,clips,run

FIXED=[0,1,2,5,6,7,8,10,11,20,24,27,28,29,30,35]
SCORES=[3,4,12,13,14,15,16,17,18,19,21,22,23,31,32,33,34,36]

def require(cond,reason):
    if not cond:raise ValueError(reason)

def parity(a,b):
    require(a.shape==b.shape and np.isfinite(b).all(),'different inputs')
    np.testing.assert_array_equal(a[:,FIXED],b[:,FIXED])
    np.testing.assert_allclose(a[:,SCORES],b[:,SCORES],rtol=2.e-4,atol=.0002)
    return float(np.abs(a[:,3:5]-b[:,3:5]).max())

def summary(traces,other):
    f=io.StringIO()
    write=csv.writer(f,lineterminator='\n')
    write.writerow(['group','n','reachable','correct18','wrong18','correct19','wrong19','late19',
                     'added_correct','lost_correct','prevented_wrong','new_wrong','mean_change_percent','hf'])
    for group in ALL:
        keys=['.'+group+'.'+k for k,*_ in cases(group)]
        a=np.concatenate([traces['v19'+tag] for tag in keys])
        b=np.concatenate([other['v18'+tag] for tag in keys])
        np.testing.assert_array_equal(a[:,[0,1,5,6,7,8]],b[:,[0,1,5,6,7,8]])
        x,y=a[:,2]==1,b[:,2]==1
        good=(a[:,6]<=1.5)&(a[:,7]<=.9000001)
        s=stats(a)
        write.writerow([group,s['n'],s['reachable'],int(sum(y&good)),int(sum(y&~good)),s['correct'],s['wrong'],s['late'],
            int(sum(x&~y&good)),int(sum(y&~x&good)),int(sum(~x&y&~good)),int(sum(x&~y&~good)),round(s['gain'],7),s['hf']])
    return f.getvalue()

def check(full=False):
    lock=check_bundle()
    root=DOC/'board'
    m=json.loads((root/'metrics.json').read_text())
    require(m['lock']==lock and m['columns']==COLS and m['machine']=='aarch64','device metadata')
    given=np.load(root/'trace.npz',allow_pickle=False)
    old=np.load(ROOT/'docs/v18/board/trace.npz',allow_pickle=False)
    require(summary(given,old)==(DOC/'comparisons.csv').read_text(),'paired outcomes')
    observed=set()
    total=0
    for group in ALL:
        rows=[]
        for key,ix,g,y,t in cases(group):
            tag='v19.'+group+'.'+key
            a=given[tag]
            observed.add(tag)
            require(a.shape==(len(ix),len(COLS)) and np.isfinite(a).all(),tag)
            i=np.arange(len(ix))
            j=a[:,1].astype(int)
            require(((j>=0)&(j<=8)&(a[:,1]==j)).all(),tag)
            raw=clips(group,key,ix,g,y,t)
            np.testing.assert_array_equal(a[:,0],ix)
            np.testing.assert_array_equal(a[:,[5,6,7]],np.column_stack([y[:,0],y[i,j],t[i,j]]))
            possible=(y<=1.5)&(t<=.9000001)
            np.testing.assert_array_equal(a[:,28],possible[:,:9].any(1))
            np.testing.assert_array_equal(a[:,8],possible.any(1))
            np.testing.assert_array_equal(a[:,20],np.full(len(i),int(raw is not None)))
            if raw is not None:
                np.testing.assert_allclose(a[:,36],raw[1][i,j])
                require((a[a[:,2]==1,21]>=.90).all(),tag+' HF score')
            yes=a[:,2]==1
            require((a[yes,3:5]<=1.50).all(),tag+' estimate')
            require((a[:,29]==0).all(),tag+' preemption')
            np.testing.assert_allclose(a[:,17:20].sum(1),1.,atol=1.e-6)
            rows.append(a)
            total+=len(ix)
        for k,v in stats(np.concatenate(rows)).items():
            np.testing.assert_allclose(v,m['summary']['v19.'+group][k],rtol=1.e-6)
    require(total==12496 and observed==set(given.files),'missing or extra rows')
    h=json.loads((root/'v19-durum.json').read_text())
    require(h['durum']=='basarili' and h['sonuc']['ornek_sayisi']==3286,'official harness')
    x=np.concatenate([given['v19.legacy.'+k] for k,*_ in cases('legacy')])
    s=stats(x)
    np.testing.assert_allclose(s['gain'],h['sonuc']['metrik_degeri'])
    for a,b in [('approved','yes'),('wrong','wrong'),('on_time_correct','correct'),('late','late')]:
        require(h['sonuc']['ek_metrikler'][a]==s[b],a)
    with np.load(root/'official.npz',allow_pickle=False) as f:
        parity(x,f['decisions'])
    print('Verified targets, decisions, comparisons, harness:',total)
    if full:
        with tempfile.TemporaryDirectory() as d:
            for label,func in [('reference',run),('fused',rapid)]:
                target=Path(d)/label
                if label=='reference':func(target,ALL,'local','full')
                else:func(target,ALL,'local')
                with np.load(target/'trace.npz',allow_pickle=False) as f:
                    require(set(f.files)==observed,label)
                    print(label,'max absolute estimate difference',max(parity(given[k],f[k]) for k in observed))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    check(p.parse_args().full)
