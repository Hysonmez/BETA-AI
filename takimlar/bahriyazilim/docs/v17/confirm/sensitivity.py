"""Prefix-only odds for fixed 1.5 deg/s and 900 ms. No actuator."""
from pathlib import Path
import csv,json,argparse,hashlib
import numpy as np
from src.confirm17 import ROOT,GAPS,SEEDS,L,inputs,WEIGHTS,DOC
from training.fetch11 import partition
MODES=('gyro','six')

def load(path,i):
    f=path/f'{i}-imu1.npy'
    h=json.loads((ROOT/'docs'/f'dm11-{i}.json').read_text())
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h[f'{partition(i)}/trajectory_{i:02d}/imu1_data.npy']
    a=np.load(f,allow_pickle=False)
    assert a.shape[1]==7 and np.isfinite(a).all() and (np.diff(a[:,6])>0).all()
    return np.c_[np.rad2deg(a[:,3:6]),a[:,:3]],a[:,6]-a[0,6]


from training.eval14 import datasets
import onnxruntime as ort

def models(folder,mode):
    engines=[]
    for seed in SEEDS:
        f=folder/f'{mode}-{seed}.onnx'
        assert json.loads((DOC/(f.stem+'.json')).read_text())['sha256']==hashlib.sha256(f.read_bytes()).hexdigest()
        opts=ort.SessionOptions()
        opts.inter_op_num_threads=opts.intra_op_num_threads=1
        engines.append(ort.InferenceSession(str(f),sess_options=opts,providers=['CPUExecutionProvider']))
    return engines

def one(h,mode,nets,gap):
    x,s=inputs(h,mode)
    z=[]
    for model in nets:
        a=model.run(None,{'x':x})[0][:,GAPS.index(gap),:3]
        assert np.isfinite(a).all()
        z.append(np.c_[np.expm1(a[:,:2].clip(0,8))*s,1/(1+np.exp(-a[:,2].clip(-30,30)))])
    return np.mean(z,axis=0)

def score(h,t,ix,mode,nets):
    assert np.isfinite(h).all() and np.all(np.diff(t)>0)
    # Input at each gap ends strictly before target. For gap=10 target start is t+2.
    idx=10*(ix[:,None]+2+np.arange(10))
    tar=idx[:,:,None]+np.arange(10)
    uniq,inv=np.unique(idx[:,:9],return_inverse=True)
    z=np.zeros((len(uniq),len(GAPS),3))
    for a,gap in enumerate(GAPS):
        for j in range(0,len(uniq),1024):
            rows=uniq[j:j+1024,None]+np.arange(-L,0)-gap
            z[j:j+len(rows),a]=one(h[rows],mode,nets,gap)
    y=np.sqrt((h[tar,:3]**2).sum(3).mean(2))
    times=t[tar[:,:,-1]]
    dt=times-times[:,:1]
    leads=t[idx[:,:9,None]]-t[idx[:,:9,None]-np.array(GAPS)-1]
    return z[inv.reshape(idx[:,:9].shape)],y,dt,leads

def choices(z,gap,veto=False):
    a=GAPS.index(gap)
    strict=(z[:,:,a,1]<=1.5)&(z[:,:,a,2]>=.9)
    provisional=(z[:,:,0,2]>=.5) if veto else strict
    j=provisional.argmax(1)
    ok=(provisional.any(1)&strict[np.arange(len(j)),j])
    return j,ok

def results(z,y,dt,leads,gap,veto=False):
    a=GAPS.index(gap)
    j,ok=choices(z,gap,veto)
    r=np.flatnonzero(ok)
    act=y[r,j[r]]
    delay=dt[r,j[r]]
    slack=1000*leads[r,j[r],a]
    rms=z[:,:,a,0]
    p=z[:,:,a,2]
    truth=y[:,:9]<=1.5
    obs=np.sum((act<=1.5)&(delay<=.9000001))
    return dict(n=len(z),opp=int(((y<=1.5)&(dt<=.9000001)).any(1).sum()),yes=int(ok.sum()),
        wrong=int((act>1.5).sum()),late=int((delay>.9000001).sum()),correct=int(obs),
        lead_min_ms=float(slack.min()) if len(r) else None,lead_med_ms=float(np.median(slack)) if len(r) else None,
        p_max=float(p.max()),quiet_p_max=float(p[truth].max()) if truth.any() else None,
        mae=float(abs(rms-y[:,:9]).mean()),brier=float(((p-truth)**2).mean()),
        actual_coverage=float((z[:,:,a,1]>=y[:,:9]).mean()))

def dm_stream(root,group):
    for key,ix,g,y,t in datasets(group if group!='cal' else 'dev'):
        h,ts=load(root,int(key[-2:]))
        if group=='cal':
            use=(ix-19)*10>=(len(h)//20)*10
            ix,y,t=ix[use],y[use],t[use]
        yield key,h,ts,ix,y,t

def waves(folder,group):
    for item in json.loads((ROOT/'docs/v16/fast/cuts.json').read_text()):
        extra=item['cut'].startswith('cut-fast-')
        if extra!=(group=='extra'):continue
        f=folder/(('fast-' if extra else '')+item['key']+'.raw')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==item['sha256']
        a=np.loadtxt(f.read_bytes().splitlines()[1:-1],delimiter=',',usecols=range(7))
        ts=(a[:,0]-a[0,0])/1.e6
        h=np.c_[np.rad2deg(a[:,1:4]),a[:,4:]]
        ok=(np.diff(ts,prepend=-.01)>0)&(np.diff(ts,prepend=-.01)<=.04)
        start=np.arange(0,len(ts)-309,500)
        idx=np.array([i for i in start if ok[i:i+310].all() and (abs(np.diff(ts[i+9:i+310:10])-.1)<.06).all()])
        with np.load(ROOT/'docs/v16/fast'/item['cut'],allow_pickle=False) as b:
            yield item['key'],h,ts,idx//10+19,b['y'],b['t']

def records(dm,folder,mode,nets,group):
    streams=waves(folder,group) if group in ('canoe','extra') else dm_stream(dm,group)
    results=[]
    for k,h,t,ix,y,dt in streams:
        if group=='prior':
            x=np.arange(19,len(h)//10-11)
            np.testing.assert_array_equal(ix,x[::50])
            phase=(x-19)%50
        else:x=ix;phase=np.zeros(len(ix),dtype='i')
        data=score(h,t,x,mode,nets)
        np.testing.assert_allclose(y,data[1][phase==0],atol=2.e-5,rtol=2.e-5)
        np.testing.assert_allclose(dt,data[2][phase==0],atol=1.e-5)
        results.append((np.repeat(k,len(x)),phase,x,*data))
    return tuple(np.concatenate(a) for a in zip(*results))

def evaluate(root,folder,mode,weights):
    nets=models(weights,mode)
    rows=[]
    calls=[]
    for group in ('cal','prior','seen','canoe','extra'):
        keys,ph,ix,z,y,dt,s=records(root,folder,mode,nets,group)
        for gap in GAPS:
            for veto in ([False] if gap==10 else [False,True]):
                for phase in np.unique(ph):
                    mask=ph==phase
                    rows.append(dict(mode=mode,group=group,gap=gap,veto=int(veto),phase=int(phase),**results(z[mask],y[mask],dt[mask],s[mask],gap,veto)))
                j,ok=choices(z,gap,veto)
                ii=GAPS.index(gap)
                for r in np.flatnonzero(ok & ((ph==0)|(group=='prior'))):
                    calls.append(dict(mode=mode,group=group,key=keys[r],gap=gap,veto=int(veto),phase=int(ph[r]),
                        origin=int(ix[r]),slot=int(j[r]),target=int(ix[r]+j[r]+2),mu=float(z[r,j[r],ii,0]),
                        upper=float(z[r,j[r],ii,1]),p=float(z[r,j[r],ii,2]),actual=float(y[r,j[r]]),
                        delay_ms=float(dt[r,j[r]]*1e3),lead_ms=float(s[r,j[r],ii]*1e3)))
    return rows,calls

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('waves',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'run/sensitivity17')
    p.add_argument('--weights',type=Path,default=WEIGHTS)
    p.add_argument('--mode',choices=MODES,nargs='+',default=['six','gyro'])
    arg=p.parse_args()
    arg.out.mkdir(parents=True,exist_ok=True)
    for mode in arg.mode:
        r,c=evaluate(arg.source,arg.waves,mode,arg.weights)
        for kind,listing in [('summary',r),('calls',c)]:
            with (arg.out/f'{mode}-{kind}.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=listing[0].keys())
                w.writeheader()
                w.writerows(listing)
        for row in r:
            if row['phase']==0 and not row['veto']:print(*(row[k] for k in ('mode','group','gap','n','yes','correct','wrong','late')),round(row['p_max'],3),round(row['brier'],4),flush=True)
