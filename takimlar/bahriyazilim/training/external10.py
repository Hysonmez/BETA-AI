"""Retrospective cross-vessel transfer. Uses public DMIAN test, no fit. Outputs location-free cuts."""
from pathlib import Path
import numpy as np, json, hashlib
from src.evaluate10 import Candidate, Planner, choose, ROOT, mean_change
from src.stable08 import Stable
from src.task import encode
HASH=json.loads((ROOT/'docs/dm-sources09.json').read_text())
def read(i,name):
    f=ROOT/'run/dmian'/f'{i}-{name}.npy'
    key=f'test/trajectory_{i:02d}/{name}_data.npy'
    if hashlib.sha256(f.read_bytes()).hexdigest()!=HASH[key]:raise ValueError('source')
    a=np.load(f,allow_pickle=False)
    if not np.isfinite(a).all() or np.any(np.diff(a[:,-1])<=0):raise ValueError(key)
    return a
def blocks(a):
    a=a[:len(a)//10*10].reshape(-1,10,7)
    g=np.rad2deg(a[:,:,3:6])
    t=a[:,:,-1]
    return t[:,-1],t.mean(1),g.mean(1).astype('f'),np.sqrt(np.square(g).sum(-1).mean(1))
def interp(t,a,cols):
    pos=np.searchsorted(a[:,-1],t)
    if not 0<pos<len(a) or a[pos,-1]-a[pos-1,-1]>.2:return None
    r=(t-a[pos-1,-1])/(a[pos,-1]-a[pos-1,-1])
    return a[pos-1,cols]*(1-r)+a[pos,cols]*r
def observed(g):
    for j in range(10):
        h=g[j:j+20]
        if j==9 or np.linalg.norm(h[-1])<=.75*encode(h)[1][0]:return j
def old_slot(model,g):
    for j in range(10):
        if model.choose(g[j:j+20],j)[0]:return j
def outcomes(t,others,gt,dvl):
    out={}
    for k,(_,centers,_,speed) in enumerate(others,2):
        j=np.abs(centers-t).argmin()
        if abs(centers[j]-t)<=.06:out[f'imu{k}']=float(speed[j])
    yaw=interp(t,gt,12)
    if yaw is not None:out['yaw']=float(abs(np.rad2deg(yaw)))
    j=abs(dvl[:,-1]-t).argmin()
    ref=interp(dvl[j,-1],gt,slice(0,2))
    if abs(dvl[j,-1]-t)<=.1 and ref is not None:
        out.update(dvl=float(np.linalg.norm(dvl[j,:2]-ref)),match=int(j))
    return out
def data(i):
    end,center,g,y=blocks(read(i,'imu1'))
    others=[blocks(read(i,k)) for k in ('imu2','imu3')]
    gt,dvl=read(i,'ground_truth'),read(i,'dvl')
    all_ix=np.arange(19,len(end)-11,50)
    ix=np.array([j for j in all_ix if np.all(abs(np.diff(end[j-19:j+12])-.1)<=.06)])
    h=ix[:,None]+np.arange(-19,10)
    targets=ix[:,None]+np.arange(2,12)
    labels=[[outcomes(center[j],others,gt,dvl) for j in row] for row in targets]
    arrays=dict(ix=ix,g=g[h],t=end[h]-end[h][:,:1],speed=y[targets],excluded=len(all_ix)-len(ix))
    for k in ('imu2','imu3','yaw','dvl','match'):
        arrays[k]=np.array([[d.get(k,-1.) for d in row] for row in labels])
    return arrays
def run(i,net,old,d):
    app=Planner(net)
    rows=[]
    for n,h in enumerate(d['g']):
        if n and d['ix'][n]!=d['ix'][n-1]+50:app.reset()
        res=choose(app,h)
        j=res['slot']
        idx={'now':0,'gru':j,'observed':observed(h),'v08':old_slot(old,h)}
        row=dict(trip=i,index=n,decision=res['decision'],bound=res['upper'])
        for k,s in idx.items():
            row[k]=dict(slot=s,wait=float(d['t'][n,19+s]-d['t'][n,19]),
                        **{m:float(d[m][n,s]) for m in ['speed','imu2','imu3','yaw','dvl','match']})
        app.cal.observe(res['estimate'],row['gru']['speed'])
        rows.append(row)
    return rows
def report(rows):
    report={}
    for k in ('observed','v08','gru'):
        stats=dict(wait=float(np.mean([r[k]['wait'] for r in rows])))
        for m in ('speed','imu2','imu3','yaw','dvl'):
            valid=[r for r in rows if min(r['now'][m],r[k][m])>=0]
            a,b=np.array([(r['now'][m],r[k][m]) for r in valid]).T
            stats[m]=dict(n=len(a),excluded=len(rows)-len(a),mean0=float(a.mean()),mean1=float(b.mean()),gain=mean_change(a,b),
                better=int(sum(a>b)),same=int(sum(a==b)),worse=int(sum(a<b)))
        report[k]=stats
    report['advisory']=dict(accepted=sum(r['decision']=='oner' for r in rows),
           wrong=sum(r['decision']=='oner' and r['gru']['speed']>1.5 for r in rows),
           covered=sum(r['bound']>=r['gru']['speed'] for r in rows),n=len(rows))
    return report
if __name__=='__main__':
    import sys
    net,old=Candidate(),Stable()
    results={};rows=[]
    for i in range(1,6):
        f=ROOT/'data'/f'dm09-{i}.npz'
        if '--prepare' in sys.argv:np.savez_compressed(f,**data(i))
        with np.load(f,allow_pickle=False) as d:
            z=dict(d)
        sample=run(i,net,old,z)
        results[str(i)]=dict(excluded=int(z['excluded']),**report(sample))
        rows+=sample
    results.update(all=report(rows),rows=rows)
    (ROOT/'run/external10.json').write_text(json.dumps(results,allow_nan=False,indent=2)+'\n')
    print(results['all']['gru'],results['all']['advisory'])
