"""Retrospective V17+HF audit. No fitting, threshold selection or label-based decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from src import wave17
from src.hf19 import Predictor, ROOT, DOC, LIMIT
from .choose17 import validation, selected
from .replay_hf19 import verify, gates, summarize, write_csv, DEADLINE
from .fetch11 import partition


def check_source(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError('wrong raw data: '+path.name)


def dm_input(dm,i):
    key=f'{partition(i)}/trajectory_{i:02d}/imu1_data.npy'
    path=dm/f'{i}-imu1.npy'
    check_source(path,json.loads((ROOT/f'docs/dm11-{i}.json').read_text())[key])
    data=np.load(path,allow_pickle=False)
    return np.rad2deg(data[:,3:6]),data[:,6]-data[0,6]


def canoe_input(path,digest):
    check_source(path,digest)
    data=np.loadtxt(path.read_bytes().splitlines()[1:-1],delimiter=',',usecols=(0,1,2,3))
    return np.rad2deg(data[:,1:4]),(data[:,0]-data[0,0])/1.e6


def calibration(dm,follow,pohang):
    known={r['key']:r for r in json.loads((ROOT/'docs/v17/sources.json').read_text()) if r['part']=='dev'}
    cache={}
    for key,ix,g,y,dt in validation('cal'):
        if key=='dev03':
            check_source(pohang,'256a316b25f235e942b2453d61cfdedc85b882c9e2887c5dc36979ef23b82079')
            with zipfile.ZipFile(pohang) as z:
                data=np.loadtxt(z.open('navigation/ahrs.txt'),usecols=(0,5,6,7))
            h,t=np.rad2deg(data[:,1:]),data[:,0]-data[0,0]
            group='cal-Pohang'
        elif key in ('dev10','dev11'):
            h,t=dm_input(dm,int(key[-2:]))
            group='cal-DMIAN'
        else:
            k=key.rsplit('-',1)[0]
            if k not in cache:
                cache[k]=canoe_input(follow/f'later-{k}.raw',known[k]['raw_sha'])
            h,t=cache[k]
            group='cal-CANOE'
        yield group,key,h,t,ix,(g,y,dt)


def segment(h,t):
    start=np.arange(0,len(h)-309,10)
    ends=start[:,None]+np.arange(9,310,10)
    can=np.all(np.abs(np.diff(t[ends])-.1)<.06,axis=1)
    return start[can]//10+19


def sources(dm,waves):
    for i in [*range(1,6),12,13]:
        h,t=dm_input(dm,i)
        ix=segment(h,t)
        if len(ix)!=len(h)//10-30:
            raise ValueError('original phase grid')
        yield 'prior' if i<6 else 'seen',f'DMIAN-{i:02d}',h,t,ix,None
    for entry in json.loads((ROOT/'docs/v16/fast/cuts.json').read_text()):
        extra=entry['cut'].startswith('cut-fast-')
        k=('fast-' if extra else '')+entry['key']
        h,t=canoe_input(waves/(k+'.raw'),entry['sha256'])
        ix=segment(h,t)
        gaps=np.cumsum(np.r_[0,(np.diff(t,prepend=-.01)>.04).astype(int)])
        row=(ix-19)*10
        ix=ix[gaps[row+310]==gaps[row]]
        if len(ix[(ix-19)%50==0])!=entry['n']:
            raise ValueError('original CANOE alignment')
        yield 'extra' if extra else 'canoe',k,h,t,ix,None
    for i in range(6,12):
        h,t=dm_input(dm,i)
        if i<10:
            part=slice(int(len(t)*.8),None)
        else:
            half=len(t)//2
            part=slice((half+1)//2,half)
        h,t=h[part],t[part]
        yield 'hf-cal-rough' if i<10 else 'hf-cal-mild',f'DMIAN-{i:02d}',h,t,segment(h,t),None


def features(h,t,ix,ref):
    if not (np.all(np.diff(t)>0) and np.isfinite(h).all()):
        raise ValueError('clock')
    end=(ix[:,None]+1+np.arange(9))*10
    targets=(ix[:,None]+2+np.arange(10))*10
    raw=h[targets[:,:,None]+np.arange(10)]
    y=np.sqrt(np.square(raw).sum(3).mean(2))
    finish=t[targets+9]
    dt=finish-finish[:,:1]
    lead=(t[targets[:,:9]]-t[end-1])*1000
    uniq,back=np.unique(end,return_inverse=True)
    back=back.reshape(end.shape)
    a=h[uniq[:,None]+np.arange(-200,0)]
    g=a.reshape(-1,20,10,3).mean(2).astype('f')
    if ref is not None:
        check,truth,clock=ref
        np.testing.assert_allclose(y,truth,atol=.00002,rtol=.00002)
        np.testing.assert_allclose(dt,clock,atol=.00001)
        for j in range(9):
            np.testing.assert_allclose(g[back[:,j]],check[:,j:j+20],atol=.00002,rtol=.00002)
            g[back[:,j]]=check[:,j:j+20]
        y,dt=truth,clock
    return a[:,-80:].astype('f'),g,back,y,dt,lead


def counts(flags,actual,delay):
    y=actual[flags]
    late=delay[flags]>DEADLINE
    return dict(yes=len(y),correct=int(((y<=LIMIT)&~late).sum()),wrong=int((y>LIMIT).sum()),late=int(late.sum()))


def score(p,model,cfg,h,t,ix,ref):
    a,g,back,y,dt,lead=features(h,t,ix,ref)
    z=[]
    hh=[]
    for i in range(0,len(g),512):
        out=p.batch(a[i:i+512])
        hh.append(np.stack([out[k] for k in ('mu','upper','prob')],axis=1))
        z.append(model.infer(g[i:i+512]))
    z=np.concatenate(z)[back]
    hf=np.concatenate(hh)[back]
    rough=np.sqrt(np.square(g.astype('d')).sum(2).mean(1))[back]
    slot=selected(cfg,z)
    return slot,z,hf,rough,y,dt,lead


def chosen(cfg,ix,slot,z,hf,rough,y,dt,lead):
    ids=np.arange(len(ix))
    base=z[ids,slot]
    mu=base[:,0]
    picked=y[ids,slot]
    delay=dt[ids,slot]
    point=z[:,:,0]<=LIMIT
    strict=(hf[:,:,1]<=LIMIT)&(hf[:,:,2]>=.90)
    joint=point&strict
    yes=joint[ids,slot]
    rough_slot=rough[ids,slot]>LIMIT
    rough_init=rough[:,0]>LIMIT
    # Follow the original shadow planner's calibration path. Never feed the
    # post-hoc combined recommendation or another slot's label to it.
    v17=np.zeros(len(ix),dtype=bool)
    high=np.zeros(len(ix))
    for i,k in enumerate(ix):
        if i==0 or k-ix[i-1]!=50:
            state=wave17.Calibration(cfg)
        scale=max(.025+.05*mu[i],base[i,21]-mu[i])
        high[i]=mu[i]+state.margin_factor()*scale
        v17[i]=high[i]<=LIMIT
        state.commit(mu[i],scale,bool(v17[i]))
        state.observe(mu[i],float(picked[i]))
    gate=yes&(v17|rough_init)
    flags=dict(v17=v17,joint=yes,extra=yes&~v17,union=yes|v17,
               start_rough=yes&rough_init,selected_rough=yes&rough_slot,
               extra_start_rough=(yes&~v17&rough_init),extra_selected_rough=(yes&~v17&rough_slot),
               gated=gate)
    m=dict(n=len(ix),opportunities=int(((y<=LIMIT)&(dt<=DEADLINE)).any(1).sum()),
           rough_init=int(rough_init.sum()),rough_slot=int(rough_slot.sum()))
    def add(k,f,actual,elapsed):
        m.update({k+'_'+col:v for col,v in counts(f,actual,elapsed).items()})
    for key,flag in flags.items():
        add(key,flag,picked,delay)
    for key,flag in [('all_slots_joint',joint),('all_slots_rough',joint&(rough>LIMIT))]:
        add(key,flag,y[:,:9],dt[:,:9])
    # A high-confidence hit may precede V17. Never wait beyond V17 to find one.
    first=(hf[:,:,0]<=LIMIT)&(hf[:,:,2]>=.98)&(np.arange(9)<=slot[:,None])
    eligible=first.any(1)
    j2=np.where(eligible,first.argmax(1),slot)
    compound=eligible|gate
    add('first98',eligible,y[ids,j2],dt[ids,j2])
    add('compound',compound,y[ids,j2],dt[ids,j2])
    add('compound_rough',compound&rough_init,y[ids,j2],dt[ids,j2])
    # Separate retrospective ablation with an extra upper bound on the fast path.
    bounded=first & (hf[:,:,1]<=LIMIT)
    j3=np.where(bounded.any(1),bounded.argmax(1),slot)
    add('bounded',bounded.any(1)|gate,y[ids,j3],dt[ids,j3])
    calls=[]
    for i in np.flatnonzero(yes|compound):
        j=slot[i]
        k=j2[i]
        calls.append(dict(origin=int(ix[i]),target=int(ix[i]+j+2),slot=int(j),
            rms0=rough[i,0],rms=rough[i,j],v17_mu=mu[i],v17_upper=high[i],
            joint=int(yes[i]),gated=int(gate[i]),additional=int(yes[i] and not v17[i]),
            hf_mu=hf[i,j,0],hf_upper=hf[i,j,1],prob=hf[i,j,2],
            value=picked[i],delay_ms=1000*delay[i],lead_ms=lead[i,j],
            wrong=int(picked[i]>LIMIT),late=int(delay[i]>DEADLINE),
            compound=int(compound[i]),first98=int(eligible[i]),second_target=int(ix[i]+k+2),
            second_value=y[i,k],second_delay_ms=1000*dt[i,k],second_lead_ms=lead[i,k]))
    return m,calls


def merge(rows):
    return {k:sum(a[k] for a in rows) for k in rows[0] if k not in ('group','key','phase')}


def run(dm,follow,pohang,waves,dest):
    from itertools import chain
    lock=verify()
    p=Predictor()
    cfg=wave17.Settings.load()
    model=wave17.Network(cfg.seeds)
    groups={}
    calls=[]
    stand=[]
    unique={}
    for group,key,h,t,ix,ref in chain(calibration(dm,follow,pohang),sources(dm,waves)):
        print('processing',group,key,flush=True)
        raw=score(p,model,cfg,h,t,ix,ref)
        phase=(ix-19)%50 if ref is None else np.zeros(len(ix),dtype=int)
        if group in ('prior','seen','canoe','extra'):
            zero=phase==0
            if group in ('canoe','extra'):
                file=ROOT/f'docs/v16/fast/cut-{key}.npz'
                with np.load(file,allow_pickle=False) as z:
                    np.testing.assert_allclose(raw[4][zero],z['y'],atol=.00002)
                    np.testing.assert_allclose(raw[5][zero],z['t'],atol=.00001)
            else:
                file=ROOT/f'data/motion11-{int(key[-2:])}.npz'
                with np.load(file,allow_pickle=False) as z:
                    np.testing.assert_array_equal(ix[zero],z['ix'])
                    np.testing.assert_allclose(raw[4][zero],z['speed'],atol=.00002)
                    np.testing.assert_allclose(raw[5][zero],z['t'],atol=.00001)
                with np.load(ROOT/'docs/v18/board/trace.npz',allow_pickle=False) as z:
                    np.testing.assert_array_equal(raw[0][zero],z[f'v17.{group}.{key}'][:,1])
        for a in np.unique(phase):
            mask=phase==a
            args=[x[mask] for x in raw]
            m,requests=chosen(cfg,ix[mask],*args)
            groups.setdefault(group,[]).append(dict(group=group,phase=int(a),key=key,**m))
            if ref is None:
                for method,flag in gates(args[2],p.cutoff).items():
                    standalone=summarize(args[2],flag,args[4],args[5],args[6])
                    stand.append(dict(group=group,key=key,phase=int(a),method=method,**standalone))
            for item in requests:
                rec=dict(group=group,key=key,phase=int(a),**item)
                if a==0 or group=='prior':
                    calls.append(rec)
                if item['joint']:
                    unique.setdefault(group,{})[(key,item['target'])]=item['wrong']
    totals={}
    for group,rows in groups.items():
        first=merge([r for r in rows if r['phase']==0])
        total=merge(rows)
        if group in unique:
            total['distinct_pairs']=len(unique[group])
            total['distinct_wrong']=sum(unique[group].values())
        totals[group]=dict(original=first,all=total)
        print(group,[(k,first[k+'_correct'],first[k+'_wrong']) for k in ('v17','joint','gated','compound')])
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'counts.json').write_text(json.dumps(dict(lock=lock,summary=totals),indent=2,allow_nan=False)+'\n')
    write_csv(dest/'groups.csv',[r for rows in groups.values() for r in rows])
    write_csv(dest/'calls.csv',calls)
    write_csv(dest/'phase.csv',stand)
    # IMU2/3 are inspected only here, after all decisions.
    equivalent={}
    with np.load(ROOT/'docs/v16/predictability/blocks.npz',allow_pickle=False) as data:
        for r in calls:
            if r['group']!='prior' or not r['joint']:
                continue
            key,k=r['key'],r['target']
            label=str(int(key[-2:]))+'_'
            row=equivalent.setdefault((key,k),dict(key=key,target=k,phases=[],lead_ms=r['lead_ms'],
                **{f:float(data[label+f][k]) for f in ('speed','imu2','imu3','alt','skew2','skew3')}))
            np.testing.assert_allclose(row['speed'],r['value'],atol=.00002)
            row['phases'].append(r['phase'])
    (dest/'distinct.json').write_text(json.dumps(list(equivalent.values()),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('dm','follow','pohang','waves','dest'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))

