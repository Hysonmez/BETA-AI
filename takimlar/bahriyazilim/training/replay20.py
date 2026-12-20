"""Paired replay. The model only sees closed histories. The assessor owns future labels."""
from pathlib import Path
import argparse,csv,json,hashlib,platform,time
import numpy as np
from src.upgrade20 import Team,FOLDER,ROOT
from .replay110 import ALL,POHANG,signals,cases,verify,check,DOC

def trial(team,g,hf,six):
    chosen=None
    bookmark=None
    for j in range(9):
        gyro=hf[10*j:10*j+80] if hf is not None else None
        full=six[10*j:10*j+200] if six is not None else None
        start=time.perf_counter_ns()
        event=team.step(g[j:j+20],j,gyro,full)
        if 'passive_slot' in event:
            if bookmark is not None or event['passive_slot']!=j:raise ValueError('bookmark')
            bookmark=j
        if event['state']=='selected':
            ms=(time.perf_counter_ns()-start)/1.e6
            if chosen is not None:raise RuntimeError('two selections')
            chosen=event
        if all(team.decisions):break
    if chosen is None or not all(team.decisions):raise RuntimeError('incomplete decision')
    if bookmark!=team.decisions[3]['slot']:raise ValueError('missing passive target')
    return chosen,ms

def settle(team,key,ix,y,t,lead,event,ms):
    # The first four outcomes belong entirely to the V1.10 shadow.
    slots=[d['slot'] for d in team.decisions]
    b,j=slots[-2:]
    if not (j==event['slot'] and min(slots)>=0 and max(slots)<=8):raise ValueError('alignment')
    old=team.decisions[-2]['decision']=='oner'
    yes=event['decision']=='oner'
    if yes and not (0<=event['estimate']<=event['upper']<=1.5):raise ValueError('invalid margin')
    team.finish(y[slots],t[slots])
    good=(y[:9]<=1.5)&(t[:9]<=.9000001)
    return dict(key=key,ix=int(ix),reachable=int(good.any()),first=y[0],
          base_slot=b,base_yes=int(old),base_ok=int(good[b]),base_rms=y[b],passive_rms=y[b],
          slot=j,yes=int(yes),ok=int(good[j]),rms=y[j],delay=t[j],lead_ms=lead[j] if lead is not None else 0.,
          origin=event['source20'],calls=event['transition_calls'],mu=event['estimate'],
          upper=event['upper'],score=event.get('score',0.),step_ms=ms)

def series(team,group,key,ix,g,y,t):
    check(ix,g,y,t)
    raw,six=signals(group,key,ix,g,y,t)
    team.reset()
    rows=[]
    for i,index in enumerate(ix):
        if i and key not in POHANG and index-ix[i-1]!=50:team.reset()
        event,ms=trial(team,g[i],raw[0][i] if raw is not None else None,
                       six[i] if six is not None else None)
        row=settle(team,key,index,y[i],t[i],raw[1][i] if raw is not None else None,event,ms)
        rows.append(dict(group=group,**row))
    return rows

def fresh(team,folder):
    from .import_voyage20 import voyages,segments
    rows=[]
    for key,t,x in voyages(folder):
        for begin,stop in segments(t):
            team.reset()
            for i in range(begin,stop-299,500):
                h=x[i:i+280]
                g=h[:,:3].astype('d').reshape(28,10,3).mean(1).astype('f')
                event,ms=trial(team,g,None,h)
                start=i+210+10*np.arange(9)
                target=x[start[:,None]+np.arange(10),:3].astype('d')
                y=np.sqrt(np.square(target).sum(-1).mean(1))
                dt=(t[start+9]-t[start[0]+9])*1.e-9
                lead=(t[start]-t[start-11])*1.e-6
                r=settle(team,key,i,y,dt,lead,event,ms)
                rows.append(dict(group='new',**r))
    if not rows:raise ValueError('empty stream')
    return rows

def summary(rows):
    a=lambda k:np.asarray([r[k] for r in rows])
    y,b=a('yes').astype(bool),a('base_yes').astype(bool)
    ok,base=a('ok').astype(bool),a('base_ok').astype(bool)
    total=lambda z:int(z.sum())
    gain=lambda k:round(float(100*(1-a(k).mean()/a('first').mean())),4)
    return dict(n=len(rows),reachable=total(a('reachable')),base_correct=total(b&base),
        base_wrong=total(b&~base),correct=total(y&ok),wrong=total(y&~ok),
        new_correct=total(y&ok&~(b&base)),lost=total(b&base&~(y&ok)),
        new_wrong=total(y&~ok&~(b&~base)),prevented=total(b&~base&~(y&~ok)),
        after_abstain=total(y&~b&(a('slot')>a('base_slot'))),
        base_motion_gain=gain('base_rms'),passive_gain=gain('passive_rms'),expiry_as_target_gain=gain('rms'),expired=total(a('origin')=='expired'),
        calls=total(a('calls')),late=total(y&(a('delay')>.9000001)),
        computation_over20=total(y&(a('step_ms')>20)),max_wait_s=round(float(a('delay').max()),6))

def save(rows,out):
    with (out/'requests.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    obj={k:summary([r for r in rows if r['group']==k]) for k in dict.fromkeys(r['group'] for r in rows)}
    (out/'metrics.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def run(out,groups,folder=FOLDER,new=None,profile='balanced'):
    lock=verify()
    team=Team(folder,profile=profile)
    out.mkdir(parents=True,exist_ok=False)
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    paths=[ROOT/'src/upgrade20.py',Path(__file__),folder/'policy.json',folder/'transition.onnx']
    info=dict(profile=profile,machine=platform.machine(),python=platform.python_version(),numpy=np.__version__,
              base=lock,inputs={f.name:sha(f) for f in paths})
    (out/'run.json').write_text(json.dumps(info,indent=2)+'\n')
    rows=[]
    with np.load(DOC/'board/trace.npz',allow_pickle=False) as gold:
        for name in groups:
            data=[]
            for key,*signals0 in cases(name):
                r=series(team,name,key,*signals0)
                prev=gold['v110.'+name+'.'+key]
                np.testing.assert_array_equal(prev[:,:3],[[s['ix'],s['base_slot'],s['base_yes']] for s in r])
                data.extend(r)
            rows.extend(data);save(rows,out)
            print(name,summary(data),flush=True)
    if new:
        data=fresh(team,new)
        rows.extend(data);save(rows,out)
        print('new',summary(data),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--groups',nargs='*',choices=ALL,default=ALL)
    p.add_argument('--model',type=Path,default=FOLDER)
    p.add_argument('--new',type=Path)
    p.add_argument('--profile',choices=['balanced','strict','without_new'],default='balanced')
    a=p.parse_args()
    run(a.out,a.groups,a.model,a.new,a.profile)
