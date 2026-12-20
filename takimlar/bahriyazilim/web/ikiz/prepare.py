"""Prepare location-free, timestamped replay tracks. Never load GPS or absolute pose."""
import json,sys,hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
root=Path(sys.argv[1] if len(sys.argv)>1 else base.parent/'bahrirota-stabil-v11-inceleme/STABIL').resolve()
sys.path.insert(0,str(root))
import numpy as np
from src.mission10 import Planner
from src.predict09 import Candidate
from training.buffers11 import source
from training.external10 import blocks
from training.score11 import read
from src.quality11 import Scorer

def frame(t,g,rms,r):
    e=None
    if r['state'] in ('selected','wait'):
        if r.get('fallback'):raise ValueError('model fault')
        e=[('w' if r['state']=='wait' else 'y' if r['decision']=='oner' else 'n'),
           r['slot'],round(r['estimate'],5),round(r['upper'],5),[round(v,4) for v in r['forecast']],r['cause']]
    if r['state']=='reset':e=['x']
    return [round(float(t),5),*[round(float(x),5) for x in g],round(float(rms),5),e]

def ship(i,net,dvl):
    a=source(i,'imu1')
    end,center,g,speed=blocks(a)
    planner=Planner(net)
    rows=[frame(t-end[0],g[k],speed[k],planner.push(t-end[0],g[k],speed[k])) for k,t in enumerate(end)]
    # The direction of the accelerometer constrains long-term roll/pitch in the renderer only.
    acc=a[:10*len(rows),:3].reshape(-1,10,3).mean(axis=1)
    for row,vector in zip(rows,acc):
        row.append([round(float(x),5) for x in vector])
    events=[]
    if i in (12,13):
        for n,t,v,r,y,total in read(i):
            choice=dvl.choose(t,v,r)
            start=2.+5*n-(end[0]-a[0,-1])
            events.append([round(start+.9,4),n+1,choice.index,np.round(t,4).tolist(),
                [round(float(x),5) for x in y],np.round(np.linalg.norm(v[:,:2],axis=1),4).tolist()])
    print('trip',i,len(rows),sum(bool(q[5]) and q[5][0]=='y' for q in rows),len(events))
    return dict(key=f'd{i}',name=f'H2OmniX · Seyir {i:02d}',rows=rows,dvl=events)

def card():
    data=[json.loads(x) for x in (root/'docs/card10/live.jsonl').read_text().splitlines()]
    return dict(key='board',name='O1-05 · Sabit kart',rows=[frame(v['t']-data[0]['t'],v['g'],v['rms'],v) for v in data],dvl=[])

if __name__=='__main__':
    model=Candidate()
    quality=Scorer()
    data=[ship(i,model,quality) for i in (12,13,1)]+[card()]
    assert [sum(bool(r[5]) and r[5][0] in ('n','y') for r in track['rows']) for track in data]==[56,126,18,60]
    assert len(data[0]['dvl'])+len(data[1]['dvl'])==182
    datafiles=base/'src/tracks.json'
    datafiles.write_text(json.dumps(data,separators=(',',':'),allow_nan=False))
    print(hashlib.sha256(datafiles.read_bytes()).hexdigest())
