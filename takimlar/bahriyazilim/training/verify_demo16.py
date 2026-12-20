"""Validate a continuous dashboard take against the O1 decision table and optionally the IMU log."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from src.task import ROOT
from src.demo16 import FRAMES, TASKS, UNSEEN

def audit(file,log=None):
    raw=file.read_text().splitlines()
    rec=[json.loads(l) for l in raw]
    assert len(rec)==FRAMES and all(r['seq']==i and r['live'] and r['arch']=='aarch64' for i,r in enumerate(rec))
    pair=rec[0]['pair']
    models=['gru','stop'] if pair else ['gru']
    first=rec[0]['imu']['index']
    assert first%50==0
    times=[r['imu']['t'] for r in rec]
    assert np.all((np.diff(times)>.04)&(np.diff(times)<.16))
    if log:
        with log.open() as h:
            samples=[x for x in map(json.loads,h) if x['status']=='block' and first<=x['index']<first+FRAMES]
        assert len(samples)==FRAMES
        for r,a in zip(rec,samples):
            for k,v in r['imu'].items():
                check={n:b for n,b in a[k].items() if n in models} if k in ('actions','feedback') else a[k]
                assert check==v
    meta={}
    with np.load(ROOT/'docs/v16/board/trace.npz',allow_pickle=False) as z:
        for key in models:
            ref=z[key+'.legacy.suffix-'+UNSEEN[0]][:TASKS]
            pending={}
            done={'imu':[],'boat':[]}
            for i,r in enumerate(rec):
                assert r['imu']['index']==first+i and r['boat']['k']==i%50 and r['boat']['id']==1+i//50
                assert r['boat']['source']==UNSEEN[0] and r['pair']==pair
                for track in done:
                    a=r[track]
                    if key in a['actions']:
                        v=a['actions'][key]
                        assert i%50==19+v['slot'] and track not in pending and 'actual' not in v and 'first' not in v
                        pending[track]=(i,v)
                    if key in a['feedback']:
                        at,v=pending.pop(track)
                        f=a['feedback'][key]
                        assert at+2==i and all(f[k]==v[k] for k in ('slot','mu','upper','yes'))
                        assert a['rms']==f['actual'] and f['valid']==(f['actual']<=1.50)
                        if track=='boat':
                            obs=[a['request'],v['slot'],int(v['yes']),v['mu'],v['upper'],f['first'],f['actual'],v['wait']/1000]
                            np.testing.assert_allclose(obs,ref[len(done[track]),:8],rtol=1e-5,atol=1e-6)
                        done[track].append(f)
            assert not pending and all(len(x)==TASKS for x in done.values())
            meta[key]=dict(requests=TASKS,live_yes=sum(d['yes'] for d in done['imu']),
                           replay_yes=sum(d['yes'] for d in done['boat']),
                           replay_right=sum(d['yes'] and d['valid'] and d['wait']<=900.0001 for d in done['boat']))
    return dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),first=first,last=first+FRAMES-1,
                begin=rec[0]['utc'],end=rec[-1]['utc'],frame_count=FRAMES,skip=sum(r['imu']['skipped'] for r in rec),
                elapsed=times[-1]-times[0],imu_log_checked=log is not None,models=meta)

def render(file,out):
    html=(ROOT/'web/demo16.html').read_text()
    payload='['+','.join(file.read_text().splitlines())+']'
    if '</' in payload:raise ValueError('unsafe embedded source')
    text=html.replace('<!--OFFLINE-->','<script>playArchive('+payload+')</script>')
    out.write_text(text)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('--log',type=Path)
    p.add_argument('--html',type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.input,a.log),indent=2,allow_nan=False))
    if a.html:render(a.input,a.html)
