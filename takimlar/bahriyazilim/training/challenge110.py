"""Falsification audit. Fixed declining-motion rule, no scheduler, no fitting.

end is exclusive. Decision x[end-200:end], untouched preparation x[end:end+10],
scoring target x[end+10:end+20]. Scan every admissible sample phase once.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from src import fasthf19, refine110, wave17
from .fetch11 import partition
from .flow_refine110 import wave

ROOT = refine110.ROOT
DEST = ROOT/'docs/v110/challenge'
LIMIT = 1.5


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources(dm,waves):
    for i in range(1,14):
        family = ('prior' if i<6 else 'last20' if i<10 else
                  'dev' if i<12 else 'seen')
        meta = json.loads((ROOT/f'docs/dm11-{i}.json').read_text())
        for sensor in (1,2,3):
            path = dm/f'{i}-imu{sensor}.npy'
            digest = sha(path)
            expected = f'{partition(i)}/trajectory_{i:02d}/imu{sensor}_data.npy'
            if digest!=meta[expected]:
                raise ValueError('DMIAN source')
            a = np.load(path,allow_pickle=False)
            x = np.c_[np.rad2deg(a[:,3:6]),a[:,:3]]
            start = int(.80*len(x)) if family=='last20' else 0
            yield family,f'DMIAN-{i:02d}',sensor,x,a[:,6],start,digest
    for item in json.loads((ROOT/'docs/v16/fast/cuts.json').read_text()):
        x,t,_,digest = wave(waves,item)
        key = ('fast-' if item['cut'].startswith('cut-fast-') else '')+item['key']
        yield 'canoe',key,1,x,t,0,digest


def screen(x,ends):
    """Equivalent rolling ten-sample RMS. Last RMS index is end-10."""
    energy = np.square(x[:,:3].astype('d')).sum(1)
    rms = np.sqrt(np.lib.stride_tricks.sliding_window_view(energy,10).mean(1))
    tail = rms[ends[:,None]+np.arange(-40,0,10)]
    recent = (tail[:,-1]<=LIMIT)&(np.diff(tail,axis=1)<0).all(1)
    idx = ends[recent]
    levels = rms[idx[:,None]+np.arange(-200,0,10)]
    high = np.median(levels,1)>=3.
    return idx[high],levels[high]


def evaluate(models,history):
    if history.shape!=(200,6) or not np.isfinite(history).all():
        raise ValueError('expected 200 closed six-axis samples')
    w,h,r = models
    gyro = history[:,:3]
    mu = float(w.infer(gyro.reshape(20,10,3).mean(1)[None])[0,0])
    b = h.infer(gyro[-80:])
    c = r.infer(history)
    wave_ok = mu<=LIMIT
    hf_ok = b['mu']<=LIMIT and b['prob']>=.50
    refine_ok = c['prob']>=.50 and c['upper']<=LIMIT
    return dict(wave_mu=mu,hf_mu=b['mu'],hf_p=b['prob'],six_p=c['prob'],
                six_upper=c['upper'],wave_ok=int(wave_ok),hf_ok=int(hf_ok),
                refine_ok=int(refine_ok),yes=int(wave_ok and hf_ok and refine_ok))


def inspect(models,family,key,sensor,x,t,start):
    if (not np.isfinite(t).all() or not np.isfinite(x).all() or x.shape!=(len(t),6)
            or np.any(np.diff(t)<=0) or start<0 or len(x)-start<220):
        raise ValueError('invalid stream '+key)
    ends = np.arange(start+200,len(x)-19,dtype='int64')
    a=x.astype('f')
    screened,levels = screen(a,ends)
    rows = []
    for end,history in zip(screened,levels):
        # Scores and final yes are committed before reading the actual target.
        scores = evaluate(models,a[end-200:end])
        target = x[end+10:end+20,:3].astype('d')
        actual = float(np.sqrt(np.square(target).sum(1).mean()))
        row = dict(family=family,key=key,imu=sensor,end=int(end),phase=int(end%10),
                   median=float(np.median(history)),
                   **{f'rms{j}':float(v) for j,v in enumerate(history[-4:],1)},
                   **scores,actual=actual,wrong=int(scores['yes'] and actual>LIMIT),
                   lead_ms=float((t[end+10]-t[end-1])*1000),
                   gap_max_ms=float(np.diff(t[end-200:end+20]).max()*1000),
                   begin=float(t[end+10]),finish=float(t[end+19]))
        rows.append(row)
    stats = []
    for phase in (-1,*range(10)):
        selected = rows if phase<0 else [r for r in rows if r['phase']==phase]
        w = [r for r in selected if r['wave_ok']]
        h = [r for r in w if r['hf_ok']]
        hits = [r for r in h if r['refine_ok']]
        n = len(ends) if phase<0 else int((ends%10==phase).sum())
        stats.append(dict(family=family,key=key,imu=sensor,phase=phase,n=n,
                          decline=len(selected),wave=len(w),hf=len(h),yes=len(hits),
                          wrong=sum(r['wrong'] for r in hits)))
    return stats,rows


def clusters(rows):
    """Connected components of overlapping measured target times per voyage."""
    last = None
    output = []
    for row in sorted(rows,key=lambda a:(a['key'],a['begin'],a['imu'])):
        if not row['yes']:
            continue
        if last is None or last['key']!=row['key'] or row['begin']>last['finish']:
            last = dict(key=row['key'],family=row['family'],episode=len(output)+1,
                        finish=row['finish'],n=0,wrong=0,sensors=set(),aligned=0)
            output.append(last)
        last['finish'] = max(last['finish'],row['finish'])
        last['sensors'].add(row['imu'])
        last['n'] += 1
        last['wrong'] += row['wrong']
        last['aligned'] += int(row['phase']==0)
        row['episode'] = last['episode']
    for item in output:
        del item['finish']
        item['sensors'] = '+'.join(map(str,sorted(item['sensors'])))
    return output


def launch_windows(rows,family,key,sensor,start,n):
    """Diagnostic first-hit windows. Never filter the exhaustive epoch scan."""
    chosen = {}
    for row in rows:
        if not row['yes']:
            continue
        for j in range(9):
            launch = row['end']-200-10*j
            if start<=launch<=n-310 and launch not in chosen:
                chosen[launch] = row
    out = []
    for stride in (500,10,1):
        phase = [row for launch,row in chosen.items() if not launch%stride]
        uniq = {row['end']:row for row in phase}
        first = ((start+stride-1)//stride)*stride
        out.append(dict(family=family,key=key,imu=sensor,stride=stride,
                        n=len(range(first,n-309,stride)),yes=len(phase),
                        wrong=sum(row['wrong'] for row in phase),
                        distinct=len(uniq),distinct_wrong=sum(row['wrong'] for row in uniq.values())))
    return out


def corroborate(rows,streams):
    """Other sensors are retrospective witnesses. Match by clock, not array row."""
    records=[]
    for row in rows:
        if not row['yes'] or row['family']=='canoe':
            continue
        mid = (row['begin']+row['finish'])/2
        gyro = streams[row['key'],row['imu']][0]
        e = row['end']
        # Independent parity check against the non-vectorized formula.
        levels=np.sqrt(np.square(gyro[e-200:e].astype('f').astype('d')).sum(1).reshape(20,10).mean(1))
        if not (np.median(levels)>=3. and (np.diff(levels[-4:])<0).all() and levels[-1]<=LIMIT):
            raise ValueError('screen mismatch')
        rec = dict(key=row['key'],imu=row['imu'],end=e,episode=row['episode'],
                   actual=row['actual'],wrong=row['wrong'])
        for s in (1,2,3):
            g,t = streams[row['key'],s]
            centers = (t[9:]+t[:-9])*.5
            i = int(np.argmin(np.abs(centers-mid)))
            val = float(np.sqrt(np.square(g[i:i+10]).sum(1).mean()))
            if s==row['imu'] and (i!=e+10 or abs(val-row['actual'])>1e-8):
                raise ValueError('reference alignment')
            rec[f'rms{s}'] = val
            rec[f'offset{s}_ms'] = float((centers[i]-mid)*1000)
        records.append(rec)
    return records


def write(path,rows):
    with path.open('w',newline='') as stream:
        if rows:
            w = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


def run(dm,waves,dest):
    dest.mkdir(parents=True,exist_ok=True)
    models = wave17.Network(),fasthf19.Predictor(),refine110.Predictor()
    stats,rows,checks,streams,launch = [],[],{},{},[]
    for family,key,sensor,x,t,start,digest in sources(dm,waves):
        s,r = inspect(models,family,key,sensor,x,t,start)
        if family!='canoe':
            streams[key,sensor]=(x[:,:3],t)
        launch.extend(launch_windows(r,family,key,sensor,start,len(x)))
        stats.extend(s)
        rows.extend(r)
        checks[f'{key}.{sensor}'] = dict(sha256=digest,first=start,rows=len(x))
        print(key,sensor,s[0]['n'],s[0]['decline'],s[0]['yes'],s[0]['wrong'],flush=True)
    episodes = clusters(rows)
    offers = [{k:v for k,v in row.items() if k not in ('begin','finish')}
              for row in rows if row['yes']]
    write(dest/'scan.csv',stats)
    write(dest/'launch.csv',launch)
    write(dest/'witness.csv',corroborate(rows,streams))
    write(dest/'offers.csv',offers)
    write(dest/'episodes.csv',episodes)
    manifest = dict(sources=checks,models={
        str(p.relative_to(ROOT)):sha(p) for p in (
            fasthf19.WEIGHTS,refine110.MODEL/'six.onnx',
            *(ROOT/f'model/v17/wave-{s}.onnx' for s in wave17.SEEDS))})
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dm',type=Path)
    p.add_argument('waves',type=Path)
    p.add_argument('--out',type=Path,default=DEST)
    a=p.parse_args()
    run(a.dm,a.waves,a.out)
