"""Check paired records against source labels and O1-11. No training or threshold selection."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.approval_eval import BUDGET, compare, score, write
from src.evaluate10 import ROOT
from training.approval_audit import SOURCES, digest, trials
from training.approval_data import RANGES

DOC = ROOT/'docs/onay'
BOARD = DOC/'o111'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def locked():
    for line in (DOC/'plan.sha256').read_text().splitlines():
        expected, file = line.split('  ',1)
        require(hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==expected, file)
    for name in ('stream.sha256','runtime.sha256'):
        for line in (BOARD/name).read_text().splitlines():
            expected, file = line.split('  ',1)
            if name=='runtime.sha256' and file.endswith('.npz'):  # Minimal board copies, selected arrays only.
                continue
            path = ROOT.parents[1]/file
            require(hashlib.sha256(path.read_bytes()).hexdigest()==expected, file)


def independent_ranges():
    # Earlier main test + follow-up training precede sources10. Check to the end
    # of that batch and check the later recorded CANOE ranges individually.
    old = defaultdict(list)
    for r in read(ROOT/'docs/sources10.json'):
        old[r['key']].append((0,r['offset']+r['length']))
    for file in ('docs/v14/sources.json','docs/v16/cuts.json','docs/v16/fast/cuts.json',
                 'data/blind17/sources.json'):
        for r in read(ROOT/file):
            if r['key']=='seafar':
                continue
            key = r['key'].removeprefix('tail-')
            start = r.get('offset',r.get('start'))
            old[key].append((start,start+r.get('bytes',r.get('size'))))
    new = read(ROOT/'data/onay/sources.json')
    require(tuple((r['key'],r['start'],r['end_exclusive']) for r in new)==RANGES, 'plan changed')
    for r in new:
        k, a, b = r['key'], r['start'], r['end_exclusive']
        require(k in old and a<b and all(b<=x or a>=y for x,y in old[k]),r['name'])
        old[k].append((a,b))
    return dict(ranges=len(new), excluded=sum(r['excluded'] for r in new))


def windows(g):
    # Exact 20 x 3 raw float32 feature histories, including all ten possible
    # time commitments, not just those the model ultimately selected.
    x = np.asarray(g,dtype='<f4')
    for series in x.reshape(-1,x.shape[-2],3):
        for start in range(len(series)-19):
            yield series[start:start+20].tobytes()


def development():
    for i in range(4):
        with np.load(ROOT/f'data/gyro{i}.npz',allow_pickle=False) as z:
            yield z['gyro']
    for i in range(6,12):
        with np.load(ROOT/f'data/cal12-{i}.npz',allow_pickle=False) as z:
            yield z['h'][:,:15].reshape(-1,5,3).mean(1)
    for file in sorted((ROOT/'data/v17').glob('follow-*.npz')):
        with np.load(file,allow_pickle=False) as z:
            yield z['g']


def check_windows():
    fresh = set(v for _,d in trials('new') for v in windows(d[2]))
    require(len(fresh)==SOURCES['new'][1]*10,'duplicate inside new trials')
    main = set(v for _,d in trials('main') for v in windows(d[2]))
    require(fresh.isdisjoint(main),'duplicate with main')
    checked = 0
    for g in development():
        block = set(windows(g))
        require(block.isdisjoint(fresh) and block.isdisjoint(main), 'training window overlap')
        checked += 1
    for group in SOURCES:
        if group != 'new':
            for key,d in trials(group):
                require(fresh.isdisjoint(windows(d[2])), 'duplicate with '+key)
    return dict(development_series=checked, distinct_main=len(main), distinct_new=len(fresh))


def ap(truth, upper):
    """Non-interpolated average precision. Lower upper bound ranks first, ties as a group."""
    y, x = np.asarray(truth,dtype=int), np.asarray(upper,dtype=float)
    require(x.shape==y.shape and np.isfinite(x).all(), 'score shape')
    if y.sum()==0:
        return None
    p = np.argsort(x,kind='stable')
    end = np.r_[np.flatnonzero(np.diff(x[p])!=0),len(y)-1]
    tp = np.cumsum(y[p])[end]
    return float(np.sum(np.diff(tp,prepend=0)*tp/(end+1))/tp[-1])


def uncertainty(group, rows):
    """Paired bootstrap of *voyages*. Repeat sections stay with their source."""
    counts = defaultdict(lambda: np.zeros((2,3),dtype=np.int64))
    for r in rows:
        key = r['key'].removeprefix('later-')
        if group=='new':
            key = key[:8]
        positive = r['measured']<=BUDGET
        for arm, field in enumerate(('reference','decision')):
            yes = r[field]=='oner'
            if yes or positive:
                counts[key][arm,0 if yes and positive else 1 if yes else 2]+=1
    keys = sorted(counts)
    a = np.stack([counts[k] for k in keys])
    n = len(keys)

    def delta(x):
        tp = x[:,:,0]
        denom = tp+x.sum(axis=2)
        require((denom>0).all(), 'empty F1 in a voyage sample')
        f = 2*tp/denom
        return f[:,1]-f[:,0]

    omit = delta(a.sum(axis=0)-a)
    draws = np.random.default_rng(20261220).integers(n,size=(10000,n))
    diffs = delta(a[draws].sum(axis=1))
    return dict(voyages=n, omit_one_delta=dict(zip(keys,omit.tolist())),
                paired_f1_delta_p025_p975=np.quantile(diffs,[.025,.975]).tolist())


def check_rows(group, rows):
    i = 0
    for key,(ix,t,history,target,*rest) in trials(group):
        for k,u in enumerate(ix):
            r=rows[i]
            j=r['slot']
            require((key,int(u))==(r['key'],r['ix']) and 0<=j<=9, (group,key,i))
            require(r['measured']==float(target[k,j]) and r['first']==float(target[k,0])
                    and r['eligible']==bool(min(target[k,:10])<=BUDGET)
                    and r['delay']==float(t[k,19+j]-t[k,19]), 'target or clock')
            require(abs(r['upper']-max(r['estimate'],r['wave_estimate']+r['q']*r['width']))<1e-10,
                    'confidence calculation')
            for arm,label in [('reference_upper','reference'),('upper','decision')]:
                require(r[label]==('oner' if r[arm]<=BUDGET else 'temkinli'), 'approval rule')
            # Secondary baselines use ONLY block means available when the
            # GRU locked the time. They do not see the raw within-block RMS.
            energy = np.sum(history[k,j:j+20].astype('d')**2,axis=1)
            for length in (1,5,20):
                field = 'history_'+str(length)
                value = float(np.sqrt(np.mean(energy[-length:])))
                r[field] = 'oner' if value<=BUDGET else 'temkinli'
                r[field+'_score'] = value
            i+=1
    require(i==len(rows),'extra rows')


def records(folder):
    groups=defaultdict(list)
    with (folder/'pairs.csv').open(encoding='utf-8') as file:
        for r in csv.DictReader(file):
            for field in ('ix','slot'):
                r[field]=int(r[field])
            for field in ('measured','first','estimate','reference_upper','upper','q','width',
                          'wave_estimate','delay','ms'):
                r[field]=float(r[field])
                require(np.isfinite(r[field]),field)
            require(r['eligible'] in ('False','True'),'eligibility')
            r['eligible']=r['eligible']=='True'
            groups[r['group']].append(r)
    require(list(groups)==['main',*SOURCES],'group order')
    return groups


def check_streams():
    from akis_onay import verify as validate
    files = sorted((BOARD/'paced').glob('*.json'))
    require(len(files)==2, 'missing O1 replay')
    results = {}
    for f in files:
        obj = read(f)
        stats, rows = obj['summary'], obj['decisions']
        require(stats['mode']=='paced' and stats['source']==f.stem, f.name)
        validate(f,BOARD/'pairs.csv',rows,stats)
        require(stats['labelled']==stats['decisions']==len(rows)==71, f.name)
        require(stats['recommended']==sum(r['decision']=='oner' for r in rows), f.name)
        require(stats['wrong']==sum(r['decision']=='oner' and r['measured']>BUDGET
                                    for r in rows), f.name)
        results[f.stem] = {k:stats[k] for k in ('decisions','recommended','wrong',
                                               'calls','ready_overruns','resets','faults')}
    return results


def verify(folder):
    locked()
    result = dict(ranges=independent_ranges(), windows=check_windows(), groups={})
    device = read(BOARD/'summary.json')['groups']
    replay = read(folder/'summary.json')['groups']
    total = 0
    for g,rows in records(folder).items():
        check_rows(g,rows)
        sha=digest(rows)
        require(sha==device[g]['sha256']==replay[g]['sha256'],g+' differs from O1-11')
        for k,v in compare(rows).items():
            require(device[g][k]==v==replay[g][k],g+' '+k)
        y = [r['measured']<=BUDGET for r in rows]
        data = result['groups'][g] = dict(n=len(rows),sha256=sha)
        data['ap']={key:ap(y,[r[key] for r in rows]) for key in ('estimate','reference_upper','upper')}
        data['history_only']={}
        for length in (1,5,20):
            field = 'history_'+str(length)
            data['history_only'][field] = dict(**score(rows,field),
                ap=ap(y,[r[field+'_score'] for r in rows]))
        if g in ('main','new'):
            data.update(uncertainty(g,rows))
        total += len(rows)
    require(total==7868, 'request count')
    result['matched']=total
    result['paced_subset']=check_streams()
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--audit',type=Path,default=BOARD)
    cli.add_argument('--out',type=Path)
    args=cli.parse_args()
    result=verify(args.audit)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        write(args.out,result)
    print(result['matched'],'requests checked against O1-11')
