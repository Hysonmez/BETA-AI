"""Causal first-hit replay and retrospective sensitivity analysis for the sliding option."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from src.slide110 import (CAP, DEADLINE_NS, LIMIT, Models, FirstOffer,
                          PREP_SAMPLES, TARGET_SAMPLES, Selection)
from .flow19 import DATA, ROOT, continuous

DOC = ROOT / 'docs/v110/slide'
TICK = 10_000_000
OFFSET = PREP_SAMPLES + TARGET_SAMPLES


def rms(block):
    return float(np.sqrt(np.square(block.astype('d')).sum(axis=1).mean()))


def physical(t,x,start):
    """Zero-order hold on [t[start], t[start]+100ms). No extrapolation past file end."""
    end = int(t[start])+100_000_000
    if end>t[-1]:
        return None
    stop = int(np.searchsorted(t,end))
    weights = np.diff(np.r_[t[start:stop],end]) / 1.e8
    return float(np.sqrt(weights @ np.square(x[start:stop].astype('d')).sum(axis=1)))


def inspect(key,origin,event,t,x):
    """Scoring only, never called by the selection policy."""
    start,last = event.target
    if (origin+event.offset!=event.seq or last>=len(t) or event.stamp_ns<t[event.seq]
            or event.stamp_ns>=t[event.seq+1] or not 0<=event.offset<=CAP):
        raise ValueError('invalid packet alignment')
    actual = rms(x[start:last+1])
    value100 = physical(t,x,start)
    delay = int(t[last]-t[origin+OFFSET])
    dt100 = int(t[start]-t[origin+PREP_SAMPLES+1])
    lead = int(t[start])-event.stamp_ns
    return dict(voyage=key,origin_sample=origin,offset=event.offset,
                target_start=start,target_end=last,prob=event.score.probability,
                upper=event.score.upper,wave=event.score.wave,
                first=rms(x[origin+11:origin+21]),actual=actual,
                delay_ms=delay/1.e6,lead_ms=lead/1.e6,
                last_input_to_goal_ms=float((t[start]-t[event.seq])/1.e6),
                poll_age_ms=float((event.stamp_ns-t[event.seq])/1.e6),
                max_gap_ms=float(np.diff(t[event.seq:last+1]).max()/1.e6),
                span_ms=float((t[last]-t[start])/1.e6),
                wrong=int(actual>LIMIT),late=int(delay>DEADLINE_NS),short=int(lead<20_000_000),
                physical100=value100,delay100_ms=dt100/1.e6,
                hit100=None if value100 is None else int(value100<=LIMIT and dt100<=DEADLINE_NS))


def report(records,n):
    wrong = sum(r['wrong'] for r in records)
    late = sum(r['late'] for r in records)
    correct = sum(not (r['wrong'] or r['late'] or r['short']) for r in records)
    return dict(n=n,yes=len(records),abstain=n-len(records),correct=correct,
                wrong=wrong,late=late,short=sum(r['short'] for r in records),
                min_lead_ms=min((r['lead_ms'] for r in records),default=None),
                max_gap_ms=max((r['max_gap_ms'] for r in records),default=None),
                hit100=sum(r['hit100']==1 for r in records),
                missing100=sum(r['hit100'] is None for r in records))


def candidate_map(t,x,models):
    """Cache only history-dependent scores, never labels. Used for repeated offset tests."""
    return {j:models(x[j-199:j+1].copy()) for j in range(199,len(x)-OFFSET)}


def regular(t,x):
    """Only elapsed samples. Interpolate the last 790 ms; do not extrapolate."""
    if (t.shape!=(200,) or x.shape!=(200,3) or not np.isfinite(t).all()
            or np.any(np.diff(t)<=0) or t[-1]-t[0]<79*TICK):
        raise ValueError('incomplete interpolation span')
    grid = np.arange(-79,1)*TICK
    return np.stack([np.interp(grid,t-t[-1],a) for a in x.T],axis=1).astype('f')


def aligned_scores(t,x,models):
    result={}
    for j in range(199,len(x)-OFFSET):
        h = x[j-199:j+1].copy()
        result[j] = models(h,raw=regular(t[j-199:j+1],h))
    return result


def grids(origin,t,scores):
    """Return first releases on each preset grid. No target data or future time checks."""
    result = {}
    previous = False
    for j in range(CAP+1):
        seq = origin+j
        if t[seq]-t[origin]>DEADLINE_NS:
            break
        score = scores[seq]
        e = Selection(seq,j,int(t[seq]),score)
        if score.raw:
            result.setdefault('raw',e)
        if score.agreed:
            result.setdefault('joint',e)
            result.setdefault('stride_'+str(j%10),e)
            for offset in range(min(j,9)+1):
                result.setdefault('start_'+str(offset),e)
            if score.strong:
                result.setdefault('strong_joint',e)
            if previous:
                result.setdefault('persistent',e)
        previous = score.agreed
    # Diagnostic with a true ten-millisecond timer. At tick k only the latest
    # sample already received may be used. Never score the same sample twice.
    seq,seen = origin,None
    for j in range(CAP+1):
        tick = int(t[origin])+j*TICK
        while seq<origin+CAP and t[seq+1]<=tick:
            seq+=1
        if seq==origin+CAP and t[seq+1]<=tick:
            break
        if seq==seen:
            continue
        seen=seq
        if scores[seq].agreed:
            result['timer'] = Selection(seq,seq-origin,tick,scores[seq])
            break
    return result


def run_stream(ix,t,x,models,timings):
    """Verify actual one-reading push and first, irrevocable response on original requests."""
    app = FirstOffer(models)
    arrivals = set(int(i)*10+9 for i in ix)
    out = {}
    for j,(stamp,sample) in enumerate(zip(t,x)):
        active = j in arrivals or app.start is not None
        begin = time.perf_counter_ns()
        event = app.push(j,int(stamp),sample,request=j in arrivals)
        if active:
            timings.append((time.perf_counter_ns()-begin)*1.e-6)
        if event is not None:
            origin = j-event.offset
            if origin not in arrivals or origin in out:
                raise ValueError('duplicate or unexpected decision')
            out[origin] = event
    return out


def phase_scan(key,t,x,scores,by_phase,targets):
    """First common hit for every covered start, grouped by relative sample offset.

    A history has no request-specific model state. Indexing the first agreeing
    score yields the same first event as scanning successive arrived readings.
    """
    candidates = np.array([j for j,s in scores.items() if s.agreed],dtype='int64')
    origins = np.arange(199,len(x)-OFFSET-CAP)
    for phase,n in enumerate(np.bincount((origins-199)%500,minlength=500)):
        by_phase[phase]['n']+=int(n)
    if not len(candidates):
        return
    first = np.searchsorted(candidates,origins)
    for origin,k in zip(origins[first<len(candidates)],first[first<len(candidates)]):
        origin,seq = int(origin),int(candidates[k])
        if seq-origin>CAP or t[seq]-t[origin]>DEADLINE_NS:
            continue
        event = Selection(seq,seq-origin,int(t[seq]),scores[seq])
        r = inspect(key,origin,event,t,x)
        phase = (origin-199)%500
        by_phase[phase]['rows'].append(r)
        targets[(key,r['target_start'])].append(r)


def opportunity(t,x,origin):
    """Outcome-only denominators after all prospective calls."""
    ok = []
    for j in range(CAP+1):
        ix = origin+j+OFFSET
        ok.append(rms(x[ix-TARGET_SAMPLES+1:ix+1])<=LIMIT and t[ix]-t[origin+OFFSET]<=DEADLINE_NS)
    return np.flatnonzero(ok)


def csv_file(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def repeated(phases,targets):
    total=report([r for p in phases for r in p['rows']],sum(p['n'] for p in phases))
    rows=[]
    previous={}
    cluster=0
    for (key,start),events in sorted(targets.items()):
        row=events[0]
        if start>previous.get(key,-1):
            cluster+=1
        previous[key]=row['target_end']
        rows.append(dict(voyage=key,target_start=start,cluster=cluster,uses=len(events),
                         actual=row['actual'],physical100=row['physical100'],wrong=row['wrong'],
                         late_uses=sum(v['late'] for v in events)))
    phase_stats=[dict(phase=i,**report(p['rows'],p['n'])) for i,p in enumerate(phases)]
    counts=dict(total=total,distinct_targets=len(rows),overlapping_clusters=cluster,
                wrong_distinct=sum(r['wrong'] for r in rows),
                wrong_clusters=len({r['cluster'] for r in rows if r['wrong']}),
                phases_with_offer=sum(p['yes']>0 for p in phase_stats),
                phases_with_error=sum(p['wrong']>0 for p in phase_stats))
    return counts,rows,phase_stats


def run(out=DOC,profile=False):
    from collections import defaultdict
    models=Models()
    keys=['joint','raw','strong_joint','persistent','timer','regular']
    keys += ['stride_'+str(k) for k in range(10)] + ['start_'+str(k) for k in range(10)]
    evidence={k:[] for k in keys}
    phases=[dict(n=0,rows=[]) for _ in range(500)]
    targets=defaultdict(list)
    reg_phases=[dict(n=0,rows=[]) for _ in range(500)]
    reg_targets=defaultdict(list)
    details=[]
    requests=[]
    timings=[]
    for key,ix,t,x in continuous():
        stream = run_stream(ix,t,x,models,timings)
        scores = candidate_map(t,x,models)
        adjusted = aligned_scores(t,x,models)
        diag = Counter()
        for i in ix:
            origin = int(i)*10+9
            first = grids(origin,t,scores)
            align = grids(origin,t,adjusted).get('joint')
            if align is not None:
                first['regular']=align
            if stream.get(origin)!=first.get('joint'):
                raise RuntimeError('stream and cached audit disagree')
            for mode,event in first.items():
                evidence[mode].append(inspect(key,origin,event,t,x))
            valid = opportunity(t,x,origin)
            old,new = np.any(valid%10==0), len(valid)>0
            eligible = [scores[origin+j] for j in valid]
            chosen=first.get('joint')
            requests.append(dict(voyage=key,request_block=int(i),origin_sample=origin,
                              opportunity9=int(old),opportunity81=int(new),
                              valid_offsets=' '.join(map(str,valid)),
                              best_valid_probability=max((s.probability for s in eligible),default=None),
                              min_valid_upper=min((s.upper for s in eligible),default=None),
                              agreed_offsets=' '.join(str(j) for j in range(CAP+1)
                                                      if scores[origin+j].agreed),
                              chosen=chosen.offset if chosen else None))
            diag.update(n=1,opp9=int(old),opp81=int(new),yes=int(origin in stream),
                        agreed_candidates=sum(scores[origin+j].agreed for j in range(81)))
        details.append(dict(voyage=key,**diag))
        phase_scan(key,t,x,scores,phases,targets)
        phase_scan(key,t,x,adjusted,reg_phases,reg_targets)
    n=sum(r['n'] for r in details)
    if n!=173:
        raise ValueError('expected 173 original starts')
    if phases[0]['rows'] != evidence['joint'] or reg_phases[0]['rows'] != evidence['regular']:
        raise RuntimeError('initial phase changed')
    audit,unique,phase_stats=repeated(phases,targets)
    regular_stats,regular_unique,regular_phase=repeated(reg_phases,reg_targets)
    files=['src/slide110.py','training/slide110.py','docs/v110/slide/plan.md',
           'src/fasthf19.py','src/fast19.py','training/flow19.py',
           'model/v19/fast/hf.onnx','model/v19/fast/clock.onnx','model/v19/hf/policy.json']
    sha={f:sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    sha['data/flow19/manifest.json']=sha256((DATA/'manifest.json').read_bytes()).hexdigest()
    meta=dict(n=n,opp9=sum(r['opp9'] for r in details),opp81=sum(r['opp81'] for r in details),
              voyages=details,methods={k:report(v,n) for k,v in evidence.items()},
              repeated_starts=audit,sha256=sha,
              regular_starts=regular_stats)
    out.mkdir(exist_ok=True,parents=True)
    csv_file(out/'calls.csv',[dict(method=k,**r) for k,rows in evidence.items() for r in rows])
    csv_file(out/'phases.csv',phase_stats)
    csv_file(out/'targets.csv',unique)
    csv_file(out/'requests.csv',requests)
    csv_file(out/'regular-phases.csv',regular_phase)
    csv_file(out/'regular-targets.csv',regular_unique)
    (out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(n,meta['opp9'],meta['opp81'],meta['methods']['joint'])
    print(audit)
    print('past interpolation',meta['methods']['regular'],meta['regular_starts'])
    if profile:
        print('Local active steps only',len(timings),'p50/p95/max ms',np.percentile(timings,[50,95,100]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DOC)
    p.add_argument('--profile',action='store_true')
    a=p.parse_args()
    run(a.out,a.profile)
