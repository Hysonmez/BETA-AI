"""Frozen, request-paired study of STABIL V2.1. Read labels only after each choice.
Use default to reproduce the known groups. A separate invocation accepts one new vessel.
No parameters are fitted here.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from src.upgrade21 import Team
from .replay21 import ROOT, NEW, cases, signals, trial, voyages, segments

DOC = ROOT / "docs/final21"
LOCK = "6393fddc77d8eba6d787d4ab3c5f6092a5459701ff63a1d0bf94449786e96367"
GROUPS = ("prior", "seen", "holdout", "new")
PROFILES = {"cautious": (True, True), "cautious_fixed": (False, True),
            "adaptive": (True, False), "fixed": (False, False)}
POINTS = ("threshold", "ma5", "kalman", "neural")
METHODS = (*POINTS, *(p + "_pad" for p in POINTS), "v20", *PROFILES)
LIMIT = 1.5
RANDOM_SEED = 210383


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen():
    path = DOC / "sabit.sha256"
    if digest(path) != LOCK:
        raise RuntimeError("Different study design or model manifest")
    for line in path.read_text().splitlines():
        h, name = line.split("  ", 1)
        if digest(ROOT / name) != h:
            raise RuntimeError("Changed frozen file " + name)


def partitions(t):
    """Split on data loss. Time stamps are source events, never a synthetic grid."""
    if t.ndim != 1 or t.dtype != np.int64 or len(t) < 2 or t[0] < 0:
        raise ValueError("relative ns expected")
    dt = np.diff(t)
    if np.any(dt <= 0) or not 9_500_000 <= np.median(dt) <= 10_500_000:
        raise ValueError("invalid clock for nominal 100 Hz")
    boundaries = np.r_[0, np.flatnonzero((dt <= 5_000_000) | (dt >= 15_000_000))+1, len(t)]
    return list(zip(boundaries[:-1].tolist(), boundaries[1:].tolist()))


def select(t):
    runs = partitions(t)
    long = [(a,b) for a,b in runs if t[b-1] - t[a] >= 1_800_000_000_000]
    if long:
        a,b = long[0]
        return [(a,min(b,int(np.searchsorted(t, t[a]+3_600_000_000_000))))], True
    return [(a,b) for a,b in runs if b-a >= 300], False


def external(path):
    with np.load(path, allow_pickle=False) as z:
        x = z["x"]
        t = z["t"]
    if x.shape != (len(t), 6) or not np.isfinite(x).all():
        raise ValueError("incomplete IMU")
    runs, qualified = select(t)
    if not runs:
        raise ValueError("no complete requests")
    meta = dict(sha256=digest(path), rows=len(t), clock_segments=len(partitions(t)),
                duration_s=float(t[-1]-t[0])*1.e-9, long=qualified,
                analyzed_segments=len(runs), longest_analyzed_s=max(
                    float(t[b-1]-t[a])*1.e-9 for a,b in runs),
                included_rows=sum(b-a for a,b in runs),
                segments=[list(r) for r in runs])
    return continuous("external", "vessel", t, x, runs), meta


def continuous(group, key, t, x, runs):
    for a,b in runs:
        for i in range(a,b-299,500):
            h = x[i:i+280]
            g = h[:,:3].astype("d").reshape(28,10,3).mean(1).astype("f")
            target = i+210+np.arange(9)*10
            truth = x[target[:,None]+np.arange(10),:3].astype("d")
            y = np.sqrt((truth**2).sum(-1).mean(1))
            delay = (t[target+9]-t[i+219])*1.e-9
            yield group,key,i,i==a,g,None,h,y,delay


def development():
    for group in GROUPS[:-1]:
        for key,ix,g,y,t in cases(group):
            raw,six = signals(group,key,ix,g,y,t)
            for i,index in enumerate(ix):
                yield (group,key,int(index),not i or index-ix[i-1]!=50,g[i],
                       raw[0][i],six[i],y[i,:9],t[i,:9])
    for key,t,x in voyages(NEW):
        yield from continuous("new",key,t,x,segments(t))


def kalman(history):
    # Independent histories, one column per candidate. State = level, velocity / block.
    f = np.array([[1.,1.],[0.,1.]])
    q = np.diag([.04,.0025])
    p = np.eye(2)
    z = np.stack([history[:,0], np.zeros(len(history))])
    for obs in history[:,1:].T:
        z = f @ z
        p = f @ p @ f.T + q
        k = p[:,0]/(p[0,0]+.16)
        z += k[:,None] * (obs-z[0])
        p -= np.outer(k,p[0])
    return np.maximum(0.,z[0]+2*z[1])


def point_predictions(h, net):
    if h.shape!=(280,6) or not np.isfinite(h).all():
        raise ValueError("280 raw rows expected")
    rms = np.sqrt((h[:,:3].astype("d")**2).sum(1).reshape(28,10).mean(1))
    history = np.lib.stride_tricks.sliding_window_view(rms,20)
    mu = np.array([net.run(None, {"raw":np.ascontiguousarray(
        h[None,i:i+200],dtype="f")})[0][0,0] for i in range(0,90,10)])
    predictions = dict(zip(POINTS, (history[:,-1],history[:,-5:].mean(1),kalman(history),mu)))
    if not all(v.shape==(9,) and np.isfinite(v).all() and v.min()>=0 for v in predictions.values()):
        raise ValueError("invalid prediction")
    return predictions, float(np.median(rms[:20]))


def first(v, margin):
    return next((j for j,mu in enumerate(v) if mu+margin<=LIMIT),-1)


def decide(profiles,g,hf,h):
    pred,motion = point_predictions(h,profiles["cautious"].tap.detector.net)
    choice = {p+suffix:first(v,pad) for p,v in pred.items()
              for suffix,pad in (("",0.),("_pad",.20))}
    for p,team in profiles.items():
        event,_ = trial(team,g,hf,h)
        choice[p] = int(event["slot"]) if event["decision"]=="oner" else -1
        old = team.decisions[4]
        j = int(old["slot"]) if old["decision"]=="oner" else -1
        if choice.setdefault("v20",j)!=j:
            raise ValueError("inconsistent V2.0 decision")
    return pred,motion,choice


def assessment(stream):
    profiles = {k:Team(adapt=a,cautious=c) for k,(a,c) in PROFILES.items()}
    run = -1
    for group,key,index,reset,g,hf,h,y,t in stream:
        if reset:
            run+=1
            for team in profiles.values():
                team.reset()
        if run<0:
            raise ValueError("missing vessel boundary")
        pred,motion,choice = decide(profiles,g,hf,h)
        if not (y.shape==t.shape==(9,) and np.isfinite([y,t]).all()
                and min(y)>=0 and t[0]==0 and np.all(np.diff(t)>0)):
            raise ValueError("invalid target")
        ok = (y<=LIMIT) & (t<=.9000001)
        for team in profiles.values():
            slots = [e['slot'] for e in team.decisions]
            team.finish(y[slots],t[slots])
        row = dict(group=group,key=key,ix=index,run=run,
                   motion="rough" if motion>=3. else "mild",reachable=int(ok.any()))
        for name,mu in pred.items():
            row[name+"_mae"]=float(np.abs(mu-y).mean())
        for name in METHODS:
            j = choice[name]
            row[name+"_slot"] = j
            row[name+"_result"] = 0 if j<0 else (1 if ok[j] else -1)
            row[name+"_wait_ms"] = "" if j<0 else float(t[j]*1000.)
        yield row


def stats(rows,name):
    status = np.array([r[name+"_result"] for r in rows])
    wait = [r[name+"_wait_ms"] for r in rows if r[name+"_result"]!=0]
    opportunities = sum(r["reachable"] for r in rows)
    good = int(sum(status==1))
    wrong = int(sum(status==-1))
    return dict(n=len(rows),reachable=opportunities,correct=good,wrong=wrong,
                abstain=len(rows)-len(wait),missed=opportunities-good,
                precision=good/len(wait) if wait else None,
                opportunity_recall=good/opportunities if opportunities else None,
                mean_wait_ms=float(np.mean(wait)) if wait else None,
                p95_wait_ms=float(np.percentile(wait,95)) if wait else None,
                mae=float(np.mean([r[name+"_mae"] for r in rows])) if name in POINTS else None)


def differences(rows):
    """Paired non-overlapping 12-request blocks. Tail retained, no crossing a gap."""
    blocks = defaultdict(list)
    count = defaultdict(int)
    for row in rows:
        r = row["run"]
        blocks[(r,count[r]//12)].append(row)
        count[r]+=1
    pairs = [("cautious",name) for name in METHODS if name!="cautious"]
    pairs += [("adaptive","fixed")]
    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.integers(len(blocks),size=(2000,len(blocks)))
    out = []
    for a,b in pairs:
        for event,label in ((1,"correct"),(-1,"wrong")):
            data = np.array([[len(sub),sum(int(r[a+"_result"]==event)-
                           int(r[b+"_result"]==event) for r in sub)] for sub in blocks.values()])
            n,delta = data.sum(0)
            interval=[None,None]
            if len(blocks)>=5:
                c,d = data[idx].sum(1).T
                interval = np.percentile(100*d/c,[2.5,97.5]).tolist()
            out.append(dict(a=a,b=b,metric=label,blocks=len(blocks),delta=int(delta),
                       pp=100*delta/n,lo_pp=interval[0],hi_pp=interval[1]))
    return out


def table(path,rows):
    with path.open("x",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(out,path=None):
    frozen()
    out.mkdir(parents=True,exist_ok=False)
    stream,meta = external(path) if path else (development(),dict(previous=True))
    rows=list(assessment(stream))
    if not rows:
        raise ValueError("empty stream")
    table(out/"requests.csv",rows)
    result=[]
    paired=[]
    for group in ["all"]+list(dict.fromkeys(r["group"] for r in rows)):
        sub=rows if group=="all" else [r for r in rows if r["group"]==group]
        if group!="all" or path is None:
            paired.extend(dict(group=group,**p) for p in differences(sub))
        for regime in ("all","mild","rough"):
            part=[r for r in sub if r["motion"]==regime or regime=="all"]
            if not part:continue
            for name in METHODS:
                r=dict(group=group,motion=regime,method=name,**stats(part,name))
                result.append(r)
                if group=="all" and regime=="all":
                    print(name,r["correct"],r["wrong"],r["mae"],flush=True)
    table(out/"comparison.csv",result)
    table(out/"paired.csv",paired)
    meta.update(protocol=LOCK,analysis=digest(Path(__file__)),n=len(rows))
    (out/"meta.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--external",type=Path)
    a=p.parse_args()
    run(a.out,a.external)
