"""Eşleştirilmiş, kronolojik CPU karşılaştırması. Cihaz ya da ağ erişimi gerektirmez."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import tempfile
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from src import evaluate10 as ev
import gru_tam as fast
from aday import Aday
from birlesik import Birlesik
from test_birlesik import ariza

ROOT = ev.ROOT
TEST = ROOT / 'test-seti'
FACTORIES = {'ref':ev.Candidate, 'o111':fast.Candidate, 'claude':Aday, 'joint':Birlesik}
# Dengeli sıra. Dört turda her sürüm her konumda bir kez yer alır.
ORDER = (('ref','o111','joint','claude'), ('o111','claude','ref','joint'),
         ('claude','joint','o111','ref'), ('joint','ref','claude','o111'))


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def build(name):
    m = FACTORIES[name]()
    net = m.forecast.nets['gru']
    check(net.get_providers() == ['CPUExecutionProvider'], 'CPU provider')
    cfg = net.get_session_options()
    check(cfg.intra_op_num_threads == cfg.inter_op_num_threads == 1, 'thread count')
    check(not m.fallback, 'fallback')
    if name == 'claude':
        check(m.hizli and not m.neden, 'CPU fast path disabled: ' + m.neden)
    return m


def dump(f, obj):
    f.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')


def timing(out):
    rng = np.random.default_rng(31421)
    recorded = ev.segment(TEST,ev.UNSEEN[0])[2]
    models = {name:build(name) for name in FACTORIES}
    for m in models.values():
        for g in recorded[:40, :20]:
            m.scores(g)
    stats = []
    with (out/'scores.csv').open('x', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['round','method','window','ns'])
        for i in range(8):
            synth = rng.normal(size=(300,20,3))*10**rng.uniform(-2,1,size=(300,1,1))
            batch = np.concatenate([synth.astype('f'),recorded[rng.choice(len(recorded),200,replace=False),:20]])
            rng.shuffle(batch)
            batch.flags.writeable = False
            for name in ORDER[i%4]:
                fn = models[name].scores
                ns = []
                for g in batch:
                    t = perf_counter_ns()
                    fn(g)
                    ns.append(perf_counter_ns()-t)
                writer.writerows((i+1,name,j,v) for j,v in enumerate(ns))
                stats.append(dict(round=i+1,method=name,median_us=float(np.median(ns)/1e3),
                                  p95_us=float(np.percentile(ns,95)/1e3)))
    return stats


def extras():
    result = {}
    for label, keys, n in [('blind10', ev.UNSEEN, 481), ('dm09', range(1,6), 173)]:
        data = []
        for key in keys:
            with np.load(ROOT/'data'/f'{label}-{key}.npz',allow_pickle=False) as raw:
                data.append((str(key),tuple(raw[k] for k in ('ix','t','g','speed'))))
        ref = None
        reports = {}
        for name in FACTORIES:
            model = build(name)
            rows = [r for key,signals in data for r in ev.measure(model,key,signals)]
            check(len(rows)==n,label)
            if ref is None:
                ref = rows
            diff = fast.compare(rows,ref)
            check(not any(diff['changed'].values()), label+' mismatch '+name)
            reports[name] = diff
        result[label] = dict(summary=ev.summarize(ref),parity=reports)
        print(label, n, 'OK',flush=True)
    return result


def trial(out, cycles):
    warmup = ev.load(TEST,'04')[2][:32,:20]
    stats, ref = [], None
    with (out/'requests.csv').open('x',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['round','method','request','slot','decision','ms'])
        for i in range(4*cycles):
            for name in ORDER[i%4]:
                model = build(name)
                for g in warmup:
                    model.scores(g)
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    t = perf_counter_ns()
                    metric = ev.evaluate(TEST, Path(tmp), model=model)
                    wall = (perf_counter_ns()-t)*1e-6
                    result, count = fast.decisions(Path(tmp))
                rows = result['rows']
                check(not model.fallback,'model fault')
                if hasattr(model, 'calls'):
                    check(model.calls==count+len(warmup), 'session calls changed')
                if ref is None:
                    ref = result
                check(all(result[k]==ref[k] for k in ('groups','motor','model')), 'summary changed')
                diff = fast.compare(rows,ref['rows'])
                check(not any(diff['changed'].values()), 'different outputs '+name)
                times = np.array([r['ms'] for r in rows])
                check(np.all(np.isfinite(times)) and np.min(times)>0, 'timing')
                writer.writerows((i+1,name,j,r['slot'],r['decision'],r['ms']) for j,r in enumerate(rows))
                file.flush()
                row = dict(round=i+1,method=name,slots=count,n=len(rows),wall_ms=wall,
                           mean_ms=metric['gecikme_ort_ms'],p95_ms=metric['gecikme_p95_ms'],
                           median_ms=float(np.median(times)),p99_ms=float(np.percentile(times,99)),
                           changed=diff['changed'])
                stats.append(row)
                dump(out/'progress.json',stats)
                print(i+1,name,'mean / p95 (ms)',row['mean_ms'],row['p95_ms'],flush=True)
    records = [{k:v for k,v in r.items() if k!='ms'} for r in ref['rows']]
    sums = hashlib.sha256(json.dumps(records,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return dict(rounds=stats,groups=ref['groups'],reference_row_digest=sums)


def aggregate(rows, keys):
    def values(k,name):
        return np.array([r[k] for r in rows if r['method']==name])
    result={}
    for k in keys:
        result[k] = {}
        for name in FACTORIES:
            val=values(k,name)
            base=values(k,'o111')
            result[k][name] = dict(median=float(np.median(val)),min=float(val.min()),max=float(val.max()),
               ratio_ref=float(np.median(values(k,'ref')/val)),
               saved_vs_o111_percent=float(100*np.median(1-val/base)),
               wins_vs_o111=int(sum(val<base)))
    return result


def main(out,cycles):
    check(cycles in (1,2,3), 'cycles')
    sha=fast.manifest(ROOT,True)
    check(sha['npz_files']==405,'data')
    sha['code'] = {f:fast.digest(Path(__file__).resolve().parent/f) for f in ['karsilastir.py','aday.py','birlesik.py','test_birlesik.py']}
    out.mkdir(exist_ok=False,parents=True)
    report = dict(machine=platform.machine(),os=platform.system(),python=platform.python_version(),
        numpy=np.__version__,ort=ort.__version__,provider='CPUExecutionProvider',threads=1,hashes=sha,
        seed=31421,cycles=cycles,order=ORDER,fault_probe_claude=ariza())
    dump(out/'config.json',report)
    report['scores']=timing(out)
    report['single']=aggregate(report['scores'],['median_us','p95_us'])
    dump(out/'single.json',report['single'])
    report['extra']=extras()
    dump(out/'extra.json',report['extra'])
    report['evaluation']=trial(out,cycles)
    report['requests']=aggregate(report['evaluation']['rounds'],['mean_ms','p95_ms','median_ms','p99_ms','wall_ms'])
    dump(out/'summary.json',report)
    print('OK',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cycles',type=int,default=1)
    args=p.parse_args()
    main(args.out,args.cycles)
