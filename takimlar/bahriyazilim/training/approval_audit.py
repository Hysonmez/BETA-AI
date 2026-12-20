"""Paired replay. No fitting, no post-hoc selection of records or hyperparameters."""
import argparse
import csv
import hashlib
import json
import platform
import resource
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.approval_eval import compare, main_trials, replay, score, write, BUDGET
from src.evaluate10 import ROOT, measure
from src.wave17 import Network, Settings

sys.path.insert(0, str(ROOT/'hizli'))
from birlesik import Birlesik

SOURCES = {
    'additional': ('blind10-*.npz', 481),
    'h2omnix': ('dm09-*.npz', 173),
    'canoe14': ('fresh14/*.npz', 859),
    'canoe16': ('fresh16/*.npz', 1032),
    'canoe17': ('blind17/tail-*.npz', 561),
    'valkyrie': ('novel18/valkyrie.npz', 1106),
    'new': ('onay/*.npz', 370)
}


def trials(group):
    if group == 'main':
        yield from main_trials(ROOT/'test-seti')
        return
    files = sorted((ROOT/'data').glob(SOURCES[group][0]))
    if group == 'new':
        m = json.loads((ROOT/'data/onay/sources.json').read_text())
        if sorted(i['name'] for i in m) != [p.stem for p in files]:
            raise ValueError('range manifest')
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            y = z['speed'] if 'speed' in z else z['y'][:,21:31]
            yield f.stem, (z['ix'], z['t'][:,:29], z['g'], y)


def digest(rows):
    # Includes each request and both approvals, ignores floating point and timing noise.
    h = hashlib.sha256()
    for r in rows:
        h.update(('%s,%d,%d,%s,%s\n' % (r['key'],r['ix'],r['slot'],
                                       r['reference'],r['decision'])).encode())
    return h.hexdigest()


def stats(rows):
    report = compare(rows)
    report['sha256'] = digest(rows)
    report['wait_ms'] = 1000*float(np.mean([r['delay'] for r in rows]))
    report['mean_ms'] = float(np.mean([r['ms'] for r in rows]))
    report['p95_ms'] = float(np.percentile([r['ms'] for r in rows], 95))
    report['max_ms'] = max(r['ms'] for r in rows)
    report['motion_gain'] = 100*(1-sum(r['measured'] for r in rows)/sum(r['first'] for r in rows))
    return report


def verify_reference(before, after):
    if len(before) != len(after):
        raise ValueError('lost request')
    for a, b in zip(before, after):
        if (any(a[k] != b[k] for k in ('ix','slot','estimate','measured','delay','past'))
                or a['decision'] != b['reference'] or a['upper'] != b['reference_upper']):
            raise ValueError((a['key'],a['ix'],'time or baseline changed'))


def audit(out, main_result=None):
    out.mkdir(parents=True, exist_ok=True)
    model = Birlesik()
    net = Network()
    cfg = Settings.load()
    meta = dict(python=platform.python_version(), arch=platform.machine(), numpy=np.__version__,
                runtime=ort.__version__, provider=net.models[0].get_providers(),
                q=cfg.q, budget=BUDGET, groups={})
    with (out/'pairs.csv').open('w',newline='') as f:
        fields = ('group','key','ix','slot','delay','first','measured','estimate',
                  'reference_upper','wave_estimate','width','q','upper','reference',
                  'decision','eligible','ms')
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore',lineterminator='\n')
        writer.writeheader()
        for group in ['main',*SOURCES]:
            before, after, parts = [], [], {}
            for key,data in trials(group):
                a = measure(model,key,data)
                b = replay(model,net,key,data)
                verify_reference(a,b)
                before.extend(a)
                after.extend(b)
                parts[key]=stats(b)
                for row in b:
                    row['group']=group
                    row['nomargin']='oner' if row['estimate']<=BUDGET else 'temkinli'
                    upper = max(row['estimate'],row['wave_estimate']+cfg.q*row['width'])
                    row['fixed']='oner' if upper<=BUDGET else 'temkinli'
                    writer.writerow(row)
            n = 3286 if group=='main' else SOURCES[group][1]
            if len(after) != n:
                raise ValueError((group,len(after)))
            g = stats(after)
            if group == 'main' and main_result:
                saved=json.loads(main_result.read_text())['rows']
                if digest(saved) != g['sha256']:
                    raise ValueError('main run disagrees')
                g['matched_main_output'] = True
            g.update(verified=n, reference_mean_ms=float(np.mean([r['ms'] for r in before])),
                     no_margin=score(after,'nomargin'), fixed_margin=score(after,'fixed'),parts=parts)
            meta['groups'][group]=g
            print(group,n,[round(g[k]['f1'],5) for k in ('reference','confirmed')],
                  g['confirmed']['fp'],flush=True)
    meta['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
    write(out/'summary.json',meta)


if __name__ == '__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=ROOT/'run/approval-audit')
    cli.add_argument('--main-result',type=Path)
    args=cli.parse_args()
    audit(args.out,args.main_result)
