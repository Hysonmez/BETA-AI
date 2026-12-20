"""Build the offline STABIL comparison from saved decisions. Never runs a predictor."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .replay17 import DOC, ROOT, cases, verify as verify_lock
from .replay16 import describe, DEADLINE, LIMIT

VERSIONS = ('v14', 'v16', 'v17')
COUNTS = {'legacy':3286, 'fresh':859, 'prior':173, 'seen':182, 'mito':535, 'holdout':1032,
          'external':1910, 'seafar':2852, 'canoe17':561}
BOARD = DOC/'board'
DEST = ROOT/'STABIL-V17.html'


def read(folder):
    with np.load(folder/'trace.npz', allow_pickle=False) as z:
        traces = dict(z)
    return traces, json.loads((folder/'metrics.json').read_text())


def verify(rows, ix, y, t, cap):
    n = len(ix)
    if rows.shape != (n,10) or not np.isfinite(rows).all():
        raise ValueError('invalid trace dimensions or non-finite number')
    j = rows[:,1].astype(int)
    if (not np.array_equal(rows[:,0],ix) or not np.array_equal(j,rows[:,1])
            or (j < 0).any() or (j > cap).any() or not np.isin(rows[:,2],[0,1]).all()
            or (rows[:,9] < 0).any() or not np.array_equal(rows[:,2],rows[:,4] <= LIMIT)):
        raise ValueError('index, decision or time mismatch')
    ii = np.arange(n)
    for i, want in ((5,y[:,0]),(6,y[ii,j]),(7,t[ii,j]),
                    (8,((y<=LIMIT)&(t<=DEADLINE)).any(1))):
        if not np.array_equal(rows[:,i],want):
            raise ValueError(f'trace disagrees with independent target {i}')


def extract(z, meta):
    out = {}
    for group in ('legacy','holdout','prior','canoe17','seafar','fresh','seen','mito','external'):
        entries, each = [], [[],[],[]]
        for key, ix, _, y, t in cases(group):
            if not re.fullmatch(r'[a-zA-Z0-9_-]+', key):
                raise ValueError('invalid voyage name')
            for i, name in enumerate(VERSIONS):
                trace = z[f'{name}.{group}.{key}']
                verify(trace, ix, y, t, 9 if i == 0 else 8)
                each[i].append(trace)
            for k, origin in enumerate(ix):
                choices = []
                for group_traces in each:
                    r = group_traces[-1][k]
                    choices.append([int(r[1]),int(r[2]),float(r[3]),float(r[4]),round(r[9],6)])
                entries.append([key,int(origin),y[k].tolist(),t[k].tolist(),*choices])
        if len(entries) != COUNTS[group]:
            raise ValueError('missing rows')
        for name, parts in zip(VERSIONS, each):
            expected = meta['summary'][name+'.'+group]
            for field, value in describe(np.concatenate(parts)).items():
                if not np.isclose(value,expected[field],atol=1e-6,rtol=1e-7):
                    raise ValueError(f'inconsistent summary {name} {group} {field}')
        out[group] = entries
    return out


def generate(dest=DEST):
    z, meta = read(BOARD)
    if (meta['machine'] not in ('arm64','aarch64') or
            meta['engine'] != 'CPUExecutionProvider' or
            meta.get('board') != 'O1-11'):
        raise ValueError('the published report needs the O1 CPU trace')
    if meta.get('lock') != verify_lock():
        raise ValueError('trace and frozen experiment differ')
    payload = dict(data=extract(z, meta), limit=LIMIT, deadline=DEADLINE,
                   source='O1-11 · CPU · ORT '+meta['runtime'],
                   sha=hashlib.sha256((BOARD/'trace.npz').read_bytes()).hexdigest())
    raw = json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    template = (ROOT/'web/rapor17.html').read_text(encoding='utf8')
    marker = '/* DATA */null'
    if '</' in raw or template.count(marker) != 1:
        raise ValueError('invalid embedding')
    dest.write_text(template.replace(marker,raw),encoding='utf8')
    print('Verified',sum(COUNTS.values())*3,'decisions in',len(COUNTS),'groups')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEST)
    a=p.parse_args()
    generate(a.out)
