"""Turn saved V1.7 and V1.8 O1/CPU decisions into an offline, read-only comparison.

All displayed counts are recomputed from the recorded decisions. The viewer
never runs ONNX inference or chooses a model from the observed outcomes.
"""
import argparse
from dataclasses import asdict
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np

from src.route18 import Policy
from .panel17 import COUNTS, ROOT, cases, verify
from .replay16 import DEADLINE, LIMIT

DOC = ROOT/'docs/v18'
HISTORY = ROOT/'docs/v17/board'
CURRENT = DOC/'board'
DEST = ROOT/'STABIL-V18.html'
ORDER = ('legacy','holdout','prior','canoe17','seafar','fresh','seen','mito','external')


def source(folder, method):
    """Retain the historic V1.7 baseline, except for the new paired vessel.

    Other replay algorithms in the same archive are not substituted for the
    frozen baseline. The same-run V1.7 decisions verify the veto rule.
    """
    raw = (folder/'trace.npz').read_bytes()
    meta = json.loads((folder/'metrics.json').read_text(encoding='utf8'))
    board = meta['board']
    if not isinstance(board,str) or not re.fullmatch(r'[A-Za-z0-9 ._+()-]{1,52}',board):
        raise ValueError('invalid source label')
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        rows = {k[len(method)+1:]:z[k] for k in z.files if k.startswith(method+'.')}
        extra = {k[4:]:z[k] for k in z.files if method=='v18' and k.startswith('v17.')}
    return rows,extra,dict(board=board,sha256=hashlib.sha256(raw).hexdigest())


def check_selector(a):
    if (a.ndim != 2 or a.shape[1] < 15 or not np.isfinite(a[:,:15]).all()
            or not np.isin(a[:,10],[0,1,2]).all() or not np.isin(a[:,13],[0,1]).all()
            or (a[:,11] > 96).any() or (a[:,14] < 0).any() or (a[:,11] < 0).any() or (a[:,11] % 1 != 0).any()):
        raise ValueError('invalid selector trace')


def verify_selector(b, reference, ix, y, t):
    """Validate the veto against V1.7 before checking the pre-veto forecast."""
    check_selector(b)
    if len(b) != len(ix):
        raise ValueError('request count mismatch')
    verify(reference[:,:10],ix,y,t,8)
    raw = b[:,:10].copy()
    veto = np.zeros(len(b),dtype=bool)
    if b.shape[1] >= 16:
        veto = ((b[:,10] != 0) & (b[:,4] <= LIMIT) &
                (b[:,1] == reference[:,1]) & (reference[:,2] == 0))
        if not np.array_equal(b[:,15],veto) or np.any(b[veto,2] != 0):
            raise ValueError('invalid same-target veto')
        raw[veto,2] = 1
    if b.shape[1] >= 17 and (not np.isfinite(b[:,16]).all() or np.any(b[:,16] < b[:,9])):
        raise ValueError('invalid total time')
    verify(raw,ix,y,t,8)
    return veto


def decision(r, ms):
    return [int(r[1]), int(r[2]), float(r[3]), float(r[4]), None if ms is None else float(ms)]


def extract(old, new, rerun=None):
    out = {}
    expected = set()
    groups = ORDER
    if any(k.startswith('novel.') for k in new):
        from .replay18 import cases as extra_cases
        groups += ('novel',)
    for group in groups:
        items = []
        for key, ix, _, y, t in (extra_cases(group) if group=="novel" else cases(group)):
            if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_. -]*', key):
                raise ValueError('invalid voyage name')
            name = group+'.'+key
            expected.add(name)
            a,b = old[name],new[name]
            verify(a[:,:10],ix,y,t,8)
            veto = verify_selector(b,(rerun or {}).get(name,a),ix,y,t)
            for k, origin in enumerate(ix):
                sel = b[k]
                cause = [int(sel[10]),int(sel[11]),float(sel[12]),int(sel[13]),float(sel[14]),int(veto[k])]
                old_ms = None if group=='novel' and a[k,9]==0 else a[k,9]
                # Column 9 stops when the selected model commits, before all shadow decisions.
                new_ms = sel[16] if len(sel)>16 else None
                items.append([key,int(origin),y[k].tolist(),t[k].tolist(),cause,
                              decision(a[k],old_ms),decision(sel,new_ms)])
        if not items or (group in COUNTS and len(items) != COUNTS[group]):
            raise ValueError('incomplete group '+group)
        out[group] = items
    if set(old)!=expected or set(new)!=expected:
        raise ValueError('unexpected experiment keys')
    return out


def generate(dest=DEST):
    a, _, ref = source(HISTORY,'v17')
    b, extra, current = source(CURRENT,'v18')
    a.update({k:v for k,v in extra.items() if k.startswith('novel.')})
    payload = dict(data=extract(a,b,extra),policy=asdict(Policy()),limit=LIMIT,deadline=DEADLINE,ref=ref,current=current)
    raw = json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    template = (DOC/'rapor18.html').read_text(encoding='utf8')
    marker = '/* DATA */null'
    if '</' in raw or template.count(marker)!=1:
        raise ValueError('invalid embedding')
    dest.write_text(template.replace(marker,raw),encoding='utf8')
    print('V1.8',current['board'],sum(map(len,payload['data'].values())),'paired requests',len(payload['data']),'groups')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEST)
    generate(p.parse_args().out)
