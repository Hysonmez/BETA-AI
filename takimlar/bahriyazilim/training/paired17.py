"""O1-11 eşli seyir çözümlemesi. Sadece dondurulmuş izleri okur."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

DOC = Path(__file__).resolve().parents[1] / 'docs/v17'
DIGEST = 'ec738b7a110f00d02fee75b98b165b5faebb8ffe434158026d950d570e60c894'
N = 10000
SEED = 171209
FIELDS = ('movement_gain_pp', 'correct_per_request_pp', 'wrong_per_request_pp')
GROUPS = ('legacy','holdout','canoe17','prior','seen','fresh','mito','external','seafar')


def pair(a, b):
    if (a.shape != b.shape or a.shape[1] != 10 or not len(a)
            or not np.array_equal(a[:,[0,5,8]], b[:,[0,5,8]])
            or np.any(np.diff(a[:,0]) <= 0)):
        raise ValueError('eşleşmeyen istek')
    def status(v):
        yes = v[:,2] == 1
        wrong = yes & (v[:,6] > 1.5)
        return yes & ~wrong & (v[:,7] <= .9000001), wrong
    ha, ea = status(a)
    hb, eb = status(b)
    return np.array([len(a), a[:,5].sum(), (a[:,6]-b[:,6]).sum(),
                     (hb & ~ha).sum(), (ha & ~hb).sum(),
                     (eb & ~ea).sum(), (ea & ~eb).sum()], dtype='d')


def rates(v):
    n, first, saved, won, lost, new, fixed = v.T
    return 100*np.stack((saved/first, (won-lost)/n, (new-fixed)/n), axis=-1)


def item(v):
    n, _, _, won, lost, new, fixed = map(int, v)
    return dict(n=n, new_correct=won, lost_correct=lost, delta_correct=won-lost,
                new_wrong=new, fixed_wrong=fixed, delta_wrong=new-fixed,
                **dict(zip(FIELDS, map(float,rates(v).round(5)))))


def group(z, name, seed):
    # Match within the same physical slice before combining repeated source IDs.
    units = {}
    for key in sorted(k for k in z.files if k.startswith(f'v17.{name}.')):
        _, _, part = key.split('.', 2)
        trip = part.removeprefix('suffix-').removeprefix('tail-')
        matched = pair(z['v16.'+key[4:]], z[key])
        units[trip] = units.get(trip, 0) + matched
    m = len(units)
    x = np.stack(list(units.values()))
    total = x.sum(0)
    result = dict(**item(total), n_sources=m, resampled95=None, omit_one=None,
                  by_source={k:item(v) for k,v in units.items()})
    if m > 1:
        rng = np.random.Generator(np.random.PCG64(seed))
        sums = x[rng.integers(0,m,size=(N,m))].sum(1)
        ci = np.percentile(rates(sums), [2.5,97.5],axis=0).T
        result['resampled95'] = dict(zip(FIELDS, ci.round(5).tolist()))
        result['omit_one'] = {k:item(total-v) for k,v in units.items()}
    return result


def report():
    raw = (DOC/'board/trace.npz').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise ValueError('O1-11 karar arşivi değişmiş')
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        result={name:group(z,name,SEED+i) for i,name in enumerate(GROUPS)}
    if sum(r['n'] for r in result.values())!=11390:
        raise ValueError('eksik kayıt')
    return dict(trace_sha256=DIGEST, comparison='V1.7 - V1.6', seed=SEED,
                draws=N, groups=result)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    out=DOC/'paired/summary.json'
    content=json.dumps(report(),indent=2,allow_nan=False,ensure_ascii=False)+'\n'
    if args.write:
        out.write_text(content,encoding='utf-8')
    if out.read_text(encoding='utf-8') != content:
        raise ValueError('tekrar sonucu farklı')
    print('O1-11 · 11.390 eşli istek ve 9 grup doğrulandı.')
