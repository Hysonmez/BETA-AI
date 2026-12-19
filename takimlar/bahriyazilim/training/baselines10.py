"""Exploratory paired comparison. Never change the model or gate from these data."""
import json
import numpy as np
from src.evaluate10 import ROOT, UNSEEN, Candidate, segment, measure
from training.audit09 import compare, NAMES, Forecast

METHODS = ('first', 'observed', 'frequency', 'linear', 'v08', 'tcn', 'gru')


def bootstrap_indices(lengths, block=10, repeats=5000):
    """Resample consecutive runs within each voyage, keeping voyage weights fixed."""
    rng = np.random.default_rng(31410)
    start = 0
    for n in lengths:
        pick = rng.integers(n, size=(repeats, (n + block - 1) // block, 1))
        ids = (pick + np.arange(block)) % n
        yield start + ids.reshape(repeats, -1)[:, :n]
        start += n


def analyse(fresh):
    net = Forecast(NAMES)
    candidate = Candidate()
    cfg = json.loads((ROOT/'docs/select09.json').read_text())['models']
    truth = json.loads((ROOT/'docs/card10/fresh10.json').read_text())
    previous = json.loads((ROOT/'docs/card10/kararlar.json').read_text())['rows'][1686:]
    parts = []
    for k in UNSEEN:
        if fresh:
            with np.load(ROOT/'data'/f'blind10-{k}.npz', allow_pickle=False) as z:
                ix, t, g, y = [z[a] for a in ('ix','t','g','speed')]
        else:
            ix, t, g, y, *_ = segment(ROOT/'test-seti', k)
        slots = compare(g, y, ix, net, cfg)
        rows = measure(candidate, k, (ix, t, g, y))
        if not np.array_equal(slots['gru'], [r['slot'] for r in rows]):
            raise ValueError('GRU batch/stream mismatch')
        if fresh:
            result = truth[k]['v10']
            if len(rows) != result['n'] or sum(r['decision']=='oner' for r in rows) != result['accepted']:
                raise ValueError('Unexpected recommendation count')
        elif not np.array_equal(slots['gru'], [r['slot'] for r in previous if r['key']=='later-'+k]):
            raise ValueError('O1 selection mismatch')
        parts.append((slots, t, y))
    samples = np.hstack(list(bootstrap_indices([len(y) for _,_,y in parts])))
    def outcomes(name):
        return np.concatenate([y[np.arange(len(y)), slots[name]] for slots,_,y in parts]).astype(float)
    first, gru = outcomes('first'), outcomes('gru')
    outcomes_by_method = {}
    for name in METHODS:
        chosen = outcomes(name)
        delay = np.concatenate([t[np.arange(len(t)),19+slots[name]]-t[:,19] for slots,t,_ in parts])
        delta = (gru<=1.5).astype(float) - (chosen<=1.5)
        pp = delta[samples].mean(axis=1)*100
        relative = 100*(1-gru[samples].mean(axis=1)/chosen[samples].mean(axis=1))
        outcomes_by_method[name] = dict(n=len(first), gain=100*(1-chosen.mean()/first.mean()),
            ms=1000*delay.mean(), suitable=int(sum(chosen<=1.5)),
            gru_extra_pp=100*delta.mean(), extra_pp95=np.percentile(pp,[2.5,97.5]).tolist(),
            gru_relative=100*(1-gru.mean()/chosen.mean()), relative95=np.percentile(relative,[2.5,97.5]).tolist())
    return outcomes_by_method

if __name__ == '__main__':
    print(json.dumps({'later':analyse(False),'fresh':analyse(True)},indent=2,allow_nan=False))
