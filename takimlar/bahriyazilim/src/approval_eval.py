"""Evaluate both approvals at one committed time. No target input to the selector."""
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .approval import Planner
from .evaluate10 import COUNTS, POHANG, UNSEEN, choose, load, segment, summarize
from .mission10 import PROFILES
from .wave17 import Network

BUDGET = PROFILES['standard'].budget


def score(rows, field='decision', *, strict=False):
    """Positive class = chosen block actually within the rotation budget."""
    yes = np.array([r[field] == 'oner' for r in rows])
    pos = np.array([r['measured'] <= BUDGET for r in rows])
    if strict:
        pos &= np.array([r['delay'] <= .9 + 1.e-9 for r in rows])
    tp, fp = int(sum(yes & pos)), int(sum(yes & ~pos))
    fn, tn = int(sum(~yes & pos)), int(sum(~yes & ~pos))
    return dict(n=len(rows), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None)


def compare(rows):
    if not rows:
        raise ValueError('no requests')
    ref = score(rows, 'reference')
    new = score(rows)
    result = dict(reference=ref, confirmed=new,
                  strict_reference=score(rows, 'reference', strict=True),
                  strict_confirmed=score(rows, strict=True),
                  changed=sum(r['reference'] != r['decision'] for r in rows),
                  late=sum(r['delay'] > .9 + 1.e-9 for r in rows),
                  eligible=sum(r['eligible'] for r in rows))
    for name, flag in [('added', 'oner'), ('removed', 'temkinli')]:
        part = [r for r in rows if r['decision'] == flag and r['reference'] != flag]
        result[name] = dict(within=sum(r['measured'] <= BUDGET for r in part),
                            above=sum(r['measured'] > BUDGET for r in part))
    return result


def replay(timing, network, key, data):
    ix, t, G, Y = data[:4]
    n = len(ix)
    if (not n or ix.shape != (n,) or G.shape != (n, 29, 3) or t.shape != (n, 29)
            or Y.shape not in ((n, 10), (n, 14))
            or not np.issubdtype(ix.dtype, np.integer)
            or not all(np.isfinite(a).all() for a in (ix,t,G,Y))
            or (ix < 0).any() or (np.diff(ix) < 50).any() or (Y < 0).any()
            or (abs(np.diff(t, axis=1) - .1) > .060001).any()):
        raise ValueError('invalid trial '+key)
    app = Planner(timing, network)
    rows = []
    for i, index in enumerate(ix):
        if i and key not in POHANG and index != ix[i-1]+50:
            app.reset()
        begin = perf_counter_ns()
        # choose() passes only g[j:j+20] at step j and rejects fallback.
        result = choose(app, G[i])
        elapsed = (perf_counter_ns()-begin)*1.e-6
        j = result['slot']
        value = float(Y[i, j])
        app.cal.observe(result['estimate'], value)
        row = {k:v for k,v in result.items() if k not in ('forecast','state','fallback')}
        row.update(key=key, ix=int(index), ms=elapsed,
                   delay=float(t[i, 19+j]-t[i, 19]), first=float(Y[i, 0]),
                   measured=value, eligible=bool(np.min(Y[i, :10]) <= BUDGET))
        rows.append(row)
    return rows


def main_trials(root):
    for key in COUNTS:
        yield key, load(root, key)
    for key in UNSEEN:
        yield 'later-'+key, segment(root, key)


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+'\n',
                    encoding='utf-8')


def evaluate(root, out, model):
    """Default competition run. Only use inputs from TEST_SETI, no secondary sets."""
    network = Network()
    rows = []
    for key, data in main_trials(Path(root)):
        rows.extend(replay(model, network, key, data))
    main = summarize(rows)
    paired = compare(rows)
    timing = [r['ms'] for r in rows]
    new = paired['confirmed']
    extra = dict(mean_wait_s=main['wait'], approved=main['accepted'], wrong=main['wrong'],
                 missed=main['missed'], coverage=main['coverage'],
                 chosen_f1=new['f1'], chosen_precision=new['precision'],
                 chosen_recall=new['recall'], reference_f1=paired['reference']['f1'],
                 true_positive=new['tp'], true_negative=new['tn'],
                 late_900ms=paired['late'], strict_f1=paired['strict_confirmed']['f1'])
    result = dict(metrik_adi='ilk_firsata_gore_acisal_hiz_azalmasi_yuzde',
                  metrik_degeri=main['gain'], ornek_sayisi=len(rows),
                  gecikme_ort_ms=float(np.mean(timing)),
                  gecikme_p95_ms=float(np.percentile(timing, 95)),
                  ek_metrikler={k:v for k,v in extra.items() if v is not None})
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    write(out/'kararlar.json', dict(groups={'all': main}, paired=paired, rows=rows))
    write(out/'sonuc.json', result)
    return result
