"""Eşzamanlı deneyi dondurulmuş tahminler ve son değerle karşılaştır."""
import sys
import json
import numpy as np
from pathlib import Path
from iklim_tekrar import board, archive, Climate
from iklim7.dongu import olaylar


def evaluate(rows):
    errors = {k: [] for k in ['son','v7','v71','v72']}
    warn, events = [], []
    for i, r in enumerate(rows):
        if not r:
            continue
        if r['warning']:
            warn.append(i)
        if r['heating_event']:
            events.append(i)
        if i < 30:
            continue
        a = rows[i-30]
        if not a or not a['pred'] or r['index'] != a['index']+30 or any(not x for x in rows[i-30:i+1]):
            continue
        for name, point in zip(errors,[[a['temp'],a['rh']], a['pred'][2:4], a['pred_adaptive'],a['pred72']]):
            errors[name].append(np.abs(np.array(point)-[r['temp'],r['rh']]))
    return dict(ornek=len(rows),gecerli=sum(bool(r) for r in rows),hedef=len(errors['son']),
                egilim_sayisi=sum(bool(r and r['humidity_trend']) for r in rows),
                mae={k:np.mean(v,axis=0).round(6).tolist() if v else None for k,v in errors.items()},
                olay=olaylar(warn,events,len(rows)))


def replay(data):
    m=Climate()
    return evaluate([m.add(y,'archive') for y in data])


def read(file):
    seq=[json.loads(line) for line in Path(file).read_text().splitlines()]
    dt=np.diff([r['t'] for r in seq])
    if not all(.5<=x<=1.5 for x in dt):
        raise ValueError('Örnekleme aralığı kesintili')
    return dict(kaynak=seq[0]['ortam'],sure=seq[-1]['t'],**evaluate([r['air'] for r in seq]))


if __name__=='__main__':
    out={'gelistirme_o1':replay(board()),'gelistirme_oda':replay(archive())}
    for f in sys.argv[1:]:
        out[Path(f).stem]=read(f)
    print(json.dumps(out,indent=2,allow_nan=False))
