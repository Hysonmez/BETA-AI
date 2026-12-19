"""Uygulamanın ürettiği ön uyarıları gerçekleşen olaylarla eşleştir."""
import json
from iklim_tekrar import board, ROOT
from ida import Climate, archive, csv_oku, climate_input
from iklim7.dongu import olaylar


def score(samples):
    climate = Climate()
    events, old, new = [], [], []
    risk = 0
    for i, sample in enumerate(samples):
        row = climate.add(sample, 'archive')
        if climate.tracker.dongu.uyari:
            old.append(i)
        if row['warning']:
            new.append(i)
        if row['heating_event']:
            events.append(i)
        risk += int(row['rising'])
    return dict(n=len(samples), olay=events, egilim_sn=risk,
                v7=olaylar(old, events, len(samples)), v71=olaylar(new, events, len(samples)))


if __name__ == '__main__':
    seq = {n: csv_oku(ROOT/'training/iklim7'/(n+'.csv'))
           for n in ('egitim', 'dogrulama', 'kalibrasyon420')}
    seq.update(oda=archive(), o1_11=board())
    for case in ('seyir', 'sicak', 'birlikte'):
        seq['sim_'+case] = [climate_input(case, i) for i in range(300)]
    print(json.dumps({n:score(s) for n,s in seq.items()}, indent=2))
