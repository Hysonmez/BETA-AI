"""Deterministic temporal probes. The inputs are levels, not camera frames."""
import argparse
import json
import math
from pathlib import Path
from random import Random
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from takip import Tracker


class Previous(Tracker):
    """Use the unmodified short/slow windows as the comparison."""
    extended = False


class Cyclic(Tracker):
    forecast_cycles = True


def cases(seed):
    rng = Random(seed)
    for _ in range(24):
        period = rng.uniform(.95, 2.6)
        rise = rng.uniform(.18, .36)
        amplitude = rng.uniform(.26, .49)
        phase = rng.uniform(0, 2*math.pi)
        def wave(t):
            return amplitude*math.sin(2*math.pi*t/period+phase)
        yield 'dalga_dolum', lambda t: 3+rise*t+wave(t), 9/rise
        yield 'dalga_sabit', lambda t: 10.8+wave(t), None
        yield 'dalga_azalan', lambda t: 10.7-.08*t+wave(t), None
        cycle = rng.uniform(7., 13.)
        on = rng.uniform(1.6, 3.4)
        delta = rng.uniform(.82, 1.35)
        def fill(t):
            return 12-7*delta+delta*(math.floor(t/cycle)+min(1., t%cycle/on))
        yield 'aralikli', fill, 6*cycle+on
        yield 'iki_dolum_sonra_dur', lambda t: fill(min(t,cycle+on))+4*delta, None
        yield 'gurultu', lambda t: 10.5+rng.gauss(0, .10), None


def challenge(seed):
    # Extra conditions: random phase, two waves, noisy readings and jittered
    # pump starts. Paired cancellations share a prefix with successful fills.
    rng = Random(seed)
    for _ in range(20):
        rate = rng.uniform(.15, .34)
        p = rng.uniform(1., 3.4)
        phase = rng.uniform(0, 2*math.pi)
        def surface(t):
            return (.37*math.sin(t*2*math.pi/p+phase) + .14*math.sin(t*3.7)
                    + rng.gauss(0,.04))
        yield 'birlesik_dalga', lambda t: 3+rate*t+surface(t), 9/rate
        yield 'yalpa', lambda t: 10.5+surface(t), None
        cycle = rng.uniform(7, 11)
        starts = [i*cycle + rng.uniform(-.4,.4) for i in range(7)]
        def fill(t, count):
            return 5+sum(min(1.,max(0.,(t-s)/2)) for s in starts[:count])
        yield 'degisken_aralik', lambda t: fill(t,7), starts[-1]+2
        yield 'son_dolum_iptal', lambda t: fill(t,6), None
        yield 'tek_dolum', lambda t: 7+min(t,3.5), None


def evaluate(seed, factory, scenarios=cases):
    data = {}
    for group, fn, crossing in scenarios(seed):
        tr = factory(12)
        rows = []
        for i in range(math.ceil((crossing or (60 if scenarios is cases else 90))*5)):
            t = i/5
            r = tr.update(t, fn(t))
            rows.append(dict(r, kosullu=tr.conditional))
        first = next((r['t'] for r in rows if r['state']=='near'), None)
        hit = next((r['t'] for r in rows if r['state']=='limit'), None)
        last = next((r['t'] for r in reversed(rows) if r['state']=='near'), None)
        data.setdefault(group, []).append(dict(ilk_kosullu=next((r['t'] for r in rows if r['kosullu']), None),
            son_kosullu=next((r['t'] for r in reversed(rows) if r['kosullu']), None),
            ilk_dogrudan=next((r['t'] for r in rows if r['state']=='near' and not r['kosullu']), None),
            son_sn=rows[-1]['t'], ilk_uyari=first, son_uyari=last, ilk_esik=hit,
            hedef_sn=round(crossing,3) if crossing else None,
            avans_sn=round(crossing-first,3) if crossing and first is not None else None))
    return data


def summary(data):
    out = {}
    for group, items in data.items():
        leads = [r['avans_sn'] for r in items if r['avans_sn'] is not None]
        out[group] = dict(dizi=len(items),
                          kosullu=sum(r['ilk_kosullu'] is not None for r in items),
                          dogrudan=sum(r['ilk_dogrudan'] is not None for r in items),
                          uyari=sum(r['ilk_uyari'] is not None for r in items),
                          en_az_5sn=sum(t >= 5 for t in leads),
                          medyan_sn=round(median(leads),3) if leads else None,
                          sonda_uyari=sum(r['son_uyari'] == r['son_sn'] for r in items if r['hedef_sn'] is None),
                          esik=sum(r['ilk_esik'] is not None for r in items))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=5819)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    report = {}
    for key, group in (('temel', cases), ('ek', challenge)):
        for version, cls in (('v57', Previous), ('surekli', Tracker), ('dongu', Cyclic)):
            traces = evaluate(args.seed, cls, group)
            totals = summary(traces)
            print(key, version, {k:(v['uyari'], v['en_az_5sn'],v['sonda_uyari'])
                                 for k,v in totals.items()}, flush=True)
            report[key+'_'+version] = dict(ozet=totals, diziler=traces)
    d = report['ek_dongu']['diziler']
    pairs = list(zip(d['degisken_aralik'], d['son_dolum_iptal']))
    # At 5 Hz, the first cleared frame follows the last conditional by 0.2 s.
    delays = [round(c['son_kosullu']+.2-(f['hedef_sn']-2),3) for f,c in pairs
              if c['son_kosullu'] is not None and c['son_kosullu'] < c['son_sn']]
    paired = dict(cift=len(pairs), ayni_erken_kosullu=sum(
        f['ilk_kosullu'] is not None and f['ilk_kosullu']==c['ilk_kosullu'] < f['hedef_sn']-2
        for f,c in pairs), geri_cekilme_sn=delays,
        ortalama_sn=round(sum(delays)/len(delays),3) if delays else None)
    args.out.write_text(json.dumps(dict(tohum=args.seed, iptal=paired, sonuc=report),
                                   indent=2, allow_nan=False)+'\n')
