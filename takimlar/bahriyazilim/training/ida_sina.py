"""Paired runtime test. Live HDC2010, water simulated. No connection to actuators."""
import argparse
from pathlib import Path
import json
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from aqua import Detector
from ida import Live, Scenario


def compare(rows):
    errors, last, adapt = [], [], []
    for old, now in zip(rows, rows[30:]):
        if not old or not now or not old['pred'] or now['index'] != old['index']+30:
            continue
        errors.append([abs(now[k]-old['pred'][j+2]) for j,k in enumerate(('temp','rh'))])
        last.append([abs(now[k]-old[k]) for k in ('temp','rh')])
        if old.get('pred_adaptive'):
            adapt.append([abs(now[k]-old['pred_adaptive'][j]) for j,k in enumerate(('temp','rh'))])
    return dict(n=len(errors), mae=np.mean(errors, axis=0).tolist() if errors else None,
                persistence=np.mean(last, axis=0).tolist() if last else None,
                adaptive=np.mean(adapt, axis=0).tolist() if adapt else None)


def run(engine, secs, path, live):
    model = Detector(engine)
    monitor = Live() if live else None
    scenario = Scenario('birlikte','hdc' if live else 'archive')
    begin = time.monotonic()
    rows, times, count, fan, pump = [], [], 0, 0, 0
    diffs, first = [], None
    crossing = 3 + (12-3.2)/.53
    with path.open('x') as out:
        for i in range(secs*5):
            if live:
                time.sleep(max(0, begin+i/5-time.monotonic()))
            start = time.monotonic()
            if monitor and i%5 == 0:
                monitor.step(start)
            r = scenario.tick(model, monitor)
            times.append((time.monotonic()-start)*1000)
            if i%5 == 0:
                rows.append(r['air'])
            truth = min(14., 3.2 + .53*max(0., r['t']-3))
            if r['water']['cm'] is not None:
                diffs.append(abs(r['water']['cm']-truth))
            if first is None and r['water']['state'] == 'limit':
                first = r['t']
            count += int(r['water']['cm'] is not None)
            fan += int(bool(r['air'] and r['air']['fan']))
            pump += int(r['pump']['durum']=='çalışıyor')
            out.write(json.dumps(dict(elapsed=round(start-begin,4),ms=times[-1],**r))+'\n')
            if i%5 == 0:
                out.flush()
    return dict(source=scenario.source, water='sim', engine=model.mode, frames=len(times),
                water_mae_cm=float(np.mean(diffs)) if diffs else None,
                threshold_s=crossing, first_limit_s=first,
                delay_s=None if first is None else first-crossing,
                reads=count, samples=sum(x is not None for x in rows),
                seconds=round(time.monotonic()-begin,3), ms=np.percentile(times,[50,95,100]).tolist(),
                over200=sum(v>200 for v in times), fan_frames=fan, pump_frames=pump,
                forecast30=compare(rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--hdc',action='store_true')
    p.add_argument('--engine',choices=('cpu','tidl8'),default='cpu')
    p.add_argument('--seconds',type=int,default=120,choices=range(40,601),metavar='40..600')
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    result=run(a.engine,a.seconds,a.out,a.hdc)
    with a.out.with_suffix('.json').open('x') as report:
        report.write(json.dumps(result,indent=2)+'\n')
    print(result)
