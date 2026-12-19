"""İDA deneyleri. Simülasyon zamanı 5 Hz, test duvar saatini beklemez."""
from pathlib import Path
import sys
import argparse
import time
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ida import Scenario
from aqua import Detector
from deney73 import ranges


def trial(model,case,closed,capacity,seconds):
    scene=Scenario(case,'sim',closed=closed,capacity=capacity)
    rows, gen, proc = [], [], []
    for i in range(seconds*5):
        start=time.perf_counter()
        r=scene.tick(model)
        ms=(time.perf_counter()-start)*1000
        rows.append(r)
        gen.append(r['render_ms'])
        proc.append(max(0,ms-gen[-1]))
    def first(predicate):
        return next((r['t'] for r in rows if predicate(r)),None)
    def stats(values):
        return np.percentile(values,[50,95,100]).round(4).tolist()
    err=[r['water']['error_cm'] for r in rows if r['water']['cm'] is not None]
    cross=first(lambda r:r['water']['true_cm']>=12)
    alarm=first(lambda r:r['water']['state']=='limit')
    stop=first(lambda r:not r['input'])
    pump=lambda r:r['pump']['durum']=='çalışıyor'
    return dict(case=case,closed=closed,capacity=capacity,frames=len(rows),read=len(err),
        mae_cm=round(float(np.mean(err)),5) if err else None,
        peak_cm=rows[-1]['sim']['peak_cm'],capped=rows[-1]['sim']['capped'],
        cross_s=cross,alarm_s=alarm,delay_s=round(alarm-cross,3) if None not in (cross,alarm) else None,
        loss_s=stop,conditional_s=first(lambda r:r['water']['conditional'] is not None),
        missing_air_s=sum(r['air'] is None for r in rows)/5,
        pump_s=sum(map(pump,rows))/5,
        blind_pump_frames=sum(pump(r) and r['water']['cm'] is None for r in rows),
        invalid_as_normal=sum((not r['input'] or not r['air']) and r['risk']['severity']==0 for r in rows),
        render_ms=stats(gen),processing_ms=stats(proc),over200=sum(a+b>200 for a,b in zip(gen,proc)))


def run(engine,seconds):
    model=Detector(engine)
    cases=[('baskin',False),('baskin',True),('donma_baskin',True),('donma_dur',True),
           ('sensor',True),('doygun',True),('kamera',True),('birlikte',True)]
    trials=[trial(model,c,b,1.,seconds) for c,b in cases]
    for r in trials:
        if r['blind_pump_frames'] or r['invalid_as_normal']:
            raise RuntimeError(str(r))
    return dict(engine=model.mode,seconds=seconds,range_c_rh=ranges(),trials=trials)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--motor',choices=('cpu','tidl8'),default='cpu')
    p.add_argument('--seconds',type=int,default=40,choices=range(36,601),metavar='36..600')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=run(a.motor,a.seconds)
    with a.out.open('x') as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')
