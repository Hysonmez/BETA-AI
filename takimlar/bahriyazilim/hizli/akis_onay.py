"""Causal approval monitor. No device output. Replay and local SPI are mutually exclusive."""
import argparse
import csv
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from birlesik import Birlesik
from src.approval import Planner
from src.approval_eval import BUDGET, write
from src.wave17 import Network


def recorded(path):
    with np.load(path,allow_pickle=False) as data:
        t, g, rms = (data[k] for k in ('t', 'g', 'rms'))
    if (t.ndim!=1 or g.shape!=(len(t),3) or rms.shape!=t.shape
            or not all(np.isfinite(x).all() for x in (t,g,rms)) or (rms<0).any()
            or (abs(np.diff(t)-.1)>.06).any() or not .0 <= t[0] <= .16):
        raise ValueError('invalid recording')
    return (dict(t=float(tm), g=v, rms=float(r)) for tm,v,r in zip(t,g,rms))


def sensor(seconds):
    import fcntl
    from periphery import SPI
    from src.live10 import blocks, read, Icm20948
    dev='/dev/spidev0.3'
    with open(dev, 'rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spi=SPI(dev,0,1000000)
        try:
            chip=Icm20948(spi)
            chip.kimlik_kontrol()
            with chip.aktif() as imu:
                yield from blocks(read(imu,seconds))
        finally:
            spi.close()


def thermals():
    values = {}
    for p in sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp')):
        try:
            c = float(p.read_text())/1000
            if math.isfinite(c):
                values[p.parent.name]=c
        except (OSError,ValueError):
            continue
    return values


def run(stream, app, mode, name, out):
    app.reset()
    start = time.perf_counter()
    cpu = time.process_time()
    calls, selected, readings = [], [], []
    resets = faults = count = 0
    pending = request_time = None
    paced = mode == 'paced'
    for block in stream:
        t = block['t']
        due = start + t
        if paced:
            time.sleep(max(0., due-time.perf_counter()))
        count += 1
        if 'fault' in block:
            app.reset()
            pending = None
            resets += 1
            continue
        if app.counter%50 == 19:
            request_time = t
        t0 = time.perf_counter()
        event = app.push(t,block['g'],block['rms'])
        end = time.perf_counter()
        if event['state']=='reset':
            pending = None
            resets += 1
            continue
        if pending and app.counter == pending[0]:
            pending[1]['measured'] = block['rms']
            pending = None
        if event['state'] in ('selected','wait'):
            ms = (end-t0)*1000
            ready = (end-due)*1000 if paced else ms
            calls.append((ms,ready))
            faults += int(event['fallback'])
            if event['state']=='selected':
                record = dict(block=count-1, slot=event['slot'], decision=event['decision'],
                              delay=t-request_time, ms=ms, ready_ms=ready,
                              reference=event.get('reference'), measured=None)
                selected.append(record)
                if not event['fallback']:
                    pending = app.counter+2, record
                if mode=='live':
                    print(json.dumps(dict(t=t, state=event['state'], **record)), flush=True)
        if count%100 == 1:
            readings.append(dict(block=count-1, celsius=thermals()))
    elapsed = time.perf_counter()-start
    proc = time.process_time()-cpu
    if not selected:
        raise ValueError('no completed selection')
    a = np.asarray(calls)
    valid = [r for r in selected if r['measured'] is not None]
    summary = dict(source=name, mode=mode, blocks=count, seconds=elapsed, process_s=proc,
                   cpu_core_pct=100*proc/elapsed, resets=resets, faults=faults, calls=len(a),
                   decisions=len(selected), labelled=len(valid),
                   recommended=sum(r['decision']=='oner' for r in valid),
                   wrong=sum(r['decision']=='oner' and r['measured']>BUDGET for r in valid),
                   compute_ms_p50_p95_max=np.percentile(a[:,0],[50,95,100]).tolist(),
                   compute_overruns=int((a[:,0]>=100).sum()),
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/
                   (1024**2 if sys.platform=='darwin' else 1024), samples=readings)
    if paced:
        summary.update(ready_ms_p50_p95_max=np.percentile(a[:,1],[50,95,100]).tolist(),
                       ready_overruns=int((a[:,1]>=100).sum()))
    write(out/(name+'.json'),dict(summary=summary, decisions=selected))
    print(name,mode,count,len(a),len(valid),resets,faults,flush=True)
    return summary, selected


def verify(file, check, rows, stats):
    with check.open() as inp:
        expected = [r for r in csv.DictReader(inp) if r['group']=='new' and r['key']==file.stem]
    if stats['resets'] or stats['faults'] or len(expected)!=len(rows):
        raise ValueError('stream or expected requests incomplete')
    for old, new in zip(expected, rows):
        if (int(old['ix'])+int(old['slot'])!=new['block'] or int(old['slot'])!=new['slot']
                or new['reference']!=old['reference'] or new['decision']!=old['decision']
                or float(old['measured'])!=new['measured']):
            raise ValueError((file.stem,old['ix'],'stream differs'))


def main():
    p=argparse.ArgumentParser()
    choice=p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--replay', action='store_true')
    choice.add_argument('--paced', action='store_true')
    choice.add_argument('--live',type=int,metavar='SECONDS')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--check',type=Path)
    args=p.parse_args()
    if args.live is not None and (not 15<=args.live<=3600 or args.check):
        p.error('live duration 15..3600, no reference CSV')
    args.out.mkdir(parents=True,exist_ok=False)
    app=Planner(Birlesik(),Network())
    if args.live is not None:
        run(sensor(args.live),app,'live','ICM-20948',args.out)
        return
    files=sorted((ROOT/'data/akis').glob('*.npz'))
    if len(files)!=2:
        raise ValueError('expected both contiguous recordings')
    for path in files:
        stats,rows=run(recorded(path),app,'paced' if args.paced else 'replay',path.stem,args.out)
        if args.check:
            verify(path,args.check,rows,stats)


if __name__=='__main__':
    main()
