"""Paced recorded-IMU run. Real monotonic deadlines, never substitutes for physical IMU."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import platform
import resource
import sys
import time
import numpy as np
from src.upgrade21 import Delivery
from .continuous110 import continuous


def system_cpu():
    p=Path('/proc/stat')
    if not p.is_file():
        return None
    v=list(map(int,p.read_text().splitlines()[0].split()[1:9]))
    return sum(v), v[3]+v[4]


def percent(old,new):
    if old is None or new is None or new[0]<=old[0]:return None
    return round(min(100.,max(0.,100.*(1-(new[1]-old[1])/(new[0]-old[0])))),3)


def memory():
    p=Path('/proc/self/status')
    if p.is_file():
        for s in p.read_text().splitlines():
            if s.startswith("VmRSS:"):return round(int(s.split()[1])/1024.,3)
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/
                 (1048576 if sys.platform=="darwin" else 1024),3)


def heat():
    values=[]
    for p in Path('/sys/class/thermal').glob('thermal_zone*/temp'):
        try:
            v=float(p.read_text())/1000
            if -40.<=v<=160.: values.append(v)
        except (ValueError, OSError):pass
    return max(values,default=None)


def summaries(values):
    if not values:return None
    return dict(zip(['min','p50','p95','p99','max'],np.percentile(values,[0,50,95,99,100]).tolist()))


def main(out,seconds,board,telemetry=False):
    if not 15<=seconds<=10800:raise ValueError("duration")
    if board and not (sys.platform=="linux" and platform.machine() in ('arm64','aarch64')
                       and Path('/proc/device-tree/model').exists()):
        raise RuntimeError("O1 reporting requires Linux ARM board")
    if telemetry and not board:raise ValueError("no local O1 telemetry")
    out.mkdir(parents=True,exist_ok=False)
    app=Delivery(cautious=True)
    sources=list(continuous())
    counts=Counter()
    timing=[]
    elapsed=[]
    resources=[]
    old=system_cpu()
    stamp=time.monotonic_ns
    begin=last=stamp()
    process=time.process_time()
    stop=begin+int(seconds*1.e9)
    next_report=begin+1_000_000_000
    with (out/'resources.jsonl').open('x',buffering=1) as stream,(out/'events.csv').open('x',newline='',buffering=1) as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('pass key index source_s state yes sent late_ms cpu_path_ms end_to_decision_ms request_to_decision_ms'.split())
        while stamp()<stop:
            for key,ix,t,x in sources:
                if stamp()>=stop:break
                app.change_vessel()
                counts['segments']+=1
                start=stamp()
                request=set(map(int,ix))
                for j,ts in enumerate(t[9::10]):
                    target=start+int(ts-t[0])
                    if target>stop:
                        time.sleep(max(0.,(stop-stamp())*1.e-9))
                        break
                    wait=target-stamp()
                    if wait>0:time.sleep(wait*1.e-9)
                    now=stamp()
                    row=app.push_imu(j,target,x[j*10:j*10+10],j in request)
                    state=row['state']
                    yes=state=='selected' and row['decision']=='oner'
                    sent=bool(yes and app.take(row))
                    end=stamp()
                    counts['blocks']+=1
                    counts['requests']+=int(j in request)
                    counts['accepted']+=int(row.get('incoming')=='accepted')
                    counts['settled']+=int(bool(row.get('settled')))
                    counts['offered']+=int(yes)
                    counts['handed']+=int(sent)
                    counts[state]+=1
                    if state in ('selected','aborted','reset'):
                        cost=(end-target)*1.e-6
                        duration=(end-row.get('request_end_ns',target))*1.e-6
                        if state!='reset':
                            timing.append(cost)
                            elapsed.append(duration)
                        w.writerow([counts['segments'],key,j,round((target-begin)*1.e-9,6),
                                   state,int(yes),int(sent),(now-target)*1.e-6,(end-now)*1.e-6,cost,duration])
                    if end>=next_report or target+100_000_000>stop:
                        cpu=system_cpu()
                        new=time.process_time()
                        record=dict(source='O1-21' if board else 'local',t=round((end-begin)*1.e-9,3),
                                    cpu=percent(old,cpu),rss=memory(),temp=heat(),
                                    process_cpu=round(100.*(new-process)/((end-last)*1.e-9),4))
                        resources.append(record)
                        line=json.dumps(record,allow_nan=False)
                        print(line,file=stream)
                        if telemetry:print(line,flush=True)
                        next_report=end+1_000_000_000
                        old=cpu
                        process=new
                        last=end
            counts['passes_started']+=1
    result=dict(mode='recorded_paced_imu',machine=platform.machine(),platform=sys.platform,
                seconds=(stamp()-begin)*1.e-9, cputime_scope='process / one core',
                memory='peak RSS MiB' if sys.platform=='darwin' else 'RSS MiB',
                status={k:counts[k] for k in ('segments','blocks','requests','accepted','settled',
                        'offered','handed','selected','aborted','reset')},
                elapsed_ms=summaries(elapsed),from_block_ms=summaries(timing),
                stats={k:summaries([r[k] for r in resources if r[k] is not None])
                       for k in ('cpu','rss','temp','process_cpu')})
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result,file=sys.stderr)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seconds',type=int,default=1800)
    p.add_argument('--board',action='store_true')
    p.add_argument('--telemetry',action='store_true')
    a=p.parse_args()
    main(a.out,a.seconds,a.board,a.telemetry)
