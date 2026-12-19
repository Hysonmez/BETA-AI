"""Fixed-duration local benchmark. No network or writes to system settings."""
import argparse,json,platform,resource,time,hashlib
from pathlib import Path
import numpy as np
from .engine import Engine,ROOT

def thermal():
    out={}
    for file in Path('/sys/class/thermal').glob('thermal_zone*/temp'):
        try: out[file.parent.name]=float(file.read_text())/1000
        except (OSError,ValueError):pass
    return out
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seconds',type=int,required=True)
    p.add_argument('--motor',default='cpu');p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    if not 1<=a.seconds<=3600:raise ValueError('1–3600 sn')
    with np.load(ROOT/'test-seti/pohang.npz') as data:x=data['x']
    engine=Engine(a.motor)
    ref=engine.bench(x)[0];dur=[];jitter=[];snapshots=[]
    start=time.monotonic();c0=time.process_time();maxdiff=0.;miss=0
    for i in range(a.seconds*10):
        due=start+i*.1
        time.sleep(max(0,due-time.monotonic()))
        t=time.monotonic()
        z=engine.one(x[i%len(x)])
        finish=time.monotonic()
        if finish-due>.1:miss+=1
        maxdiff=max(maxdiff,float(abs(z-ref[i%len(x)]).max()))
        dur.append(1e3*(finish-t));jitter.append(1e3*(t-due))
        if i%100==0 or i==a.seconds*10-1:
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            snapshots.append(dict(t=finish-start,temperatures_c=thermal(),
                peak_rss_mib=rss/(1024**2 if platform.system()=='Darwin' else 1024)))
    report=dict(seconds=a.seconds,platform=platform.system()+' '+platform.machine(),engine=a.motor,
          calls=len(dur),deadline_misses=miss,p99_ms=float(np.percentile(dur,99)),max_ms=max(dur),
          max_late_start_ms=max(jitter),process_cpu_one_core_pct=(time.process_time()-c0)*100/(time.monotonic()-start),
          max_deviation_deg=maxdiff,resources=snapshots)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':main()
