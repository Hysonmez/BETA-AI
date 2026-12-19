"""Live 100 Hz ICM readings, causal 10 Hz task scheduler, one request every 5 s."""
import time,sys,json,fcntl,os,platform,argparse,resource
from pathlib import Path
from .predict09 import Candidate as Model,np
from .mission09 import Planner as Online
from .live import read,Guard,Fusion
from .icm import Icm20948
from .soak import thermal

def blocks(samples):
    guard=Guard();cal=[];block=[];fusion=None
    for t,s in samples:
        fault=guard.push(t,s)
        if fault:
            yield dict(t=t,fault=fault)
            guard=Guard();block=[];cal=[];fusion=None
            continue
        if fusion is None:
            cal.append(s)
            if len(cal)==200:
                try:fusion=Fusion(cal,.5)
                except RuntimeError:
                    yield dict(t=t,fault='calibration')
                    cal=[]
            continue
        block.append((s[3:]-fusion.bias)*fusion.rot)
        if len(block)==10:
            a=np.array(block,dtype='f')
            yield dict(t=t,g=a.mean(0),rms=float(np.sqrt(np.mean(np.sum(a*a,axis=1)))))
            block=[]
def rss():
    return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')/1048576
def run(samples,model,out,profile="standard"):
    app=Online(model,profile)
    start=time.monotonic();cpu=time.process_time()
    total=events=errors=miss=exceed=labels=0
    latency=[];snap=[];previous=None;max_gap=0
    pending=None;rates=[]
    with out.open('x') as f:
        for v in blocks(samples):
            t=v['t']
            if 'fault' in v:
                errors+=1;app.reset();pending=None
                print(json.dumps(v),file=f,flush=True)
                continue
            if previous is not None:max_gap=max(max_gap,t-previous)
            previous=t
            t0=time.perf_counter()
            event=app.push(t,v['g'],v['rms'])
            ms=(time.perf_counter()-t0)*1e3
            total+=1;rates.append(v['rms'])
            if event['state']=='reset':
                errors+=1;pending=None
            if event['state'] in ('wait','selected'):
                latency.append(ms)
                miss+=int(ms>100)
            if pending and total>=pending[0]:
                pending[2].append(v['rms'])
                if len(pending[2])==app.profile.blocks:
                    labels+=1
                    actual=float(np.sqrt(np.mean(np.square(pending[2]))))
                    exceed+=int(pending[1]=='oner' and actual>app.profile.budget)
                    pending=None
            if event['state']=='selected':
                events+=1;pending=total+2,event['decision'],[]
            if total%100==1:
                snap.append(dict(t=t,temp=thermal(),rss_mib=rss(),cpu=time.process_time()-cpu))
                print('progress',round(t),events,errors,flush=True)
            print(json.dumps(dict(t=t,rms=v['rms'],g=v['g'].tolist(),ms=ms,**event),allow_nan=False),file=f)
            if total%100==0:f.flush()
    if not latency or not labels:raise RuntimeError('no decisions')
    elapsed=time.monotonic()-start
    return dict(source='ICM-20948',motor=model.motor,board=platform.node(),elapsed=elapsed,blocks=total,
                decisions=events,labels=labels,above_limit=exceed,resets=errors,compute_misses=miss,
                max_gap=max_gap,decision_ms=np.percentile(latency,[50,95,99,100]).tolist(),
                rms_peak=max(rates),cpu_core_pct=(time.process_time()-cpu)*100/elapsed,snapshots=snap)
if __name__=='__main__':
    from periphery import SPI
    p=argparse.ArgumentParser()
    p.add_argument('--seconds',type=int,default=1800)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument("--profile",default="standard")
    a=p.parse_args()
    if not 10<=a.seconds<=3600:raise ValueError('duration')
    m=Model();path='/dev/spidev0.3'
    with open(path,'rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spi=SPI(path,0,1000000)
        try:
            with Icm20948(spi).aktif() as imu:report=run(read(imu,a.seconds),m,a.out,a.profile)
        finally:spi.close()
    a.out.with_suffix('.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
