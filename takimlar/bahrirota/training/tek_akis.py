"""Record causal telemetry at clip rate, without exporting frames or audio."""
import argparse,json,time
from pathlib import Path
from saha_v5 import load_stream,PatternStart,SurfaceTracker,CNN
p=argparse.ArgumentParser()
p.add_argument('clip',type=Path)
p.add_argument('out',type=Path)
p.add_argument('--akis',action='store_true',help='Aynı ölçümü anlık olarak standart çıktıya da yaz')
p.add_argument('--motor',choices=['cpu','tidl8'],default='cpu')
args=p.parse_args()
frames,ts,h,limit=load_stream(args.clip)
net=CNN(args.motor)
ref=PatternStart()
tr=SurfaceTracker(limit)
with args.out.open('x') as f:
    start=time.monotonic()
    for im,stamp in zip(frames,ts):
        t=float(stamp)
        goal=start+t
        time.sleep(max(0,goal-time.monotonic()))
        t0=time.monotonic()
        if not ref.ready:
            ref.add(im,t)
            v=dict(t=t,state='cal',cm=None,eta=None)
        else:
            v=tr.update(t,*ref.measure(net,im,h,t))
        end=time.monotonic()
        v.update(ms=round((end-t0)*1000,3),lag_ms=round((end-goal)*1000,3),
                 motor=net.mode,calls=net.calls,utc=time.time(),source_t=t,limit=limit)
        line=json.dumps(v,allow_nan=False)
        print(line,file=f,flush=True)
        if args.akis:
            print(line,flush=True)
print('completed',len(ts),net.calls,round(time.monotonic()-start,3))
