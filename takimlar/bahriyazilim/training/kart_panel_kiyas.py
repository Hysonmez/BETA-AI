from pathlib import Path
import json,sys,time,os,resource,hashlib
import numpy as np
root=Path.cwd()
team=root/sys.argv[1]/'takimlar/bahriyazilim'
sys.path[:0]=[str(team/'src'),str(team/'training')]
from cift_kiyas import PairNet,Surface,load_stream
from cift_takip import PairTracker
import onnxruntime as ort
import platform
mode=sys.argv[2]
out=root/sys.argv[3]
out.mkdir(exist_ok=True)
def temp():
 return {p.parent.name:float(p.read_text())/1000 for p in Path('/sys/class/thermal').glob('thermal_zone*/temp')}
class Meter(PairNet):
 def infer(self,x):
  z=super().infer(x)
  self.logit=z.copy()
  return z
net=Meter(mode)
clips=[load_stream(p) for p in sorted((root/'clips').glob('v?.npz'))]
def cycle():
 for idx,(x,t,span,limit) in enumerate(clips):
  ref=Surface()
  tr=PairTracker(limit)
  for im,stamp in zip(x,t):
   now=float(stamp)
   if not ref.ready:
    ref.add(im,now); continue
   start=time.perf_counter()
   obs=ref.measure(net,im,span,now)
   r=tr.observe(now,obs,im,span,ref.info)
   elapsed=(time.perf_counter()-start)*1000
   yield idx+1,r,net.ms,elapsed,net.logit
stats=dict(device=platform.node(),version=ort.__version__,provider=net.net.get_providers(),model_sha256=hashlib.sha256(net.path.read_bytes()).hexdigest(),start=temp(),mode=mode,rounds=[])
start=time.monotonic()
cpu=time.process_time()
n=int(sys.argv[4])
for k in range(n):
 logits=[]; times=[]; rows=[]
 for idx,r,m,e,z in cycle():
  times.append([m,e])
  if not k:
   logits.append(z.reshape(192,10))
   rows.append([idx,r['t'],r['cm'],r['state'],r['eta'],r.get('destek_cm')])
 if not k:
  np.save(out/(mode+'.npy'),np.stack(logits))
  (out/(mode+'-rows.json')).write_text(json.dumps(rows,allow_nan=False))
 assert len(times)==849
 stats['rounds'].append(dict(temperature=temp(),median=np.median(times[10:],0).tolist(),p95=np.percentile(times[10:],95,0).tolist(),calls=net.calls,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 stats.update(wall=time.monotonic()-start,cpu=time.process_time()-cpu)
 (out/(mode+'.json')).write_text(json.dumps(stats,indent=2))
 print(mode,k,stats['rounds'][-1],flush=True)
