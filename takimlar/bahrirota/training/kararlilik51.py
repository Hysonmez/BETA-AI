"""Sustained five-Hz replay. Clock: monotonic. Timings exclude recording load."""
from pathlib import Path
import time,sys,os,json,hashlib,csv,resource
import numpy as np
from saha_v5 import CNN,load_stream,Surface,SurfaceTracker,PatternStart

def read_temp():
    return [int(f.read_text().strip())/1000.0 for f in sensors]

def rss():
    with open('/proc/self/status') as f:
        return int(next(l for l in f if l.startswith('VmRSS:')).split()[1])/1024

def summary(v):
    return dict(min=float(min(v)),median=float(np.median(v)),mean=float(np.mean(v)),p95=float(np.percentile(v,95)),max=float(max(v)))

motor=sys.argv[1]
seconds=int(sys.argv[2])
folder=Path(sys.argv[3])
folder.mkdir()
sensors=sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp'))
clips={k:load_stream(Path('gercek',k+'.npz')) for k in ('b1','a1','a2','a3')}
net=CNN(motor)
readings=[];lat=[];lags=[];repeats={};traces={};late=0;worst=0;rounds=0;num=0;ok=True
stats=folder/'health.csv'
with stats.open('w',newline='') as fp:
    writer=csv.writer(fp)
    writer.writerow(['seconds','frames','infer','cpu_pct','rss_mib','errors','late200','maxlag_ms']+[p.parent.name for p in sensors])
    print('START',motor,seconds,time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),flush=True)
    start=time.monotonic();prev=start;cpu=time.process_time()
    def sample():
        global cpu,prev
        now=time.monotonic();cur=time.process_time()
        x=[round(now-start,3),num,net.calls,round(100*(cur-cpu)/max(.01,now-prev),3),round(rss(),3),int(not ok),late,round(worst,3)]+read_temp()
        prev=now;cpu=cur;writer.writerow(x);fp.flush();readings.append(x)
    sample()
    while num<seconds*5:
        for a,(frames,t,span,limit) in clips.items():
            tr=SurfaceTracker(limit);ref=PatternStart() if a.startswith('b') else Surface()
            series=[];complete=True
            for im,stamp in zip(frames,t):
                if num>=seconds*5:
                    complete=False;break
                goal=start+num/5
                wait=goal-time.monotonic()
                if wait>0:time.sleep(wait)
                t0=time.monotonic()
                if not ref.ready:
                    ref.add(im,float(stamp))
                else:
                    v=tr.update(float(stamp),*ref.measure(net,im,span,float(stamp)))
                    series.append([v[k] for k in ('t','cm','state','eta')])
                    lat.append((time.monotonic()-t0)*1e3)
                lag=(time.monotonic()-goal)*1e3
                lags.append(lag)
                worst=max(worst,lag);late+=int(lag>200)
                num+=1
                if num%50==0:sample()
            if complete:
                hexd=hashlib.sha256(json.dumps(series,separators=(',',':')).encode()).hexdigest()
                if a in traces and hexd!=traces[a]:ok=False
                traces[a]=hexd
                repeats[a]=repeats.get(a,0)+1
            if num>=seconds*5:break
    time.sleep(max(0,start+seconds-time.monotonic()))
    sample()
data=np.asarray(readings)
res=dict(motor=motor,sure=round(time.monotonic()-start,3),kare=num,cagri=net.calls,gec=late,zaman_ms=summary(lat),plan_ms=summary(lags),
         sicaklik=[dict(name=(p.parent/'type').read_text().strip(),bas=data[0,8+i],son=data[-1,8+i],maks=data[:,8+i].max()) for i,p in enumerate(sensors)],
         rss_mib=summary(data[:,4]),rss_bas=data[0,4],rss_son=data[-1,4],cpu_tek_cekirdek_pct=summary(data[1:-1,3]),tam_tekrar=repeats,karar_izi=traces,tutarli=ok)
assert net.calls==len(lat)
(folder/'sonuc.json').write_text(json.dumps(res,indent=2))
print('END',num,net.calls,ok,late,flush=True)
