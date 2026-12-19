"""Live O1 SPI IMU health and inference. Fixed mounting, level start required."""
import argparse,json,time,math,os,signal
from collections import deque
from pathlib import Path
import numpy as np
from .motion import N,features
from .engine import Engine
from .icm import Icm20948

class Guard:
    def __init__(self):
        self.last=None;self.still=0;self.t=None
    def push(self,t,s):
        prev=self.t;self.t=t
        if prev is not None and not 0<t-prev<=.05:return 'zaman'
        if len(s)!=6 or not np.isfinite(s).all():return 'gecersiz'
        if not 5<np.linalg.norm(s[:3])<15 or np.max(abs(np.asarray(s[3:])))>200:return 'aralik'
        self.still=self.still+1 if tuple(s)==self.last else 0
        self.last=tuple(s)
        if self.still>=24:return 'donma'
        return None

class Fusion:
    def __init__(self,cal,max_acc_std=None):
        a=np.asarray(cal)
        if len(a)<100 or np.max(a[:,3:].std(0))>1.0 or np.max(abs(a[:,3:].mean(0)))>5 or abs(np.linalg.norm(a[:,:3].mean(0))-9.80665)>.7 or abs(a[:,2].mean())<9:
            raise RuntimeError('Başlangıçta kart düz ve sabit olmalı')
        # İsteğe bağlı: montaj referansıyla aynı ivme kararlılık ölçütü (src.device.guarded)
        if max_acc_std is not None and np.max(a[:,:3].std(0))>max_acc_std:
            raise RuntimeError('İvme değişken, sabit başlangıç gerekli')
        self.rot=np.array([1,-1,-1]) if a[:,2].mean()>0 else np.ones(3)
        self.bias=a[:,3:].mean(0)
        self.att=self.measured(a[:,:3].mean(0)*self.rot)
    @staticmethod
    def measured(acc):
        x,y,z=acc
        return np.array([math.atan2(-y,-z),math.atan2(x,math.hypot(y,z))])
    def push(self,s,dt):
        acc=s[:3]*self.rot
        g=np.deg2rad((s[3:]-self.bias)*self.rot)
        r,p=self.att
        deriv=np.array([g[0]+math.tan(p)*(math.sin(r)*g[1]+math.cos(r)*g[2]),math.cos(r)*g[1]-math.sin(r)*g[2]])
        alpha=math.exp(-dt/.65)
        self.att=alpha*(self.att+dt*deriv)+(1-alpha)*self.measured(acc)
        return np.r_[np.rad2deg(self.att),g,acc]

def read(imu,duration):
    start=time.monotonic();n=0
    while n<duration*100:
        target=start+n/100
        time.sleep(max(0,target-time.monotonic()))
        sample=imu.olcum()
        now=time.monotonic()
        yield now-start,sample
        n=max(n+1,int((now-start)*100))

def forecast(source,engine,recover=False,fusion_kwargs=None,on_calibrated=None,keep_on_gap=None):
    """recover=False: eski davranış, hareketli kalibrasyonda RuntimeError ile durur.
    recover=True: süreç durmaz; 'kalibrasyon_bekliyor' bildirir ve kayan 200 örneklik
    pencereyle sabit bir an bekler. on_calibrated(cal, fusion) her kalibrasyonda çağrılır.
    keep_on_gap=saniye: bu süreden kısa zaman boşluğunda kalibrasyon ve füzyon korunur,
    yalnız pencere sıfırlanır (seyir halinde yeniden sabit kalibrasyon gerekmez)."""
    guard=Guard();cal=[];fusion=None;window=deque(maxlen=N);block=[];prev=None
    for t,s in source:
        last=guard.t
        fault=guard.push(t,s)
        if fault=='zaman' and keep_on_gap and fusion is not None and last is not None and 0<t-last<=keep_on_gap:
            window.clear();block.clear();prev=t
            yield dict(t=t,state=fault,kept_calibration=True)
            continue
        if fault:
            window.clear();block.clear();cal.clear();fusion=None;prev=None
            yield dict(t=t,state=fault)
            continue
        if fusion is None:
            cal.append(s)
            if len(cal)>=200:
                try:
                    fusion=Fusion(cal,**(fusion_kwargs or {}));prev=t
                except RuntimeError:
                    if not recover:raise
                    del cal[:10]
                    yield dict(t=t,state='kalibrasyon_bekliyor')
                    continue
                if on_calibrated is not None:on_calibrated(np.asarray(cal),fusion)
            continue
        b=fusion.push(s,t-prev);prev=t
        if np.max(abs(b[:2]))>15:
            window.clear();block.clear()
            yield dict(t=t,state='egim_kapsam_disi')
            continue
        block.append((t,b))
        if len(block)<10:continue
        window.append((t,np.mean([v for _,v in block],0)));block=[]
        if len(window)==N:
            span=t-window[0][0]
            if not 2.95<=span<=3.25:
                yield dict(t=t,state='ornekleme');continue
            hist=np.stack([v for _,v in window])
            x=features(hist)
            start=time.perf_counter()
            delta=engine.one(x)
            ms=(time.perf_counter()-start)*1000
            yield dict(t=t,state='ok',span=span,current=hist[-1,:2].tolist(),
                predicted=(hist[-1,:2]+delta).tolist(),ms=ms,change_1s=bool(max(abs(delta[1]))>=1))
def main():
    import fcntl
    from periphery import SPI
    p=argparse.ArgumentParser()
    p.add_argument('--seconds',type=int,default=75)
    p.add_argument('--motor',default='cpu')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    signal.signal(signal.SIGTERM,lambda *_:exit(1))
    e=Engine(args.motor);e.one(np.zeros((8,N),dtype='f'))
    device='/dev/spidev0.3'
    good=bad=0
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with open(device,'rb') as lock,args.out.open('x') as f:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spi=SPI(device,0,1000000)
        try:
            with Icm20948(spi).aktif() as imu:
                for row in forecast(read(imu,args.seconds),e):
                    good+=row['state']=='ok';bad+=row['state']!='ok'
                    text=json.dumps(dict(source='O1 ICM-20948',motor=args.motor,**row),allow_nan=False)
                    print(text,file=f,flush=True);print(text,flush=True)
        finally:spi.close()
    print('Geçerli tahmin:',good,'Atlanan:',bad)
    if not good:raise RuntimeError('Geçerli tahmin yok')
if __name__=='__main__':main()
