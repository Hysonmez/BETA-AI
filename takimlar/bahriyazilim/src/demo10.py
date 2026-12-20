"""One uninterrupted device feed, with a separate causal replay on the same CPU."""
import argparse,json,socket,time,fcntl,os
import numpy as np
from .evaluate10 import ROOT,segment,UNSEEN
from .mission10 import Planner
from .predict09 import Candidate
from .live10 import blocks,read,Icm20948,rss,thermal

class Replay:
    def __init__(self,model):
        self.app=Planner(model)
        self.ix,self.t,self.g,self.y,*_=segment(ROOT/'test-seti',UNSEEN[0])
        self.first=self.chosen=self.observed=0.
        self.done=self.n=0
    def step(self):
        i,k=divmod(self.n,50)
        self.n+=1
        if k==0:
            self.values=[]
            self.choice=self.forecast=self.threshold=None
            self.rotation=np.zeros(3)
        if k<29:
            self.rotation+=self.g[i,k]*.1
            if k>=19:
                h=self.g[i,k-19:k+1]
                s=np.sqrt(.04+np.mean(np.sum(h*h,axis=-1)))
                if self.threshold is None and (np.linalg.norm(h[-1])<=.75*s or k==28):
                    self.threshold=k-19
                if self.choice is None:
                    a=self.app.evaluate(h,k-19)
                    if a['fallback']:raise RuntimeError('model fault')
                    if k==19:self.forecast=a['forecast']
                    if a['state']=='selected':self.choice=a
        if 21<=k<=30:
            self.values.append(float(self.y[i,k-21]))
            if self.choice and k==self.choice['slot']+21:
                self.app.cal.observe(self.choice['estimate'],self.values[-1])
            if k==30:
                self.done+=1
                self.first+=self.values[0]
                self.chosen+=self.values[self.choice['slot']]
                self.observed+=self.values[self.threshold]
        return dict(index=i,step=k,choice=self.choice,values=self.values.copy(),forecast=self.forecast,
             rotation=self.rotation.tolist(),done=self.done,avg0=self.first/self.done if self.done else None,
             avg1=self.chosen/self.done if self.done else None,rule=self.observed/self.done if self.done else None)

def stream(samples,model,preview=False):
    live=Planner(model)
    sea=Replay(model)
    start=time.monotonic()
    cpu=time.process_time()
    times=[]
    last=None
    for seq,v in enumerate(samples,1):
        if 'fault' in v:raise RuntimeError(v['fault'])
        t=v['t']
        if last is not None and not .04<=t-last<=.16:raise RuntimeError('timing')
        last=t
        start_event=time.perf_counter()
        event=live.push(t,v['g'],v['rms'])
        if event['state']=='reset' or event.get('fallback'):raise RuntimeError('unavailable')
        if event['state'] in ('selected','wait'):
            times.append(1000*(time.perf_counter()-start_event))
        if seq%10==1:
            info={} if preview else dict(ram=rss(),temp=max(thermal().values(),default=None),
                  cpu=100*(time.process_time()-cpu)/max(.1,time.monotonic()-start))
            info['p95']=float(np.percentile(times,95)) if times else None
        yield dict(seq=seq,board='preview' if preview else socket.gethostname(),t=t,source='preview' if preview else 'ICM-20948',
                   g=v['g'].tolist(),rms=v['rms'],event=event,recorded=sea.step(),health=info)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    m=Candidate()
    if a.preview:
        samples=(dict(t=i*.1,rms=.04,g=np.zeros(3)) for i in range(270))
        print(json.dumps(list(stream(samples,m,True)),allow_nan=False))
    else:
        from periphery import SPI
        path='/dev/spidev0.3'
        with open(path,'rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            spi=SPI(path,0,1000000)
            try:
                with Icm20948(spi).aktif() as imu:
                    for row in stream(blocks(read(imu,78)),m):
                        print(json.dumps(row,separators=(',',':'),allow_nan=False),flush=True)
            finally:spi.close()
