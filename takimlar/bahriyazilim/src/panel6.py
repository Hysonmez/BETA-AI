"""Stream-local diagnostics, deliberately outside the alarm path."""
from pathlib import Path
import os,time
import numpy as np
from dalga import Motion,profile
from pompa import Pump
from ongoru import forecast


class Diagnostics:
    def __init__(self):
        self.pump=Pump()
        self.motion=Motion()
        self.last=time.monotonic()
        self.cpu=time.process_time()
        self.frames=0
        self.resources={}

    def update(self,r,tracker,span,limit,image,paired):
        r['pompa']=self.pump.update(r,limit)
        if not paired and r['cm'] is not None:
            p=profile(image,span,r['cm'])
            r['profil']=p
            r['hareket']=self.motion.update(r['t'],p)
            if r['state'] in ('rising','near') and r['eta'] is not None and not tracker.conditional:
                r['ongoru']=forecast(tracker.q,r['t'],limit)
        self.frames+=1
        now=time.monotonic()
        elapsed=now-self.last
        if elapsed>=1:
            cpu=time.process_time()
            self.resources=dict(fps=round(self.frames/elapsed,2),
                                cpu=round(100*(cpu-self.cpu)/elapsed,1))
            self.cpu,self.last,self.frames=cpu,now,0
            try:
                pages=int(Path('/proc/self/statm').read_text().split()[1])
                self.resources['ram']=round(pages*os.sysconf('SC_PAGE_SIZE')/1048576,1)
                temps=[int(p.read_text())/1000 for p in Path('/sys/class/thermal').glob('thermal_zone*/temp')]
                if temps:self.resources['sicaklik']=round(max(temps),1)
            except (ValueError,OSError,IndexError):
                pass
        r['sistem']=self.resources


def explain(z, logits, row):
    """Show the ten post-mask votes and the suppressed positive peaks."""
    raw=z.reshape(192,10)
    center=int(round(row)) if row is not None else int(logits[6:186].max(axis=1).argmax()+6)
    window=slice(max(0,center-3),min(192,center+4))
    best=logits[window].max(0)
    return dict(oylar=[round(float(v),3) for v in 1/(1+np.exp(-best.clip(-24,24)))],
                maske=[bool(v) for v in ((raw[window].max(0)>.6)&(best<=.6))])
