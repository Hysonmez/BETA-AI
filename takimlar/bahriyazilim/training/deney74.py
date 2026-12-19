"""Prospective validation of the frozen V7.3 pair path. No training imports."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from cift import PairNet
from cift_takip import PairTracker
from serit import BandSurface
from pompa import Pump

Y, X = np.ogrid[:192, :160]
Y = Y.astype('float32')
X = X.astype('float32')
LIMIT = 12.
SPAN = 15.


class Tank:
    """Dry printed grid, time-varying refraction, two side lights, sensor noise."""
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.phase = self.rng.uniform(0, 6.28)
        self.spacing = int(self.rng.integers(6, 11))
        k = self.spacing
        p = np.square((X + self.phase) % k - k/2) + np.square(Y % k - k/2)
        grid = (p < (.30*k)**2).astype('float32')
        self.dry = 193 + 11*np.sin(X/34+self.phase) + .06*Y - grid*self.rng.uniform(56, 104)
        self.dry[14:18] -= 36
        self.dry[21:23] += 24
        self.glint = np.exp(-.5*((X-117)/3)**2)*14
        self.bias = np.array([7, 3, -2], dtype='float32')

    def frame(self, t, cm, kind):
        ph = t*1.7+self.phase
        lum = self.dry.copy()
        if cm is not None:
            wave = (2.4 if kind=='wave' else .55)*np.sin(.075*X+ph)
            dy = Y - ((1-cm/SPAN)*192 + wave)
            ix = (np.arange(160) + np.rint(2*np.sin(Y/31+ph)).astype(int)).clip(0,159)
            iy = (np.arange(192)[:,None] - 6 + np.rint(2*np.cos(X/18+ph)).astype(int)).clip(0,191)
            sub = 181 + .24*(self.dry[iy,ix]-176)
            lum = np.where(dy>=0,sub,lum)
            lum += 38*np.exp(-.5*((dy-.65)/1.16)**2)
        lum += self.glint + 5*math.sin(ph*.07)
        if kind=='glare':
            lum += 39*np.exp(-.5*((X-80-55*math.sin(.17*ph))/10)**2)
            lum += 18*np.exp(-.5*((Y-64-29*math.cos(.08*ph))/3.4)**2)
        if kind=='shade':
            lum -= 57*np.clip((X+Y*.62-123-52*math.sin(.22*ph))/22,0,1)
        if kind=='dim':
            lum *= .53
        lum += self.rng.standard_normal(lum.shape,dtype=np.float32)*1.4
        return np.clip(lum[:,:,None]+self.bias,0,255).astype(np.uint8)


def negative(t):
    if t<300:
        return None,'shade'
    if t<600:
        return min(4.6,1.7+(t-300)*.06),'plain'
    if t<900:
        return 4.6+.25*math.sin(t*1.3),'wave'
    if t<1200:
        return 4.6,'glare'
    if t<1500:
        return min(11.55,4.6+(t-1200)*.25),'plain'
    return max(2.2,11.55-(t-1500)*.045),'dim'


class Pathway:
    def __init__(self, net):
        self.ref = BandSurface()
        self.track = PairTracker(LIMIT)
        self.track.forecast_cycles = False
        self.net = net
        self.pump = Pump()

    def push(self, t, frame):
        if not self.ref.ready:
            self.ref.add(frame,t)
            return None
        obs = self.ref.measure(self.net,frame,SPAN,t)
        r = self.track.observe(t,obs,frame,SPAN,self.ref.info)
        command = self.pump.update(r,LIMIT)
        return [r['cm'],r['state'],command['durum']=='çalışıyor']


def line(f, obj):
    f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')


def watch(folder, engine, seconds, live):
    from ida import Climate
    from iklim7.iklim import sensor
    net = PairNet(engine)
    read = sensor() if live else None
    air = Climate() if live else None
    scene = Tank(74292)
    pipe = Pathway(net)
    for i in range(10):
        pipe.push(i/5,scene.frame(i/5,None,'plain'))
    if not pipe.ref.ready:
        raise ValueError('Dry calibration failed')
    folder.mkdir(exist_ok=False)
    clock = time.monotonic
    digest = hashlib.sha256()
    with (folder/'water.jsonl').open('x',buffering=1) as fw, (folder/'air.jsonl').open('x',buffering=1) as fa:
        start = clock()
        for i in range(seconds*5):
            t = i/5
            if live:
                time.sleep(max(0,start+t-clock()))
            begin = clock()
            if live and i%5==0:
                try:
                    sample = read()
                    row = air.add(sample,'hdc')
                    line(fa,dict(t=begin-start,sample=sample,air=row))
                except (ValueError,RuntimeError,OSError):
                    line(fa,dict(t=begin-start,sample=None,air=None))
                    air = Climate(air.tracker.cnn)
            level,kind = negative(t)
            frame = scene.frame(t+2,level,kind)
            digest.update(frame.tobytes())
            before = clock()
            cm,state,pump = pipe.push(t+2,frame)
            end = clock()
            line(fw,[i,round(begin-start,6),None if level is None else round(level,5),cm,state,pump,
                     round((end-before)*1000,3),round((end-start-t)*1000,3) if live else None])
            if i%1500==0:
                print('Frames',i+1,flush=True)
        if live:
            time.sleep(max(0,start+seconds-clock()))
        elapsed=clock()-start
    if net.calls!=seconds*5:
        raise ValueError('Network call count')
    report=dict(engine=net.mode,live_hdc=live,elapsed=elapsed,seconds=seconds,
                frames=net.calls,images_sha256=digest.hexdigest(),cnn_air=air.tracker.cnn.sayac if air else 0)
    (folder/'watch.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--engine',choices=('cpu','tidl8'),default='cpu')
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--live',action='store_true')
    p.add_argument('--seconds',type=int,default=1800)
    a=p.parse_args()
    watch(a.folder,a.engine,a.seconds,a.live)
