"""Matched counterfactuals for the frozen pair network, with no tuning."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from deney74 import ROOT, SPAN, LIMIT, Pathway, Tank, PairNet, line
from saha import load

KINDS=('plain','wave','glare','dim')
ARMS=('net','off','neutral','past')
PAIRS=60
COUNT=100


def scene(pair, crossed):
    """10 dry frames, 60 shared wet frames, 30 either continuing or stopped."""
    if not 0 <= pair < PAIRS:
        raise ValueError('pair')
    seed=931700+pair
    rng=np.random.default_rng(720000+pair)
    start=rng.uniform(3.,5.8)
    hold=rng.uniform(11.,11.65)
    rate=(hold-start)/59
    tank=Tank(seed)
    images, truth=[],[]
    for j in range(COUNT):
        t=j/5
        level=None if j<10 else min(13.65,start+rate*(j-10 if crossed else min(59,j-10)))
        images.append(tank.frame(t,level,KINDS[pair%4]))
        truth.append(level)
    return np.array(images),np.arange(COUNT)/5,truth


class Output(PairNet):
    """Run the CNN once per frame. Cache actual maps for causal control arms."""
    def __init__(self, net, mode, cache, seed):
        self.net=net
        self.arm=mode
        self.cache=cache
        self.calls=0
        self.rng=np.random.default_rng(seed)

    def infer(self, x):
        key=hashlib.sha256(x.tobytes()).digest()
        i=self.calls
        self.calls+=1
        if self.arm=='net':
            z=self.net.infer(x)
            self.cache.append((key,z.copy()))
            return z
        if key!=self.cache[i][0]:
            raise ValueError('Optical inputs differ across arms')
        if self.arm=='past':
            j=int(self.rng.integers(i)) if i else 0
            return self.cache[j][1]
        if self.arm not in ('off','neutral'):
            raise ValueError('Unknown control')
        return np.full_like(self.cache[i][1],-24. if self.arm=='off' else 0.)


def arms(net, images, times, modes, seed):
    if not modes or modes[0]!='net' or len(images)!=len(times):
        raise ValueError('Invalid arms or time base')
    cache=[]
    result={}
    for mode in modes:
        proxy=Output(net,mode,cache,seed)
        pipe=Pathway(proxy)
        trace=[pipe.push(float(t),frame) for t,frame in zip(times,images)]
        if any(r is not None for r in trace[:10]) or any(r is None for r in trace[10:]):
            raise ValueError('Dry start did not use exactly 10 frames')
        if proxy.calls!=len(times)-10:
            raise ValueError('Missing prediction')
        result[mode]=trace[10:]
    return result


def run(out, engine, full):
    net=PairNet(engine)
    out.mkdir(exist_ok=False)
    imgs,ts,span,limit=load(ROOT/'test-seti/gercek/a3k.npz')
    if (span,limit)!=(SPAN,LIMIT):
        raise ValueError('Scale or limit changed')
    results=arms(net,imgs,ts,ARMS,29511)
    with (out/'a3k.json').open('x') as fp:
        line(fp,dict(t=ts[10:].tolist(),arms=results))
    print('A3K',engine,net.calls,flush=True)
    modes=ARMS if full else ('net',)
    with (out/'pairs.jsonl').open('x',buffering=1) as fp:
        for pair in range(PAIRS):
            for crossed in (False,True):
                imgs,times,truth=scene(pair,crossed)
                prefix=hashlib.sha256(imgs[:70].tobytes()).hexdigest()
                output=arms(net,imgs,times,modes,7900+pair)
                line(fp,dict(pair=pair,crossed=crossed,kind=KINDS[pair%4],
                             prefix=prefix,sha256=hashlib.sha256(imgs.tobytes()).hexdigest(),
                             truth=truth[10:],arms=output))
            if (pair+1)%10==0:
                print('Pairs',pair+1,flush=True)
    if net.calls!=349+PAIRS*2*(COUNT-10):
        raise ValueError('Network call count')
    report=dict(engine=net.mode,calls=net.calls,pairs=PAIRS,modes=modes)
    (out/'run.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--engine',choices=('tidl8','cpu'),default='cpu')
    p.add_argument('--full',action='store_true',help='Include all synthetic control arms')
    a=p.parse_args()
    run(a.out,a.engine,a.full)
