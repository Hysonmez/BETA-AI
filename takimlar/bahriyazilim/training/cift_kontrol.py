"""Sensitivity checks on one recording and synthetic dry/wet inputs."""
import json
import sys
import argparse
from pathlib import Path
from statistics import median
import numpy as np
from cift_kiyas import ROOT, PairNet, predict, metrics, load
from cift_egit import samples


class Replay(PairNet):
    """Cache actual current/past outputs. Verify that preprocessing is causal."""
    def __init__(self, source, seed, cache):
        self.source = source
        self.rng = np.random.default_rng(seed)
        self.cache = cache
        self.calls = 0

    def infer(self, x):
        i=self.calls
        if i==len(self.cache):
            self.cache.append((x.copy(),self.source.infer(x)))
        if not np.array_equal(self.cache[i][0],x):
            raise ValueError('Girdi sırası değişti')
        self.calls+=1
        return self.cache[int(self.rng.integers(self.calls))][1]


def trials():
    net=PairNet('cpu')
    folder=ROOT/'test-seti/gercek'
    clip=load(folder/'a3k.npz')
    labels=json.loads((folder/'cetvel.json').read_text())
    cache=[]
    rows=[]
    for seed in range(20):
        model=Replay(net,seed,cache)
        trace=predict(clip,model,'hizli')
        m=metrics(trace,labels,clip[2])
        rows.append(dict(tohum=seed,mae=m['mae_cm'],isabet=m['isabet_05cm'],
                         esik=m['ilk_esik_sn'],okuma=m['okuma'],uyari=m['ilk_on_uyari_sn']))
    raw=dict(su=0, isabet=0, kuru=0, kuru_aday=0)
    for x,y in samples(300,49178):
        z=net.infer(x[None]).reshape(192,10)
        support=(1/(1+np.exp(-z.clip(-24,24)))).mean(1)
        hit=support.max()>.5
        if y.max():
            raw['su']+=1
            raw['isabet']+=int(hit and abs(support.argmax()-np.median(y[0].argmax(0)))<=6)
        else:
            raw['kuru']+=1
            raw['kuru_aday']+=int(hit)
    return dict(yapay_ham=raw,karisik=rows,
                medyan_mae=median(r['mae'] for r in rows),
                medyan_esik=median(r['esik'] for r in rows if r['esik'] is not None))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    res=trials()
    with args.out.open('x') as output:
        json.dump(res,output,indent=2,allow_nan=False)
        output.write('\n')
    print(res['yapay_ham'], res['medyan_mae'],res['medyan_esik'])
