"""Optional, private development clips. Export aggregate counters only."""
import argparse
import json
from pathlib import Path
from cift74 import ARMS, Output, PairNet
from cift_kiyas import predict, load_stream
from puan74 import episodes


def compare(clip, start, net):
    cache=[]
    result={}
    for mode in ARMS:
        proxy=Output(net,mode,cache,11701)
        trace=predict(clip,proxy,start)
        near=episodes([r['durum']=='near' for r in trace])
        limits=episodes([r['durum']=='limit' for r in trace])
        result[mode]=dict(total=len(trace),read=sum(r['cm'] is not None for r in trace),
                          near=len(near),limits=len(limits),
                          first_limit=trace[limits[0]]['t'] if limits else None)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('clips',type=Path,nargs='+')
    p.add_argument('--start',choices=('bos','kismi'),required=True)
    a=p.parse_args()
    net=PairNet('cpu')
    print(json.dumps([compare(load_stream(path),a.start,net) for path in a.clips],indent=2))
