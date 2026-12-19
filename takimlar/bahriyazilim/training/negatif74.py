"""Accelerated replay of the 30-minute input with the same tracker per arm."""
import hashlib
import json
from pathlib import Path
import argparse
from cift74 import Output, ARMS
from deney74 import PairNet, Pathway, Tank, negative, line


def replay(out):
    model=PairNet('cpu')
    cache=[]
    paths={key:Pathway(Output(model,key,cache,74292)) for key in ARMS}
    scene=Tank(74292)
    for i in range(10):
        frame=scene.frame(i/5,None,'plain')
        for path in paths.values():
            path.push(i/5,frame)
    if not all(p.ref.ready for p in paths.values()):
        raise ValueError('Dry start')
    digest=hashlib.sha256()
    out.mkdir(exist_ok=False)
    with (out/'replay.jsonl').open('x') as f:
        for i in range(9000):
            t=i/5
            level,kind=negative(t)
            frame=scene.frame(t+2,level,kind)
            digest.update(frame.tobytes())
            values=[p.push(t+2,frame) for p in paths.values()]
            line(f,[i,*values])
    if model.calls!=9000:
        raise ValueError('Incomplete')
    line_path=out/'replay.json'
    line_path.write_text(json.dumps(dict(arms=ARMS,images_sha256=digest.hexdigest(),frames=model.calls),
                                    indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    replay(p.parse_args().out)
