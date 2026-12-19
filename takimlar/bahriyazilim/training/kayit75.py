"""Paired, live 1 Hz HDC2010 capture. Each prediction precedes its target."""
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ida import Climate75, sensor


def collect(path, seconds=600):
    read = sensor()
    state = Climate75()
    prev = None
    with path.open('x',buffering=1) as f:
        start = time.monotonic()
        for i in range(seconds):
            time.sleep(max(0.,start+i-time.monotonic()))
            now = time.monotonic()-start
            if prev is not None and not .5<=now-prev<=1.5:
                raise RuntimeError('Interrupted sampling')
            prev = now
            x = read()
            a = state.add(x,'hdc')
            print(json.dumps(dict(t=now,sample=x,air=a),allow_nan=False),file=f)


if __name__=='__main__':
    collect(Path(sys.argv[1]))
