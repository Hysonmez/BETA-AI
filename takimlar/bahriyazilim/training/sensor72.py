"""1 Hz canlı HDC2010 ölçümlerini tam hassasiyetle kaydet veya çevrimdışı yeniden oynat."""
import argparse
from pathlib import Path
import json
import time
from oturum72 import Climate, evaluate
from iklim7.iklim import sensor


def measure(output, seconds):
    read = sensor()
    model = Climate()
    start = time.monotonic()
    with output.open('x', buffering=1) as f:
        for i in range(seconds):
            time.sleep(max(0.,start+i-time.monotonic()))
            t = time.monotonic()-start
            sample = read()
            result = model.add(sample, 'hdc')
            print(json.dumps(dict(t=t, sample=sample, air=result),allow_nan=False),file=f)


def check(file):
    data = [json.loads(x) for x in file.read_text().splitlines()]
    if len(data)<40 or any(not .5<=b['t']-a['t']<=1.5 for a,b in zip(data,data[1:])):
        raise ValueError('Örnekleme yetersiz veya kesintili')
    model = Climate()
    rows = [model.add(row['sample'],'archive') for row in data]
    reference = [r['air'] for r in data]
    delta = max(abs(x-y) for a,b in zip(rows[9:],reference[9:]) for x,y in zip(a['pred72'],b['pred72']))
    if delta > .001 or any(a['warning'] != b['warning'] for a,b in zip(rows,reference)):
        raise ValueError('Tahminler veya ön uyarılar kayıttan farklı')
    return dict(maks_fark=delta, kart=evaluate(reference), tekrar=evaluate(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--kaydet',type=Path)
    g.add_argument('--tekrar',type=Path)
    args=p.parse_args()
    if args.kaydet:
        measure(args.kaydet,180)
    print(json.dumps(check(args.tekrar or args.kaydet),indent=2))
