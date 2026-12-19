"""Build challenge-01 regression windows, with each target in a separate labels file."""
import csv, sys, argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from predict import KEYS, HISTORY, load_rows, load_bundle, pairs, hottest


def positions(n):
    """Choose by chronology only, never by temperature, prediction or error."""
    return range(n) if n<=500 else [i*(n-1)//499 for i in range(500)]


def package(source,model,dest):
    data=load_rows(source)
    m=load_bundle(model)
    if m['stage']=='validation_locked':
        if data[0]['ns']<=m['val_end_ns'] or any(row['phase']!='test' for row in data):
            raise ValueError('Expected held-out test acquired after validation')
    elif m['stage']!='pilot_baseline' or any(row['phase']!='pilot' for row in data):
        raise ValueError('Only previous pilot rows may be included with the baseline')
    pairs30=list(pairs(data,30))
    if not pairs30:
        raise ValueError('No complete 30 s targets')
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError('Will not overwrite test data')
    samples=dest/'ornekler'
    samples.mkdir(parents=True)
    ix={r['t']:i for i,r in enumerate(data)}
    with (dest/'etiketler.csv').open('x',encoding='utf8',newline='') as f:
        labels=csv.writer(f,lineterminator='\n')
        labels.writerow(['dosya_adi','deger'])
        for j,index in enumerate(positions(len(pairs30)),1):
            origin,target,_=pairs30[index]
            i=ix[origin['t']]
            window=data[i-HISTORY:i+1]
            name=f'ornek_{j:03d}.csv'
            with (samples/name).open('x',encoding='utf8',newline='') as fp:
                w=csv.writer(fp,lineterminator='\n')
                w.writerow(['t','ns',*KEYS])
                for z,r in enumerate(window):
                    w.writerow([z,r['ns']-window[0]['ns'],*(r[k] for k in KEYS)])
            labels.writerow([name,hottest(target)])
    print('Exported chronological test windows:',len(positions(len(pairs30))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('source','model','dest'):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    package(a.source,a.model,a.dest)
