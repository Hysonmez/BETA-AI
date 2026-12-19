"""Audit all published V7.3 validation records. Optional CPU inference replay."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
if __name__=='__main__':
    # Replay with the exact archived logic bound by the V7.3/7.4 manifests.
    from hashlib import sha256
    root = Path(__file__).resolve().parents[1]
    frozen = root/'docs/v74/kaynak'
    digest = sha256((frozen/'ida.py').read_bytes()).hexdigest()
    if digest+'  src/ida.py' not in (root/'docs/v74/girdi.sha256').read_text().splitlines():
        raise ValueError('Arşiv özeti değişmiş')
    sys.path[:0] = [str(frozen),str(root/'src')]
    import ida
    if Path(ida.__file__).resolve() != frozen/'ida.py':
        raise ValueError('Arşiv yüklenemedi')
from tempfile import TemporaryDirectory
from puan74 import (ARMS, ROOT, LIMIT, need, rows, read, report, watch_report, check_trace,
                    negative, errors, quality, episodes)
from ortam74 import assess
from cift74 import run
from negatif74 import replay

D=ROOT/'docs/v74'


def inputs():
    for record in (D/'girdi.sha256').read_text().splitlines():
        expected,rel=record.split('  ',1)
        src = D/'kaynak/ida.py' if rel=='src/ida.py' else ROOT/rel
        need(hashlib.sha256(src.read_bytes()).hexdigest()==expected,'Changed input '+rel)


def controls(folder):
    meta=read(folder/'replay.json')
    data=rows(folder/'replay.jsonl')
    need(meta['arms']==list(ARMS) and len(data)==meta['frames']==9000,'Bad control arms')
    need(all(len(row)==5 and row[0]==i for i,row in enumerate(data)),'Bad replay order')
    ref=[negative(i/5)[0] for i in range(1500,9000)]
    out={}
    for j,method in enumerate(ARMS,1):
        trace=[row[j] for row in data]
        check_trace(trace,9000)
        out[method]=dict(wet=quality(errors(ref,trace[1500:])),
                         dry_reads=sum(row[0] is not None for row in trace[:1500]),
                         near=[i/5 for i in episodes([r[1]=='near' for r in trace])],
                         alarm=[i/5 for i in episodes([r[1]=='limit' for r in trace])],
                         pump=[i/5 for i in episodes([r[2] for r in trace])])
    return out


def calculate():
    inputs()
    watch=D/'watch'
    cpu=report(D/'cpu')
    tidl=report(D/'tidl8')
    need(cpu['engine']=='cpu' and tidl['engine']=='tidl8','Engine mismatch')
    pairs=[rows(D/name/'pairs.jsonl') for name in ('cpu','tidl8')]
    need(all(a['truth']==b['truth'] for a,b in zip(*pairs)),'Truth mismatch')
    recs=rows(watch/'air.jsonl')
    need(len(recs)==1800,'Sensor count')
    need(read(watch/'watch.json')['cnn_air']==sum(bool(r['air'] and r['air']['pred72'])
                                                   for r in recs),'Air CNN count')
    return dict(watch=watch_report(watch),cpu_watch=controls(D/'cpu'),air=assess(recs),
                cpu=cpu,tidl8=tidl,
                identical_water_bytes=read(watch/'watch.json')['images_sha256']==read(D/'cpu/replay.json')['images_sha256'],
                identical_pairs=sum(a['sha256']==b['sha256'] for a,b in zip(*pairs)))


def compare(before,after):
    # Recorded board timings cannot be replayed. Compare discrete CPU outcomes
    # and tolerate insignificant numerical changes in reported CPU means.
    if isinstance(before,dict):
        need(before.keys()==after.keys(),'Metric names')
        for k in before:
            compare(before[k],after[k])
    elif isinstance(before,list):
        need(len(before)==len(after),'List length')
        for x,y in zip(before,after):
            compare(x,y)
    elif isinstance(before,float):
        need(isinstance(after,(int,float)) and abs(before-after)<1e-5,'Float mismatch')
    else:
        need(before==after,'Record mismatch')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cpu',action='store_true',help='Run full inference on local CPU')
    a=p.parse_args()
    computed=calculate()
    compare(read(D/'ozet.json'),computed)
    print('Kayıt kontrolü ve ortam tekrarı geçti.')
    if a.cpu:
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            run(base/'cpu','cpu',True)
            compare(computed['cpu'],report(base/'cpu'))
            replay(base/'replay')
            compare(computed['cpu_watch'],controls(base/'replay'))
        print('Yerel CPU tekrarı geçti.')


if __name__=='__main__':
    main()
