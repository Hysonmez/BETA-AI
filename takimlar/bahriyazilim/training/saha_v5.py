"""Replay fixed-view dry-start recordings, one causal stream at a time."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from algila import CNN
from referans import EmptyReference, ReferenceError, COUNT
from yuzey import Surface, SurfaceTracker
from benek import PatternStart
from takip import Tracker


def load_stream(path):
    # No ground truth is loaded by inference. Test times must be strictly increasing.
    with np.load(path, allow_pickle=False) as d:
        images, times = d['rgb'], d['t']
        span, limit = float(d['span']), float(d['limit'])
        if 'sure_sn' in d:
            end = float(d['sure_sn'])
            if not 0 < end < 1e7:
                raise ValueError('Geçersiz kaynak süresi')
            images, times = images[times<end], times[times<end]
    if not (len(times)>COUNT and images.dtype==np.uint8 and
            images.shape==(len(times),192,160,3) and times.shape==(len(images),) and
            np.isfinite(times).all() and times[0]>=0 and (np.diff(times)>0).all()
            and 0<limit<span<=200):
        raise ValueError('Geçersiz görüntü, zaman veya ölçek')
    return images,times,span,limit


def summarize(rows):
    first={key:next((r for r in rows if r['state']==key),None)
           for key in ('rising','near','limit')}
    delays=np.array([r['ms'] for r in rows])
    series=[[r['t'],r['cm'],r['state'],r['eta']] for r in rows]
    return dict(olcum_kare=len(rows),okunan=sum(r['cm'] is not None for r in rows),
                durumlar=dict(Counter(r['state'] for r in rows)),
                ilk={k:r['t'] if r else None for k,r in first.items()},
                ilk_tahmin_sn=first['near']['eta'] if first['near'] else None,
                on_uyari_kare=sum(r['state']=='near' for r in rows),
                ort_ms=round(float(delays.mean()),3),
                p95_ms=round(float(np.percentile(delays,95)),3),
                asim_200ms=int((delays>200).sum()),
                iz_sha256=sha256(json.dumps(series,separators=(',',':')).encode()).hexdigest())


def replay(model,clip,baseline=False,*,partial=False):
    """Same accepted calibration window for both methods, recorded in report."""
    images,times,span,limit=clip
    if partial and baseline:
        raise ValueError('V4.2 karşılaştırması boş başlangıç ister')
    ref=PatternStart() if partial else Surface()
    for i,(t,image) in enumerate(zip(times,images)):
        ref.add(image,float(t))
        if ref.ready:
            break
    n=i+1
    if not ref.ready or n==len(images):
        raise ReferenceError('Ölçüm için referanstan sonra kare gerekli')
    if baseline:
        ref=EmptyReference()
        for j in range(n-COUNT,n):
            ref.add(images[j],float(times[j]))
    tracker=Tracker(limit) if baseline else SurfaceTracker(limit)
    calls=model.calls
    rows=[]
    for t,img in zip(times[n:],images[n:]):
        t=float(t)
        start=time.perf_counter_ns()
        v,score,reason=ref.measure(model,img,span,t)
        item=tracker.update(t,v,score,reason)
        ms=(time.perf_counter_ns()-start)*1e-6
        item.update(ms=round(ms,4),motor=model.mode,cnn_ms=model.ms,
                    aday_cm=round(v,4) if v is not None else None)
        if not baseline:
            item.update(ref.info)
        rows.append(item)
    if model.calls-calls!=len(rows):
        raise RuntimeError('Model çağrı sayısı uyuşmuyor')
    summary=summarize(rows)
    summary.update(kare=len(times),referans_ilk=float(times[n-COUNT]),ilk_olcum=float(times[n]),
                   cagrilar=len(rows),atlanan=n-COUNT)
    return rows,summary


def write_rows(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        keys=dict.fromkeys(k for r in rows for k in r)
        w=csv.DictWriter(stream,fieldnames=list(keys))
        w.writeheader()
        w.writerows(rows)


def run(files,output,motor,dual,*,partial=False):
    if partial and dual:
        raise ValueError("Kısmen dolu kayıtta V4.2 kıyası yapılamaz")
    output.mkdir(parents=True,exist_ok=True)
    if len(set(f.stem for f in files))!=len(files):
        raise ValueError('Her klip için farklı bir dosya adı kullanın')
    model=CNN(motor)
    info={'motor':model.mode,'model_sha256':sha256(model.path.read_bytes()).hexdigest(),
          'benek_sha256':sha256((ROOT/'src/benek.py').read_bytes()).hexdigest(),
          'yuzey_sha256':sha256((ROOT/'src/yuzey.py').read_bytes()).hexdigest(),'kayitlar':{}}
    for path in files:
        clip=load_stream(path)
        h=sha256()
        for arr in clip[:2]:
            h.update(arr.tobytes())
        h.update(np.asarray(clip[2:],'<f8').tobytes())
        case={'girdi_sha256':h.hexdigest(),'esik':clip[3],'ust':clip[2]}
        for method in (['v42','v5'] if dual else ['v51' if partial else 'v5']):
            rows,summary=replay(model,clip,baseline=method=='v42',partial=partial)
            case[method]=summary
            write_rows(output/(path.stem+'-'+method+'.csv'),rows)
            print(path.stem,method,summary['okunan'],summary['ilk'],summary['ort_ms'],flush=True)
        info['kayitlar'][path.stem]=case
    info.update(cagrilar=model.calls,tidl_dogrulanan=model.calls if model.mode!='cpu' else 0)
    (output/'sonuc.json').write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dosya',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--motor',choices=['cpu','tidl8','tidl16'],default='cpu')
    p.add_argument('--kiyas',action='store_true',help='Aynı karelerde V4.2 de çalışsın')
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--benekli-kismi',action='store_true',help='Benekli üst alan sabit, başlangıç seviyesi alt yarıda')
    group.add_argument('--bos-baslangic',action='store_true',help='Kliplerin ilk 5 saniyesi boş kap')
    args=p.parse_args()
    if args.benekli_kismi and args.kiyas:
        p.error('--kiyas yalnızca boş başlangıçla kullanılabilir')
    run(args.dosya,args.out,args.motor,args.kiyas,partial=args.benekli_kismi)
