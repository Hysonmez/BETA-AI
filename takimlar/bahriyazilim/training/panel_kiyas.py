"""Compare recorded file playback to a labeled archive using unique time pairs."""
import sys,json,argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from prova import load
from aqua import Tracker,Detector
from dogrulama import BoundaryTracker
from optik import OpticalCNN


def compare(directory,archive,mode='cpu'):
    images,times,_,span,limit=load(archive)
    with np.load(archive,allow_pickle=False) as d:
        corners=d['koseler'] if 'koseler' in d else None
    records=[]
    phases=[]
    methods=set()
    geometry=[]
    motors=set()
    for f in sorted(directory.glob('kare-*.npz')):
        with np.load(f,allow_pickle=False) as data:
            cfg=json.loads(str(data['ayar'][0]))
            result=json.loads(str(data['sonuc'][0]))
            if cfg['source']!='file' or (cfg['span'],cfg['limit'])!=(span,limit):
                raise ValueError('Aynı videonun dosya modunda aynı ölçekle oynatılması gerekli')
            methods.add(cfg.get('method','v42'))
            phases.append(cfg.get('ref','off'))
            geometry.append(corners is not None and cfg.get('koseler') is not None and
                            np.allclose(cfg['koseler'],corners,atol=1e-6))
            records.append((cfg['t'],result['cm']))
            motors.add(result['motor'])
    if not records or any(a[0]>=b[0] for a,b in zip(records,records[1:])):
        raise ValueError('Zamanı artan tek bir panel kaydı seçin')
    model=Detector(mode)
    calibrated=any(phase!='off' for phase in phases)
    track=BoundaryTracker(limit) if not calibrated and isinstance(model,OpticalCNN) else Tracker(limit)
    if calibrated:
        from referans import EmptyReference, COUNT
        if len(methods)!=1 or not methods.issubset({'v5','v42','v51'}):
            raise ValueError('Tek bir yöntem gerekli')
        if not hasattr(model,'infer') or len(times)<=COUNT:
            raise ValueError('CNN ve referans kareleri gerekli')
        if methods & {'v5','v51'}:
            from yuzey import Surface, SurfaceTracker
            from benek import PatternStart
            ref=PatternStart() if 'v51' in methods else Surface()
            track=SurfaceTracker(limit)
        else:
            ref=EmptyReference()
        n=0
        for t,img in zip(times,images):
            ref.add(img,float(t))
            n+=1
            if ref.ready:break
        if not ref.ready or len(records)<=n or phases!=['start']+['collect']*(n-1)+['active']*(len(records)-n):
            raise ValueError('Kalibrasyon süreleri uyuşmuyor veya oturum eksik')
        images,times,records=images[n:],times[n:],records[n:]
        archive_cm=[track.update(float(t),*ref.measure(model,img,span,float(t)))['cm'] for img,t in zip(images,times)]
    else:
        archive_cm=[track.update(float(t),*model.measure(img,span))['cm'] for img,t in zip(images,times)]
    pairs={}
    for t,value in records:
        idx=int(np.argmin(abs(times-t)))
        delta=abs(float(times[idx])-t)
        if delta<=.10001 and (idx not in pairs or pairs[idx][0]>delta):
            pairs[idx]=(delta,value)
    if not pairs:raise ValueError('Ortak zaman yok')
    same=0
    diffs=[]
    for idx,(_,cm) in pairs.items():
        ref=archive_cm[idx]
        same+=int((ref is None)==(cm is None))
        if ref is not None and cm is not None:diffs.append(abs(ref-cm))
    median,p95=np.percentile(diffs,[50,95]).tolist() if diffs else (None,None)
    coverage=len(pairs)/max(len(times),len(records))
    agree=same/len(pairs)
    return dict(yontem=next(iter(methods)) if calibrated else 'standard',bos_referans=calibrated and 'v51' not in methods,panel_kare=len(records),arsiv_kare=len(images),eslesen=len(pairs),
                eslesme_orani=coverage,ayni_koseler=all(geometry),panel_motor=sorted(motors),
                arsiv_motor=mode,varlik_uyumu=agree,ortak_okuma=len(diffs),
                medyan_cm=median,p95_cm=p95,
                hedef=bool(coverage>=.95 and agree>=.95 and diffs and median<=.10 and p95<=.25))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',type=Path)
    p.add_argument('arsiv',type=Path)
    p.add_argument('--motor',choices=['cpu','tidl8'],default='cpu')
    a=p.parse_args()
    summary=compare(a.panel,a.arsiv,a.motor)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    if not summary['hedef']:sys.exit(2)
