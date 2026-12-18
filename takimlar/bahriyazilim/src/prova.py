"""Offline replay on the target device. No camera, network, ffmpeg or training needed."""
import argparse
import os
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import fmean
import time
import numpy as np
import onnxruntime as ort
from olay import events
from dogrulama import BoundaryTracker
from optik import OpticalCNN
from aqua import Detector, Tracker, ROOT

from ayarlar import VERSION, cycles_enabled


def load(path,with_dry=False):
    with np.load(path,allow_pickle=False) as d:
        images,t,ref=d['rgb'],d['t'],d['ref_cm']
        span,limit=float(d['span']),float(d['limit'])
        dry=d['su_yok'] if 'su_yok' in d else np.zeros(ref.shape,dtype=bool)
        if dry.dtype!=np.bool_ or dry.shape!=ref.shape or np.any(dry & np.isfinite(ref)):
            raise ValueError('Su yok etiketi referansla çelişiyor')
    if not (images.dtype==np.uint8 and images.ndim==4 and images.shape[-1]==3
            and len(images)>0 and t.shape==ref.shape==(len(images),)
            and np.isfinite(t).all() and t[0]>=0 and (np.diff(t)>0).all()
            and 0<limit<span<=200 and np.all(np.isnan(ref)|((ref>=0)&(ref<=span)))):
        raise ValueError(f'Geçersiz kayıt: {path.name}')
    result=images,t,ref,span,limit
    return (*result,dry) if with_dry else result


def run(source,output,mode=None):
    root=sorted(source.glob('*.npz'))
    synthetic=sorted((source/'yapay').glob('*.npz')) + sorted((source/'ek').glob('*.npz'))
    if not root and not synthetic:
        raise ValueError('NPZ kaydı bulunamadı')
    kind='yapay' if source.name=='yapay' or not root else 'test'
    seen=set()
    for p in root:
        with np.load(p,allow_pickle=False) as d:
            if 'bolum' in d:
                if str(d['bolum'])!='test' or not str(d['oturum']).strip():
                    raise ValueError('Yalnızca oturum bilgili test kayıtları kabul edilir')
                digest=str(d['video_sha256'])
                if digest in seen:raise ValueError('Tekrarlı test videosu')
                seen.add(digest)
            elif kind!='yapay':
                if synthetic or source.name=='test-seti':
                    raise ValueError('Test kaydında bölüm ve oturum bilgisi eksik')
                kind='dogrulanmamis'
    rehearsal=score(synthetic,output/'yapay',mode,'yapay') if root and synthetic else None
    return score(root or synthetic,output,mode,kind,rehearsal)


def score(files,output,mode,kind,rehearsal=None, *, detector=None):
    cycles=cycles_enabled()
    print('Veri grubu',kind)
    output.mkdir(parents=True,exist_ok=True)
    if detector is None:
        detector=Detector(mode)
    rows,errors,latency=[],[],[]
    visible=hidden=phantom=hits=dry_count=dry_errors=dry_raw=0
    stages=[]
    sums={}
    for path in files:
        images,times,labels,span,limit,dry=load(path,with_dry=True)
        tracker=BoundaryTracker(limit) if isinstance(detector,OpticalCNN) else Tracker(limit)
        # Panel varsayılanıyla aynı anlam: döngü tahmini yalnız AQUA_DONGU=1 ile açılır.
        tracker.forecast_cycles=cycles
        start_n=len(errors)
        init=len(rows)
        near=over=missing=0
        for rgb,t,label,is_dry in zip(images,times,labels,dry):
            start=time.perf_counter_ns()
            v,s,msg=detector.measure(rgb,span)
            track_start=time.perf_counter_ns()
            r=tracker.update(float(t),v,s,msg)
            end=time.perf_counter_ns()
            ms=(end-start)/1e6
            if hasattr(detector,'stage_ms'):
                stages.append((*detector.stage_ms,(end-track_start)/1e6))
            latency.append(ms)
            # Labels only enter the scoring code, after inference and tracking.
            if is_dry:
                dry_count+=1
                dry_raw+=int(v is not None)
                dry_errors+=int(r['cm'] is not None)
                label=None
            elif math.isnan(label):
                hidden+=1
                phantom+=int(r['cm'] is not None)
                label=None
            else:
                visible+=1
                if r['cm'] is not None:
                    err=abs(r['cm']-float(label))
                    errors.append(err)
                    hits+=int(err<=.5)
                else:
                    missing+=1
            near+=int(r['state']=='near')
            over+=int(r['state']=='limit')
            rows.append(dict(kayit=path.stem,referans_cm=label,su_yok=bool(is_dry),ham_cm=v,**r,
                             kosullu=bool(tracker.conditional),ms=round(ms,4),cnn_ms=detector.ms))
        clip=rows[init:]
        sums[path.stem]=dict(**events(clip,limit),
                             kosullu_kare=sum(r["kosullu"] for r in clip),susuz_kare=int(dry.sum()),
                             susuz_sahte_olcum=sum(r['su_yok'] and r['ham_cm'] is not None for r in clip),
                             susuz_takip_olcum=sum(r['su_yok'] and r['cm'] is not None for r in clip),
                             mae_cm=fmean(errors[start_n:]) if len(errors)>start_n else None,kare=len(images),erken_uyari_karesi=near,
                             esik_karesi=over,okunamayan=missing)
    if not visible and not dry_count:
        raise ValueError('En az bir görünür etiket gerekli')
    extra=dict(gorunur=visible,okunan=len(errors),isabet=hits,kapali=hidden,
               kapaliyken_olcum=phantom,susuz_kare=dry_count,susuz_sahte_olcum=dry_raw,susuz_takip_olcum=dry_errors,
               veri_grubu_yapay=int(kind=='yapay'),veri_grubu_test=int(kind=='test'),
               veri_grubu_gelistirme=int(kind=='gelistirme'))
    extra["kosullu_kare"]=sum(r["kosullu"] for r in rows)
    if visible:extra['kapsama']=len(errors)/visible
    if dry_count:extra['susuz_sahte_orani']=dry_raw/dry_count
    if rehearsal:extra['yapay_isabet_orani']=rehearsal['metrik_degeri']
    if stages:
        for key,values in zip(('on_islem','ag_ve_sayac','cizgi','takip'),zip(*stages)):
            extra[key+'_ort_ms']=fmean(values)
        extra['asama_kapsama_orani']=sum(map(sum,stages))/sum(latency)
    for name in ('uyari_olayi','gecis','kacan','erken_uyari','gec_uyari','uyarisiz','yanlis','acik'):
        extra[name]=sum(d[name] for d in sums.values())
    extra['tidl_dogrulanan_cagri']=detector.calls if detector.mode.startswith('tidl') else 0
    extra['gecikme_p50_ms']=float(np.median(latency))
    extra['tidl_yedek_cpu']=int(bool(os.getenv('AQUA_ERROR')))
    if hasattr(detector,'infer'):
        ms=[r['cnn_ms'] for r in rows]
        extra.update(cnn_ort_ms=fmean(ms),cnn_p50_ms=float(np.median(ms)),
                     cnn_p95_ms=float(np.percentile(ms,95)))
    if errors:
        extra['p95_hata_cm']=float(np.percentile(errors,95))
        extra['mae_cm']=fmean(errors)
    results=dict(veri_grubu=kind,
                 metrik_adi='Seviye_05cm_isabet_orani' if visible else 'Susuz_dogru_ret_orani',
                 metrik_degeri=hits/visible if visible else 1-dry_raw/dry_count,
                 fps=1000/fmean(latency),ornek_sayisi=len(rows),gecikme_ort_ms=fmean(latency),
                 gecikme_p95_ms=float(np.percentile(latency,95)),ek_metrikler=extra)
    manifest=ROOT/'dosyalar.sha256'
    env=dict(surum=VERSION,dongu_tahmini=cycles,dosya_listesi_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None,
             veri_grubu=kind,motor_secimi=detector.mode.upper(),
             istenen_motor=os.getenv('AQUA_REQUESTED',detector.mode),
             gerekce=os.getenv('AQUA_REASON','Doğrudan çalışma'),tidl_hatasi=os.getenv('AQUA_ERROR',''),
             mimari=platform.machine(),numpy=np.__version__,ort=ort.__version__,
             motor=detector.mode,saglayici=detector.net.get_providers() if hasattr(detector,'net') else [],klipler=sums,
             sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [ROOT/'model/su.onnx',ROOT/'model/aquanet.onnx',*files]})
    with (output/'olcum.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name,obj in [('ortam',env),('sonuc',results)]:
        (output/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2,
                                                      allow_nan=False)+'\n',encoding='utf-8')
    # A development replay has its own labels, denominator and trace.
    # Reuse the live session after standard metrics have been finalized.
    if kind == 'yapay' and files and hasattr(detector, 'infer'):
        field = files[0].parent.parent/'gercek'
        if files[0].parent.name in ('yapay', 'ek') and (field/'a3k.npz').exists():
            from saha import run as run_field
            run_field(field, output/'gercek', detector)
    print(json.dumps(results,indent=2))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    run(args.source,args.output)
