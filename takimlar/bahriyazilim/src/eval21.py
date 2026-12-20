"""Local legacy input contract, using only its three raw channels.
The six-axis alternate path is measured separately by training.replay21.
"""
import json,os,time
from pathlib import Path
import numpy as np
from .evaluate10 import COUNTS,UNSEEN,load,segment
from .upgrade21 import Team
from .upgrade20 import ROOT
from training.replay20 import trial,settle,signals,verify,summary
from training.study20 import verify as check20

def measure(data,out):
    verify()
    check20()
    team=Team()
    rows=[]; cpu=[]
    for key in list(COUNTS)+['suffix-'+s for s in UNSEEN]:
        ix,t,g,y=load(data,key) if key in COUNTS else segment(data,key[7:])[:4]
        delay=t[:,19:29]-t[:,19:20]
        raw,six=signals('legacy',key,ix,g,y[:,:10],delay)
        if raw is None or six is not None:raise ValueError('bad input channels')
        team.reset()
        for i,index in enumerate(ix):
            start=time.perf_counter_ns()
            event,ms=trial(team,g[i],raw[0][i],None)
            row=settle(team,key,index,y[i],delay[i],raw[1][i],event,ms)
            cpu.append((time.perf_counter_ns()-start)/1.e6)
            rows.append(row)
    report=summary(rows)
    if len(rows)!=3286 or report['calls'] or any(r['base_slot']!=r['slot'] for r in rows):
        raise ValueError('legacy mismatch')
    gain=100*(1-sum(float(r['rms']) for r in rows)/sum(float(r['first']) for r in rows))
    metrics=dict(metrik_adi='ilk_firsata_gore_acisal_hiz_azalmasi_yuzde',metrik_degeri=gain,
        ornek_sayisi=len(rows),gecikme_ort_ms=float(np.mean(cpu)),gecikme_p95_ms=float(np.percentile(cpu,95)),
        ek_metrikler=dict(on_time_correct=report['correct'],wrong=report['wrong'],late=report['late'],
                          transition_calls=report['calls'],approved=report['correct']+report['wrong']))
    out.mkdir(parents=True,exist_ok=True)
    (out/'sonuc.json').write_text(json.dumps(metrics,allow_nan=False,indent=2)+'\n')
    print(metrics)
if __name__=='__main__':
    measure(Path(os.getenv('TEST_SETI',ROOT/'test-seti')),Path(os.getenv('CIKTI_DIZINI',ROOT/'run/v21')))
