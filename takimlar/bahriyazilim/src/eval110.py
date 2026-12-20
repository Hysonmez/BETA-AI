"""V1.10 isolated request evaluation. No timing claims for other algorithms."""
import json,os
from pathlib import Path
import numpy as np
from src.upgrade110 import Team
from training.replay110 import verify as check_bundle,series,stats
from src.evaluate10 import COUNTS,UNSEEN,load,segment
from training.replay19 import ROOT,clips


def measure(data,out):
    check_bundle()
    team=Team()
    parts=[]
    for key in list(COUNTS)+['suffix-'+s for s in UNSEEN]:
        ix,t,g,y=load(data,key) if key in COUNTS else segment(data,key[7:])[:4]
        d=ix,g,y[:,:10],t[:,19:29]-t[:,19:20]
        raw=clips('legacy',key,*d)
        if raw is None:raise ValueError('missing 100 Hz input')
        parts.append(series(team,key,*d,raw))
    x=np.concatenate(parts)
    if not np.isfinite(x).all() or len(x)!=3286:
        raise RuntimeError('bad evaluation')
    report=stats(x)
    # Include all shadow inferences in reported processing cost, even those
    # after the selected model's release. Waiting on physical blocks excluded.
    summary=dict(metrik_adi='ilk_firsata_gore_acisal_hiz_azalmasi_yuzde',
        metrik_degeri=report['gain'],ornek_sayisi=len(x),
        gecikme_ort_ms=float(x[:,25].mean()),gecikme_p95_ms=float(np.percentile(x[:,25],95)),
        ek_metrikler=dict(mean_wait_s=float(x[:,7].mean()),approved=report['yes'],
                          wrong=report['wrong'],late=report['late'],on_time_correct=report['correct'],
                          hf=report['hf'],earlier=report['earlier']))
    out.mkdir(parents=True,exist_ok=True)
    (out/'sonuc.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
    np.savez_compressed(out/'decisions110.npz',decisions=x)
    print(summary)


if __name__=='__main__':
    measure(Path(os.getenv('TEST_SETI',ROOT/'test-seti')),Path(os.getenv('CIKTI_DIZINI',ROOT/'run/v110')))
