"""V1.8 isolated request evaluation. No timing claims for other algorithms."""
import json,os
from pathlib import Path
import numpy as np
from src.ensemble18 import Team
from src.evaluate10 import COUNTS,UNSEEN,load,segment
from training.replay18 import ROOT,series,describe18


def measure(data,out):
    team=Team()
    parts=[]
    for key in list(COUNTS)+['suffix-'+s for s in UNSEEN]:
        ix,t,g,y=load(data,key) if key in COUNTS else segment(data,key[7:])[:4]
        r=series(team,key,ix,g,y[:,:10],t[:,19:29]-t[:,19:20])
        parts.append(r['v18'])
    x=np.concatenate(parts)
    if not np.isfinite(x).all() or len(x)!=3286:
        raise RuntimeError('bad evaluation')
    report=describe18(x)
    # Include all shadow inferences in reported processing cost, even those
    # after the selected model's release. Waiting on physical blocks excluded.
    summary=dict(metrik_adi='ilk_firsata_gore_acisal_hiz_azalmasi_yuzde',
        metrik_degeri=report['gain'],ornek_sayisi=len(x),
        gecikme_ort_ms=float(x[:,16].mean()),gecikme_p95_ms=float(np.percentile(x[:,16],95)),
        ek_metrikler=dict(mean_wait_s=float(x[:,7].mean()),approved=report['yes'],
                          wrong=report['wrong'],late=report['late'],on_time_correct=report['correct'],
                          changes=report['switches'],veto=report['veto']))
    out.mkdir(parents=True,exist_ok=True)
    (out/'sonuc.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
    np.savez_compressed(out/'decisions18.npz',decisions=x)
    print(summary)


if __name__=='__main__':
    measure(Path(os.getenv('TEST_SETI',ROOT/'test-seti')),Path(os.getenv('CIKTI_DIZINI',ROOT/'run/results18')))
