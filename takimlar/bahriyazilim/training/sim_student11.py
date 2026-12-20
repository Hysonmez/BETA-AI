"""TI 11.0 emulation with the exact same replay scheduler as on board."""
import json
from pathlib import Path
import numpy as np
from src.student09 import Student
from src.parallel11 import replay, infer_many

if __name__=="__main__":
    import sys
    engine=sys.argv[1]
    model=Student(engine)
    g=np.load('history.npy',allow_pickle=False)
    probes=g[np.linspace(0,len(g)-1,256,dtype=int),:20]
    serial=np.stack([model.scores(h)[0] for h in probes])
    packed=np.concatenate([infer_many(model,b)[0] for b in np.split(probes,16)])
    slots,calls,windows=replay(model,g)
    out=dict(motor=engine,calls=calls,windows=windows,slots=slots.tolist(),
             paired_probes=len(probes),maximum=float(abs(packed-serial).max()),
             mae=float(abs(packed-serial).mean()))
    if engine=='tidl16':
        audit={}
        slots,calls,windows=replay(model,g,check=Student('cpu'),audit=audit)
        out['hybrid']=dict(slots=slots.tolist(),windows=windows,calls=calls,**audit)
    Path(f'emulated-{engine}.json').write_text(json.dumps(out,allow_nan=False))
    print('verified',engine,calls,windows,out['maximum'],flush=True)
