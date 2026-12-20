"""Render an offline evidence viewer using only the local, completed V1.2 runs."""
import json
import numpy as np
from .eval12 import ROOT,inputs
from .check12 import cross

def export():
    full=json.loads((ROOT/'docs/results12.json').read_text())
    audit=cross(full)
    pack=[]
    for group,tests in full.items():
        items=[]
        for r,a in zip([v for v in tests['adaptive-0']['rows'] if v['provisional']],audit[group]['candidates']):
            t,h=inputs(r['trip'])
            s=r['origin']
            speeds=np.sqrt((h[s:s+12,21:].astype(float)**2).mean(1))
            items.append(dict(id=r['trip'],n=a['request'],slot=r['slot'],kept=r['confirmed'],
                values=speeds.round(5).tolist(),ms=round(r['extra_ms']),other=a['other'],
                mu=r['estimate'],pad=r['reserve'],projection=r['check_projection']))
        pack.append(dict(items=items,totals=tests['adaptive-0']['counts'],static=tests['static-0']['counts'],
                         threshold=tests['threshold-0']['counts'],audit=audit[group]['agree']))
    page=(ROOT/'web/cal12.html').read_text()
    (ROOT/'STABIL-V12.html').write_text(page.replace('@@DATA@@',json.dumps(pack,allow_nan=False,separators=(',',':'))))
if __name__=='__main__':export()
