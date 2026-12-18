"""Held-out seeds from the same simulator. This does not estimate real-world accuracy."""
from egit import image
from aqua import H, Detector
import numpy as np
import json

rng=np.random.default_rng(404)
det=Detector('lr')
report={}
for label in ('blue','clear','empty'):
    errors=[]
    for _ in range(80):
        row=rng.integers(22,170)
        cm,_,_=det.measure(image(rng,row,label),16)
        if cm is not None:
            errors.append(abs(cm-(1-row/H)*16))
    report[label]=dict(frames=80, readings=len(errors),
                       mae_cm=round(float(np.mean(errors)),5) if errors and label!='empty' else None)
print(json.dumps(report,indent=2))
