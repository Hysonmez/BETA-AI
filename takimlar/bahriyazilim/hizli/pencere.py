"""Kayıtlı üç grupta her olası slot için karar öncesi GRU değerlerini karşılaştırır."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np
import onnxruntime as ort
from karsilastir import build, FACTORIES, TEST, ROOT, check, ev


def datasets():
    for key in ev.COUNTS:
        yield 'main',ev.load(TEST,key)[2]
    for key in ev.UNSEEN:
        yield 'main',ev.segment(TEST,key)[2]
    for group, keys in [('blind10',ev.UNSEEN), ('dm09',range(1,6))]:
        for key in keys:
            with np.load(ROOT/'data'/f'{group}-{key}.npz',allow_pickle=False) as data:
                yield group,data['g']


def audit():
    models={name:build(name) for name in FACTORIES}
    hashes={name:hashlib.sha256() for name in models}
    counts={'main':0,'blind10':0,'dm09':0}
    mismatches={name:0 for name in models}
    for group, batch in datasets():
        batch.flags.writeable=False
        for history in batch:
            for slot in range(10):
                window=history[slot:slot+20]
                ref=None
                for name,model in models.items():
                    y,s=model.scores(window)
                    check(y.shape==(10,) and y.dtype==np.float32 and np.all(np.isfinite(y)) and 0<s<np.inf, name)
                    blob=y.astype('<f4',copy=False).tobytes()+struct.pack('<d',s)
                    if ref is None:
                        ref=blob
                    hashes[name].update(blob)
                    mismatches[name]+=int(blob!=ref)
                counts[group]+=1
        print(group,counts[group],flush=True)
    check(counts=={'main':32860,'blind10':4810,'dm09':1730},'bad counts')
    check(models['joint'].calls==models['o111'].calls==39400,'inference count')
    return dict(groups=counts,ort=ort.__version__,numpy=np.__version__,mismatches=mismatches,
                sha256={name:h.hexdigest() for name,h in hashes.items()})


if __name__=='__main__':
    report=audit()
    with Path(sys.argv[1]).open('x') as f:
        json.dump(report,f,indent=2)
    check(not any(report['mismatches'].values()),'mismatch')
