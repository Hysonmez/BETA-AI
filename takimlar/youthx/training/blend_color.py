"""Keep the original hole and spray signal while adding chromatic and occlusion heads."""
from pathlib import Path
import numpy as np
import json

old=Path('runs/dual')
new=Path('runs/color')
out=Path('runs/color-v2')

def main():
    out.mkdir(exist_ok=True)
    # Blend linear classifiers directly. Only one encoder runs on the board.
    mixture=np.float32([.60,.35])
    arrays={}
    with np.load(old/'pair.npz') as first,np.load(new/'pair.npz') as second:
        for key in ('weight','bias'):
            item=second[key].copy()
            frac=mixture[:,None] if item.ndim==2 else mixture
            item[:2]=first[key]*frac+(1-frac)*item[:2]
            arrays[key]=item
    np.savez(out/'pair.npz',**arrays)
    meta=json.loads((new/'pair.json').read_text())
    meta['prior_weights']=[.60,.35]
    meta['channels']=['hole','spray','ink','occlusion']
    (out/'pair.json').write_text(json.dumps(meta,indent=2))

if __name__=='__main__':
    main()
