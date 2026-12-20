"""CPU-only binary alarm for a fixed Gemstone fabric crop. Requires a separate fabric gate."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter
import numpy as np


def features(rgb):
    # Multiscale local contrast, independent of position and illumination level.
    h, w = rgb.shape[:2]
    a = rgb[:h//2*2, :w//2*2].astype(np.float32)
    a = (a[::2, ::2] + a[::2, 1::2] + a[1::2, ::2] + a[1::2, 1::2]) * .25
    # Pool in planar layout. Reductions over contiguous rows are much
    # cheaper than thousands of three-element reductions on the board.
    a = np.ascontiguousarray(a.transpose(2, 0, 1))
    a = (a + 8) / (a.mean((1, 2), keepdims=True) + 8)
    r, g, b = a
    planes = np.stack(((r + g + b) / 3, r - g, b - g))
    _, h, w = planes.shape
    values = []
    for n in (1, 3, 8):
        pooled = planes
        if n != 1:
            blocks = planes[:, :h//n*n, :w//n*n].reshape(3, h//n, n, w//n, n)
            pooled = blocks.mean((2, 4))
        mean = pooled.mean((1, 2))
        values.extend([mean - pooled.min((1, 2)), pooled.max((1, 2)) - mean,
                       pooled.std((1, 2))])
        for axis in (1, 2):
            diff = np.abs(np.diff(pooled, axis=axis))
            values.extend([diff.max((1, 2)), diff.mean((1, 2))])
    return np.log(np.concatenate(values)+.003)


def fit(x,y):
    center=x.mean(0)
    scale=np.maximum(x.std(0),.15)
    z=(x-center)/scale
    weights=np.where(y,.5/y.sum(),.5/(~y).sum())
    avg=weights@z
    z=z-avg
    gram=(z.T*weights)@z
    coeff=np.linalg.solve(gram+np.eye(x.shape[1])*2,z.T@(weights*(2.*y-1)))
    return dict(weight=coeff/scale,bias=-(center/scale+avg)@coeff)


class EdgeAlarm:
    """Input is a full camera preview after the independent fabric gate."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as model:
            self.roi = tuple(map(int, model['roi']))
            self.weight = model['weight']
            self.bias = float(model['bias'])
        if self.weight.shape != (63,) or not np.isfinite(self.weight).all() or not np.isfinite(self.bias):
            raise ValueError('Invalid weights')

    def margin(self, rgb):
        x, y, w, h = self.roi
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or rgb.shape[0] < y+h or rgb.shape[1] < x+w:
            raise ValueError('Expected an RGB preview containing the trained ROI')
        return float(features(rgb[y:y+h, x:x+w]) @ self.weight + self.bias)


def main(source, roi_path, out):
    roi=json.loads(roi_path.read_text())
    x,y,w,h=roi
    rows=[]
    for path in sorted(source.glob('*.npz')):
        with np.load(path,allow_pickle=False) as r:
            label=str(r['label'])
            if str(r['source'])!='camera' or label=='background':
                continue
            rows.append((str(r['group']),label,r['pixels'][y:y+h,x:x+w]))
    groups,labels,images=zip(*rows)
    groups=np.asarray(groups)
    x=np.array([features(im) for im in images])
    y=np.array(labels)!='fabric'
    result=defaultdict(Counter)
    for group in sorted(set(groups)):
        tr=groups!=group
        if len(np.unique(y[tr]))!=2:
            raise ValueError('Not enough separate groups')
        params=fit(x[tr],y[tr])
        for i in np.where(~tr)[0]:
            pred=x[i]@params['weight']+params['bias']
            result[labels[i]]['alarm' if pred>=0 else 'silent']+=1
    model=fit(x,y)
    durations=[]
    for rgb in images:
        t=perf_counter()
        _=features(rgb)@model['weight']+model['bias']
        durations.append(1000*(perf_counter()-t))
    report=dict(method='leave one recorded group out',groups=len(set(groups)),counts=result,
                median_ms=round(float(np.median(durations)),2),roi=roi)
    np.savez(out,roi=roi,**model)
    out.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source', type=Path)
    p.add_argument('roi', type=Path)
    p.add_argument('output', type=Path)
    args=p.parse_args()
    main(args.source,args.roi,args.output)
