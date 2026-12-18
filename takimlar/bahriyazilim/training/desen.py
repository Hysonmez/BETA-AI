"""Research diagnostic. Compare the pattern above/below a MANUAL level with a dry reference."""
import argparse
import json
from pathlib import Path
import numpy as np


def shift(empty,frame,y,r=8):
    """Integer displacement from local normalized correlation. Reject weak/ambiguous matches."""
    patch=frame[y-6:y+6,16:-16]
    target=patch-patch.mean()
    if target.std()<5:return None
    source=empty[y-6-r:y+6+r,16-r:empty.shape[1]-16+r]
    windows=np.lib.stride_tricks.sliding_window_view(source,patch.shape)
    centered=windows-windows.mean(axis=(-1,-2),keepdims=True)
    norm=np.maximum(1e-8,centered.std(axis=(-1,-2))*target.std())
    scores=(centered*target).mean(axis=(-1,-2))/norm
    i,j=np.unravel_index(scores.argmax(),scores.shape)
    peak=scores[i,j]
    scores[max(0,i-1):i+2,max(0,j-1):j+2]=-1
    if peak<.6 or peak-scores.max()<.06 or i in (0,2*r) or j in (0,2*r):return None
    return np.array([r-j,r-i])


def analyze(path):
    with np.load(path,allow_pickle=False) as d:
        if str(d['bolum'])!='gelistirme':raise ValueError('Yalnız geliştirme çekimi kullanın')
        frames=d['rgb'].mean(axis=3,dtype=np.float32)
        ref=d['ref_cm']
        span=float(d['span'])
        dry=d['su_yok']
    if len(frames)<11 or not dry[:10].all():
        raise ValueError('İlk iki saniyeyi sabit boş kapla çekip Su yok olarak işaretleyin')
    baseline=np.median(frames[:10],axis=0)
    diffs=[]
    examined=0
    for frame,level in zip(frames,ref):
        if not np.isfinite(level):continue
        y=round((1-level/span)*len(frame))
        if not 26<=y<=len(frame)-26:continue
        examined+=1
        a=shift(baseline,frame,y-12)
        b=shift(baseline,frame,y+12)
        if a is not None and b is not None:diffs.append(float(np.linalg.norm(b-a)))
    return dict(yontem='elle etiketli desen incelemesi',incelenen=examined,eslesen=len(diffs),
                medyan_fark_px=float(np.median(diffs)) if diffs else None,
                iki_px_ve_ustu=sum(v>=2 for v in diffs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kayit',type=Path)
    print(json.dumps(analyze(p.parse_args().kayit),indent=2,ensure_ascii=False))
