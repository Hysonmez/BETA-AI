"""Create independent synthetic sequences for a preflight. No training imports."""
from pathlib import Path
import numpy as np

def scene(case,t):
    x=np.arange(160)[None,:]
    y=np.arange(192)[:,None]
    cm={'durgun':5., 'dolum':3.+min(max(0,t-2),12)*.83,
        'dalga':7.,'kesinti':3.+min(max(0,t-2),9)*.6}[case]
    wobble=8*np.sin(t*4+x*.046) if case=='dalga' else 1.3*np.sin(t*3+x*.08)
    line=192-12*cm+wobble
    grey=218+(x//18)+y//24
    image=np.repeat(grey[:,:,None],3,axis=2)
    image[y>=line]-=([18,22,17] if case=='durgun' else [110,51,22])
    image[np.abs(y-line)<1]-=18
    image[:,34:41]+=15
    if case=='kesinti' and 7<=t<9:
        image[:]=23
        cm=np.nan
    return image.astype(np.uint8),cm

if __name__=='__main__':
    target=Path(__file__).resolve().parents[1]/'test-seti'/'yapay'
    for case in ('durgun','dolum','dalga','kesinti'):
        ts=np.arange(80)/5
        images,labels=zip(*(scene(case,t) for t in ts))
        np.savez_compressed(target/(case+'.npz'),rgb=np.stack(images),t=ts,
                            ref_cm=np.array(labels),span=16.,limit=12.)
