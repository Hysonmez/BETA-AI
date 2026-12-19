"""Optical proposals plus before/after network evidence, never a standalone alarm."""
import numpy as np
from algila import CNN
from cift_girdi import channels, pair


class PairNet(CNN):
    filename = 'cift.onnx'
    prefix = 'cift-'

    def measure(self, rgb, span):
        raise ValueError("Çift görüntü modeli bir başlangıç referansı gerektirir")

    def compare_view(self, ref, g):
        base=channels(ref.view.ref)
        x=pair(base, g)
        z=self.infer(x).reshape(192,10)
        if not np.isfinite(z).all():
            raise ValueError('Sonlu olmayan ağ çıktısı')
        ref.votes=1/(1+np.exp(-np.clip(z,-24,24)))
        cues=ref.view.evidence(g, np.zeros_like(z))
        if cues is None:
            return None
        score,light,texture,_=cues
        support=ref.votes.mean(1)
        # The sigmoid average is a vote, not a calibrated probability.
        # Optical support is mandatory. A peak alone cannot create a reading.
        local = np.maximum.reduce([np.roll(support,k) for k in range(-2,3)])
        score *= 1 + .35 * local
        return score,light,texture,support

    def fuse(self,row,p,quality,info):
        # Stay local to the optically accepted boundary. Strong optical
        # transitions and verified band corrections need less adjustment.
        center=int(round(row))
        a,b=max(0,center-7),min(len(p),center+8)
        peak=int(p[a:b].argmax())+a
        lo,hi=max(0,peak-3), min(len(p),peak+4)
        weight=p[lo:hi]**2
        conf=float(p[peak])
        reliability = np.clip((conf-.42)*2.,0,1)
        optical = np.clip(quality/30.,0.,1.)
        alpha = reliability * (.80 - .65*optical)
        if info.get('serit_px',0)>0:
            alpha *= .3
        y=float(np.arange(lo,hi)@weight/weight.sum()) if conf>.42 else row
        info.update(ag_satir=round(y,2),ag_pay=round(float(alpha),3))
        return float(row+alpha*(y-row))
