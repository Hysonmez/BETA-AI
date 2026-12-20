"""Batch independent *replayed* requests without looking ahead within a request."""
import numpy as np
from .task import encode


def student_tensor(histories):
    g=np.asarray(histories, dtype='f')
    if g.ndim!=3 or not 1<=len(g)<=16:
        raise ValueError('one to sixteen histories')
    x,s=encode(g)
    x=np.maximum(np.concatenate([x,-x],axis=-1),0)*16
    # The spatial axes were 16 repetitions of the same pointwise network.
    a=np.zeros((1,188,16),dtype='f')
    a[0,:,:len(g)]=x.T
    return a.reshape(1,188,4,4),s


def infer_many(student,g):
    x,s=student_tensor(g)
    z=student.net.run(None,{'x':x})[0]
    if z.shape!=(1,12,4,4) or not np.isfinite(z).all():
        raise RuntimeError('invalid student output')
    y=np.logaddexp(0,z[0,:10].reshape(10,16).T[:len(g)])
    return y*s,s[:,0]


def replay(student, histories, *, packed=True, check=None, audit=None):
    if histories.ndim!=3 or histories.shape[1:]!=(29,3) or not len(histories):
        raise ValueError('expected one or more 29-block records')
    slots=np.full(len(histories),-1,dtype=int)
    calls=windows=0
    rechecked=0
    for j in range(10):
        active=np.flatnonzero(slots<0)
        width=16 if packed else 1
        for offset in range(0,len(active),width):
            ix=active[offset:offset+width]
            g=histories[ix,j:j+20]
            if packed:
                y,s=infer_many(student,g)
            else:
                a,b=student.scores(g[0])
                y,s=a[None],np.array([b])
            # Optional CPU verification for close comparisons. It never sees future blocks.
            if check is not None and j<9:
                near=np.abs(y[:,0]-y[:,1:10-j].min(1)-student.cfg['margin']*s)<=.01*s
                if near.any():
                    y[near],s[near]=infer_many(check,g[near])
                    rechecked+=int(near.sum())
            windows+=len(g)
            calls+=1
            # Copy the V1.0 standard timing decision, without confidence calibration.
            take=np.ones(len(g),dtype=bool) if j==9 else (
                y[:,0].astype('d') <= y[:,1:10-j].min(axis=1)+student.cfg['margin']*s.astype('d'))
            slots[ix[take]]=j
    if (slots<0).any():
        raise RuntimeError('incomplete decisions')
    if audit is not None:
        audit.update(cpu_rechecked=rechecked)
    return slots,calls,windows
