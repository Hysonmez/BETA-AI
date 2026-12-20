"""One causal t+2 forecast. No references or vessel identifiers at inference."""
from collections import deque
from pathlib import Path
import hashlib, json, math
import numpy as np
from .task import ROOT
from .stop16 import LIMIT

MODEL=ROOT/'model/v19'
DOC=ROOT/'docs/v19'
WEIGHTS=MODEL/'fusion.npz'
CONF=MODEL/'policy.json'
EPS=1.e-8

def norm(a):
    return np.sqrt((a*a).sum(-1))

def oscillator(g):
    """Damped harmonic model on rotational velocity about a fitted mean.

    Use the three-axis least-squares scalar recurrence from the previous
    18 transitions. Damping r=0.97 per nominal 100 ms. Estimate the target
    block energy using its mean velocity and the linear intra-block change.
    """
    centre=g.mean(1,keepdims=True)
    v=g-centre
    u=v[:,1:-1]
    r=.97
    coeff=(((v[:,2:]+r*r*v[:,:-2])*u).sum((1,2)) /
           ((u*u).sum((1,2)) + .005)).clip(-2*r,2*r)
    omega=np.arccos(coeff/(2*r))
    a=coeff[:,None]
    error=norm(v[:,2:]-a[:,None]*u+r*r*v[:,:-2])
    p=a*v[:,-1]-r*r*v[:,-2]
    q=a*p-r*r*v[:,-1]
    f=q+centre[:,0]
    change=q-p
    speed=np.sqrt((f*f).sum(1)+(change*change).sum(1)/12)
    return speed,omega,error.mean(1),norm(change),norm(f)

def inputs(g,z):
    g=np.asarray(g,dtype=np.float64)
    z=np.asarray(z,dtype=np.float64)
    if (g.ndim!=3 or g.shape[1:]!=(20,3) or not len(g) or z.shape!=(len(g),2,31)
            or not np.isfinite(g).all() or not np.isfinite(z).all()
            or abs(g).max()>1000 or z[:,:,:10].min()<0):
        raise ValueError('invalid observations')
    mu=z[:,:,0]
    phy,w,noise,change,mid=oscillator(g)
    predictions=np.column_stack((mu,phy))
    scale=np.sqrt(.04+(g*g).sum((1,2))/20.)
    v=norm(g)
    d=np.diff(g,axis=1)
    delta=norm(d)
    accel=norm(np.diff(d,axis=1))
    tail=np.maximum(.025+.05*mu,z[:,:,21]-mu)
    feats=[np.log(scale),w,noise/scale,change/scale,mid/scale,norm(g.mean(1))/scale,
           v[:,-1]/scale,v[:,-3:].mean(1)/scale,delta.mean(1)/scale,delta[:,-1]/scale,
           accel.mean(1)/scale,accel[:,-1]/scale,norm(g[:,-1]+2*d[:,-1])/scale,
           ((d[:,-1]*g[:,-1]).sum(1)/(scale**2)),
           abs(mu[:,0]-mu[:,1])/scale,abs(mu[:,0]-phy)/scale,
           np.log1p(phy),phy/scale]
    for i in range(2):
        feats.extend([np.log1p(mu[:,i]),mu[:,i]/scale,tail[:,i]/scale,
                      np.log1p(tail[:,i]),z[:,i,20],z[:,i,1]/scale,z[:,i,2]/scale])
    return np.column_stack(feats).clip(-12,12),predictions,tail

def risk_inputs(x,p,m):
    return np.column_stack((x,np.log1p(m),np.log1p(p.max(1)-p.min(1)),(m-LIMIT)/(.2+m)))

def dense(x,params,which):
    t=lambda k:params[which+'_'+k]
    a=((x-t('mean'))/t('std')).clip(-5,5)
    return np.tanh(a@t('w1')+t('b1'))@t('w2')+t('b2')

def forecast(params,g,z,physics=True,mix=True):
    x,p,t=inputs(g,z)
    weights=dense(x,params,'gate')
    if not physics:weights[:,2]=-1.e6
    weights=np.exp(weights-weights.max(1,keepdims=True))
    weights/=weights.sum(1,keepdims=True)
    if not mix:weights[:]=[1,0,0]
    m=(weights*p).sum(1)
    a=dense(risk_inputs(x,p,m),params,'risk')
    risk=1/(1+np.exp(-a[:,0].clip(-25,25)))
    # The error head predicts E(|y-m|/(.25+m)), separate from P(y>limit).
    learned=np.logaddexp(0,a[:,1])*(.25+m)
    scale=np.maximum(.025+.05*m,.55*t[:,0]+.45*1.6*learned)
    return np.column_stack((m,risk,scale,weights,learned,t[:,0],p[:,2]))

def load_weights():
    ref=json.loads((DOC/'fit.json').read_text())
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()!=ref['sha256']:
        raise RuntimeError('damaged model')
    with np.load(WEIGHTS,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

class Uncertainty:
    """Shrink a tail quantile towards a fixed prior using only settled requests.
    The second estimate captures changes in recent error. No within-request update.
    """
    def __init__(self):
        self.res=deque(maxlen=48)
    def observe(self,mu,scale,truth):
        if (not np.isfinite([mu,scale,truth]).all() or scale<=0 or min(mu,truth)<0):
            raise ValueError('invalid residual')
        self.res.append((truth-mu)/scale)
    def factor(self):
        n=len(self.res)
        if n<8:return 1.
        v=sorted(self.res)[min(n,math.ceil(.90*(n+1)))-1]
        ratio=(24+n*min(2.5,max(.4,v)))/(24+n)
        # Recognise abrupt changes without overreacting to a single peak.
        recent=sum(float(r>1.) for r in list(self.res)[-8:])
        return ratio*(1+.08*max(0.,recent-1))
