"""Compare identical frames before and after optical correction, no tracking."""
from pathlib import Path
import argparse
import json
import hashlib
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from algila import CNN
from optik import OpticalCNN
from holdout import cases


def vary():
    """Different background, tilt, blur, contrast and illumination per frame."""
    rng=np.random.default_rng(976031)
    y,x=np.indices((192,160))
    u=x-79.5
    for kind in ('ince_iz','golge_kenari','renkli_golge','parlama','parlama_ve_iz','dusuk_kontrast'):
        for _ in range(64):
            ref=rng.uniform(2.5,13.5)
            d=y-192*(1-ref/16)-u*rng.uniform(-.14,.14)
            light=rng.uniform(118,219)+u*rng.uniform(-.22,.22)+y*rng.uniform(-.09,.09)
            light+=rng.uniform(0,6)*np.sin(x/13+y/22)
            im=light[:,:,None]+rng.normal(0,rng.uniform(.3,3.2),(192,160,3))
            # Tinted casts may be indistinguishable from tinted liquid.
            if kind in ('ince_iz','golge_kenari','renkli_golge'):
                ref=None
                if kind!='ince_iz':
                    attenuation=rng.uniform(.09,.32)
                    if kind=='renkli_golge':
                        attenuation=attenuation*rng.uniform(.6,1.2,3)
                    im*=1-np.clip(d/rng.uniform(1,9)+.5,0,1)[:,:,None]*attenuation
                im-=np.exp(-.5*(d/rng.uniform(.5,2.2))**2)[:,:,None]*rng.uniform(14,58)
            else:
                if kind=='dusuk_kontrast':
                    im-=(d>=0)[:,:,None]*rng.uniform(3,15)
                    im-=np.exp(-.5*(d/rng.uniform(.55,1.5))**2)[:,:,None]*rng.uniform(13,40)
                else:
                    im-=(d>=0)[:,:,None]*np.array([1,.68,.34])*rng.uniform(15,64)
                    im+=np.exp(-.5*((d+rng.uniform(0,3))/rng.uniform(.65,2.5))**2)[:,:,None]*rng.uniform(17,68)
                    if kind=='parlama_ve_iz':
                        mark=rng.integers(14,178)
                        im[mark:mark+rng.integers(1,5)]-=rng.uniform(13,38)
            yield kind, np.rint(im).clip(0,255).astype('uint8'),ref


def blind():
    """New post-freeze trial. Oblique light, cast shadows and glare at two exposures."""
    rng=np.random.default_rng(8380725)
    y,x=np.indices((192,160))
    for kind in ('golge','yansima','normal','renkli_golge'):
        for i in range(64):
            cut=rng.uniform(28,163)
            d=y-cut-rng.uniform(-.08,.08)*(x-80)-1.4*np.sin(x/20)
            ref=(192-cut)/12
            base=rng.uniform(140,200)+12*np.cos((x+y)/56)+rng.normal(0,1.8,(192,160))
            image=base[:,:,None]*rng.uniform(.92,1.06,3)
            if kind in ('golge','renkli_golge'):
                ref=None
                cast=rng.uniform(.10,.3)
                if kind=='renkli_golge':cast=cast*rng.uniform(.55,1.4,3)
                image*=1-cast/(1+np.exp(-d[:,:,None]/rng.uniform(.5,4)))
                image-=rng.uniform(6,45)*np.exp(-.5*((d-rng.uniform(-6,6))/1.3)**2)[:,:,None]
            else:
                image-=(d>=0)[:,:,None]*rng.uniform(17,48)*np.array([1,.6,.45])
                if kind=='yansima':
                    image+=rng.uniform(19,66)*np.exp(-.5*((d+1.6)/1.5)**2)[:,:,None]
                    image-=rng.uniform(15,35)*(abs(y-rng.integers(12,179))<2)[:,:,None]
            image*=.75 if i%2 else 1.12
            yield kind,np.rint(image).clip(0,255).astype('uint8'),ref


def evaluate(name,source,tolerance,mode):
    # Separate sessions avoid state shared between two TI execution providers.
    images=list(source)
    digest=hashlib.sha256()
    for _,img,_ in images:
        digest.update(img.tobytes())
    report=dict(set=name,tol_cm=tolerance,sha256=digest.hexdigest(),engine=mode)
    for version,cls in [('v51',CNN),('v52',OpticalCNN)]:
        net=cls(mode)
        groups={}
        for kind,img,ref in images:
            v,_,_=net.measure(img,16)
            stat=groups.setdefault(kind,dict(frames=0,visible=0,read=0,hits=0,false_read=0))
            stat['frames']+=1
            stat['visible']+=int(ref is not None)
            stat['read']+=int(v is not None)
            if v is not None:
                if ref is None:stat['false_read']+=1
                elif abs(v-ref)<=tolerance:stat['hits']+=1
        if net.calls!=len(images):raise RuntimeError('Çağrı kaybı')
        report[version]=dict(calls=net.calls,groups=groups)
        del net
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--motor',choices=['cpu','tidl8'],default='cpu')
    a=p.parse_args()
    r=[evaluate('previous',cases(),.3,a.motor),evaluate('varied',vary(),.5,a.motor),
       evaluate('postfreeze',blind(),.5,a.motor)]
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
