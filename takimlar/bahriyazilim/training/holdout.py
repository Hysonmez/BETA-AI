"""Frozen independent synthetic stress set. Never import this generator in training."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from algila import CNN

def cases():
    rng=np.random.default_rng(170121)
    y,x=np.indices((288,320))
    for family in ('K1a_golge','K1b_kenar','K1c_cizgi','K2_parlak','K3_los',
                   'K4_kirilma','K5_iz','K6_etiket','K7_kopuk','K8_ince'):
        for i in range(50):
            row=int(rng.integers(115,231))
            base=rng.uniform(170,226)
            a=np.full(y.shape,base)
            ref=(288-row)/18
            if family.startswith(('K1','K6')):ref=None
            if family=='K1a_golge':
                a-=np.clip((y-row+6)/12,0,1)*rng.uniform(15,50)
            elif family in ('K1b_kenar','K1c_cizgi'):
                if family=='K1b_kenar':a[row:]-=rng.uniform(15,38)
                a[row-1:row+2]-=rng.uniform(10,42)
            elif family=='K2_parlak':
                a[row:]-=rng.uniform(4,15)
                a[row-2:row+1]+=rng.uniform(25,65)
            elif family=='K3_los':
                a[row:]-=10
                a[row-2:row+2]-=32
                a*=rng.uniform(.2,.7)
            elif family=='K4_kirilma':
                a-=65*(((x+y+(y>=row)*rng.integers(3,8))//9)%2)
            elif family=='K5_iz':
                a[row:]-=23
                a[row-2:row+2]-=32
                old=row-int(rng.integers(36,92))
                a[old:]-=7
                a[old-1:old+2]-=rng.uniform(15,34)
            elif family=='K6_etiket':
                a[row:row+rng.integers(12,55)]-=rng.uniform(20,65)
            elif family=='K7_kopuk':
                a[row:]-=25
                a[row-10:row]+=rng.normal(25,20,(10,320))
            else:
                w=i%2+1
                a[row:]-=6
                a[row-w+1:row+1]-=35
            a+=rng.normal(0,1.2,a.shape)
            yield family,np.repeat(np.clip(a,0,255).astype(np.uint8)[:,:,None],3,axis=2),ref

def evaluate():
    d=CNN('cpu')
    report={}
    for family,img,ref in cases():
        v=d.measure(img,16)[0]
        st=report.setdefault(family,dict(kare=0,pozitif=ref is not None,olcum=0,
                                         isabet_03cm=0,yanlis_olcum=0))
        st['kare']+=1
        if v is not None:
            st['olcum']+=1
            if ref is None:st['yanlis_olcum']+=1
            elif abs(v-ref)<=.3:st['isabet_03cm']+=1
    return report

if __name__=='__main__':
    print(json.dumps(evaluate(),indent=2))
