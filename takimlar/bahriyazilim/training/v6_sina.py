"""Reproducible secondary diagnostics. Physical accuracy requires external labels."""
import json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dalga import profile,Motion,X
from saglik import Camera
from pompa import Pump
from ongoru_egit import validate


def waves():
    # Equal mean level for both estimators isolates the cost of a horizontal surface.
    rng=np.random.default_rng(17701)
    errors=[]; seen=0; correct=0
    y,x=np.mgrid[:192,:160]
    for run in range(24):
        motion=Motion()
        rise=run%2
        for k in range(50):
            t=k/5
            mid=106-t*rise*2
            slope=2.8*np.sin(t*3+run)
            height=mid+(x-79.5)*slope/16
            rgb=125+32*(y>=height)+rng.normal(0,6,y.shape)
            rgb[:,(run%10)*16:(run%10+1)*16]+=30*(y[:,:(16)]>mid+7)
            im=np.repeat(rgb.clip(0,255).astype('uint8')[:,:,None],3,axis=2)
            target=(1-(mid+X*slope)/192)*15
            center=float((1-mid/192)*15)
            p=profile(im,15,center)
            state=motion.update(t,p)
            pred=np.full(10,center)
            if p['available']:
                seen+=1
                pred=p['center']+X*p['delta']/9
            errors.append([np.abs(target-center).mean(),np.abs(target-pred).mean()])
        correct+=int(state==('yalpa ve yükseliş' if rise else 'yalpa'))
    return dict(frames=len(errors),profiled=seen,end_state_ok=correct,sequences=24,
                mae_cm=np.mean(errors,axis=0).round(5).tolist())


def faults():
    times={}
    rng=np.random.default_rng(9407)
    a=rng.integers(40,200,(192,160,3),dtype=np.uint8)
    for name,b in [('donma',a),('karanlik',a*0),('parlama',a*0+255),
                   ('odak',a*0+125),('kayma',np.roll(a,8,axis=0))]:
        cam=Camera()
        cam.check(a,0)
        for i in range(1,21):
            issue=cam.check(b,i/5)
            if issue:
                times[name]=[i/5,issue]
                break
    cam=Camera()
    times['normal_hata']=sum(bool(cam.check(a+i%10,i/5)) for i in range(150))
    return times


if __name__=='__main__':
    print(json.dumps(dict(dalga=waves(),kamera=faults(),ongoru=validate(),aralikli=validate(True)),indent=2,ensure_ascii=False))
