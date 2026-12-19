"""Feed the detector pixels only, then compare the local profile to a flat overlay."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aqua import Detector
from dogrulama import BoundaryTracker
from dalga import profile,Motion,X


def run(mode):
    rng=np.random.default_rng(601)
    model=Detector(mode)
    y,x=np.mgrid[:192,:160]
    errors=[]
    profiled=correct=0
    for j in range(20):
        tracker=BoundaryTracker(12)
        motion=Motion()
        for i in range(55):
            t=i/5
            mid=112-(j%2)*t*2.5
            slope=(1.5+.17*(j%10))*np.sin(t*3.3+j)
            line=mid+slope*(x-79.5)/16+np.sin(t+x*.07)
            image=np.repeat((210+x//20+y//30)[:,:,None],3,axis=2)
            image[y>=line]-=[90,43,19]
            image[abs(y-line)<1]-=19
            image[:,120:131]+=11
            image=(image+rng.normal(0,2,image.shape)).clip(0,255).astype(np.uint8)
            r=tracker.update(t,*model.measure(image,16))
            p=profile(image,16,r['cm'])
            state=motion.update(t,p)
            if r['cm'] is None:continue
            reference=(1-(mid+slope*X)/192)*16
            pred=np.full(10,r['cm'])
            if p and p['available']:
                profiled+=1
                pred=p['center']+X*p['delta']/9
            errors.append([np.abs(reference-r['cm']).mean(),np.abs(reference-pred).mean()])
        correct+=int(state==('yalpa ve yükseliş' if j%2 else 'yalpa'))
    return dict(mode=mode,frames=model.calls,read=len(errors),profiled=profiled,
                final_correct=correct,sequences=20,mae_cm=np.mean(errors,0).round(5).tolist())


if __name__=='__main__':
    print(json.dumps(run(sys.argv[1] if len(sys.argv)>1 else 'cpu'),indent=2))
