"""Deployment boundary. GRU stays in control. Optional research advice is read-only."""
import numpy as np
from .mission10 import Planner
from .predict09 import Candidate
from .model14 import Net, single
from .policy14 import Policy

TEXT={'oner':'ÖLÇ','temkinli':'ÇEKİMSER','bekle':'BEKLE'}

def inputs():
    # Deterministic synthetic self-checks, independent of all voyage labels.
    t=np.arange(20,dtype='f')*.1
    for a,f in ((.04,.4),(.6,.9),(1.,2.),(1.5,.5),(4.,1.),(8.,2.),(16.,.2),(30.,1.2)):
        u=2*np.pi*t*f
        yield single(a*np.stack((np.sin(u),np.cos(.5*u),np.sin(.3*u)),1))[0]

def diagnose(engine):
    cpu=Net()
    other=Net(engine)
    x=list(inputs())
    ref=np.stack([cpu.infer(a).copy() for a in x])
    actual=np.stack([other.infer(a).copy() for a in x])
    diff=abs(ref-actual)
    distinct=len(np.unique(actual,axis=0))
    # A successful self-test alone cannot change the selected deployment engine.
    passed=bool(distinct==len(x) and diff.max()<=.1 and diff.mean()<=.02)
    return dict(engine=engine,n=len(x),distinct=distinct,mae=float(diff.mean()),
                maximum=float(diff.max()),passed=passed,selected='cpu')

class Advice:
    """No engine override, no actuation and no use of ground truth at decision time."""
    def __init__(self,shadow=False):
        net=Candidate()
        self.primary=Planner(net)
        self.shadow=Policy(Net(),net) if shadow else None

    def reset(self):
        self.primary.reset()
        if self.shadow is not None:
            self.shadow.reset()

    def push(self,t,g,rms,request=None):
        actual=self.primary.push(t,g,rms,request)
        result=dict(state=actual['state'],action=TEXT.get(actual.get('decision')),
                    primary=actual)
        if self.shadow is not None:
            result['experimental']=self.shadow.push(t,g,rms,request)
        return result

if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser()
    p.add_argument('engine',choices=('cpu','tidl16','tidl8'))
    a=p.parse_args()
    try:
        result=diagnose(a.engine)
    except (ValueError,RuntimeError,OSError) as exc:
        result=dict(engine=a.engine,passed=False,reason=str(exc),selected='cpu')
    print(json.dumps(result,allow_nan=False),flush=True)
    if not result['passed']:
        raise SystemExit(2)
