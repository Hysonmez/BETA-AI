"""Times and probes for the distilled network. This is not the recurrent teacher."""
import argparse,json,hashlib,time
import numpy as np
import onnxruntime as ort
from .evaluate09 import UNSEEN,segment,COUNTS,ROOT,load,measure,summarize
from .task import encode

class Student:
    def __init__(self,motor='cpu'):
        if motor not in ('cpu','tidl8','tidl16'):raise ValueError('provider')
        self.motor=motor
        self.cfg=json.loads((ROOT/'model/choice09.json').read_text())
        options=ort.SessionOptions()
        options.intra_op_num_threads=options.inter_op_num_threads=1
        providers=['CPUExecutionProvider']
        args=[{}]
        if motor!='cpu':
            path=ROOT/'model'/('student-'+motor)
            if 'TIDLExecutionProvider' not in ort.get_available_providers() or not list(path.glob('*_net.bin')):
                raise RuntimeError('TI unavailable')
            providers.insert(0,'TIDLExecutionProvider')
            args.insert(0,dict(artifacts_folder=str(path),debug_level=0))
        self.net=ort.InferenceSession(str(ROOT/'model/student09.onnx'),sess_options=options,
                                      providers=providers,provider_options=args)
        self.net.disable_fallback()
        if self.net.get_providers()[0]!=providers[0]:raise RuntimeError('provider fallback')

    @staticmethod
    def prepare(g):
        x,s=encode(g)
        x=np.maximum(np.concatenate((x,-x),-1),0)*16
        return np.broadcast_to(x[None,:,None,None],(1,188,4,4)).copy(),float(s[0])

    def run(self,x):
        logits=self.net.run(None,{'x':x})[0]
        if logits.shape!=(1,12,4,4) or not np.isfinite(logits).all():raise RuntimeError('output')
        return np.logaddexp(0,logits[0,:10,0,0])

    def scores(self,g):
        x,s=self.prepare(g)
        return self.run(x)*s,s

def bench(motor,out):
    model=Student(motor)
    root=ROOT/'test-seti'
    records=[(k,load(root,k)) for k in COUNTS]+[('later-'+k,segment(root,k)) for k in UNSEEN]
    histories=np.concatenate([r[2][:,:20] for k,r in records])
    inputs=[model.prepare(h)[0] for h in histories[np.linspace(0,len(histories)-1,256,dtype=int)]]
    for x in inputs[:10]:model.run(x)
    probes=[];times=[]
    for x in inputs:
        start=time.perf_counter_ns()
        y=model.run(x)
        times.append((time.perf_counter_ns()-start)*1e-6)
        probes.append(y.tolist())
    rows=[]
    for k,r in records:
        rows+=measure(model,k,r)
        print(k,len(rows),flush=True)
    result=dict(motor=motor,providers=model.net.get_providers(),probes=probes,
                probe_sha256=hashlib.sha256(np.asarray(inputs).tobytes()).hexdigest(),
                raw_p95=float(np.percentile(times,95)),request_p95=float(np.percentile([r['ms'] for r in rows],95)),
                slots=[r['slot'] for r in rows],gain=summarize(rows)['gain'])
    with open(out,'x') as f:json.dump(result,f,allow_nan=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('motor');p.add_argument('out')
    a=p.parse_args()
    bench(a.motor,a.out)
