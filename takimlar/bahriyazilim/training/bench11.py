"""Benchmark the same ONNX graph, requests and engine in serial and packed mode."""
import argparse,hashlib,json,platform,time
import numpy as np
from pathlib import Path
from src.task import ROOT
from src.student09 import Student
from src.parallel11 import replay,infer_many
from src.quality11 import Scorer,transform,pack,features
from src.evaluate10 import COUNTS, UNSEEN, load, segment
from .score11 import read,GROUPS


def elapsed(start):
    return (time.perf_counter_ns()-start)*1.e-6


def benchmark_student(engine):
    student=Student(engine)
    root=ROOT/'test-seti'
    streams=[load(root,k) for k in COUNTS]+[segment(root,k) for k in UNSEEN]
    histories=np.concatenate([s[2] for s in streams])
    y=np.concatenate([s[3][:,:10] for s in streams]).astype(float)
    probes=histories[np.linspace(0,len(histories)-1,256,dtype=int),:20]
    for i in range(10):
        student.scores(probes[i])
        infer_many(student,probes[i:i+16])
    results={}
    for packed in (False, True):
        begin=time.perf_counter_ns()
        slots,calls,windows=replay(student,histories,packed=packed)
        ms=elapsed(begin)
        value=y[np.arange(len(y)),slots]
        results['packed' if packed else 'serial']=dict(ms=ms,calls=calls,windows=windows,
            gain=100.*float(1.-value.mean()/y[:,0].mean()),slots=slots.tolist())
    seq=np.stack([student.scores(g)[0] for g in probes])
    par=np.concatenate([infer_many(student,b)[0] for b in np.split(probes,16)])
    if engine=='tidl16':
        check=Student('cpu')
        audit={}
        begin=time.perf_counter_ns()
        slots,calls,windows=replay(student,histories,check=check,audit=audit)
        results['hybrid']=dict(ms=elapsed(begin),calls=calls,windows=windows,slots=slots.tolist(),**audit)
    results.update(histories_sha256=hashlib.sha256(histories.tobytes()).hexdigest(),
        test_requests=len(y),probe_max=float(abs(seq-par).max()),
        flips=int(np.sum(np.array(results['serial']['slots'])!=results['packed']['slots'])),
        throughput_ratio=results['serial']['ms']/results['packed']['ms'],
        providers=student.net.get_providers())
    return results


def benchmark_quality(engine):
    net=Scorer(engine)
    requests=[(t,v,g) for i in GROUPS['confirm'] for _,t,v,g,err,total in read(i)]
    inputs=[pack(transform(features(v,g),net.cfg['scale'])) for t,v,g in requests]
    for x in inputs[:20]:
        net.infer(x)
    timings={k:[] for k in ('kernel','with_preprocessing','one_call_per_packet')}
    serial=[]
    packed=[]
    for (t,v,g),x in zip(requests,inputs):
        start=time.perf_counter_ns()
        score=net.infer(x)[:len(t)]
        timings['kernel'].append(elapsed(start))
        start=time.perf_counter_ns()
        action=net.choose(t,v,g)
        timings['with_preprocessing'].append(elapsed(start))
        if action.index!=int(score.argmin()):
            raise RuntimeError('nonrepeatable ranking')
        start=time.perf_counter_ns()
        z=transform(features(v,g),net.cfg['scale'])
        single=[float(net.infer(pack(z[j:j+1]))[0]) for j in range(len(t))]
        timings['one_call_per_packet'].append(elapsed(start))
        serial.append(int(np.argmin(single)))
        packed.append(action.index)
    latency={k:dict(p50=float(np.median(v)),p95=float(np.percentile(v,95)),
                mean=float(np.mean(v))) for k,v in timings.items()}
    return dict(input_sha256=hashlib.sha256(np.asarray(inputs).tobytes()).hexdigest(),
        providers=net.net.get_providers(),timings_ms=latency,requests=len(inputs),
        packets=sum(len(t) for t,_,_ in requests),flips=sum(a!=b for a,b in zip(serial,packed)),
        choices=packed,throughput_ratio=sum(timings['one_call_per_packet'])/sum(timings['with_preprocessing']))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['quality','student'])
    p.add_argument('engine',choices=['cpu','tidl16','tidl8'])
    p.add_argument('--out',type=Path,default=ROOT/'run')
    a=p.parse_args()
    fn=benchmark_student if a.model=='student' else benchmark_quality
    report=fn(a.engine)
    report.update(machine=platform.machine(),engine=a.engine,model=a.model,scope='offline_replay')
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/f'bench11-{a.model}-{a.engine}.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    print({k:v for k,v in report.items() if k not in ('serial','packed','choices','hybrid')})
    if a.model=='student':
        print('serial vs packed',[(report[k]['calls'],report[k]['ms'],report[k]['gain']) for k in ('serial','packed')])
