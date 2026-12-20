"""Independent two-sample preparation diagnostic. Not an early authorisation.
Unscheduled streams cannot use the next sample timestamp for a live decision.
"""
import argparse,csv,json,platform,time
from pathlib import Path
import numpy as np
from . import confirm17, flow_refine110
from src.ready110 import Predictor

def histories(item):
    x,ns,start,truth,delay,ix=confirm17.load(item)
    idx,v,y,t,lead=flow_refine110.read(item['key'])
    np.testing.assert_array_equal(ix,idx)
    np.testing.assert_array_equal(x[:,:160,:3],v[:,120:,:3])
    np.testing.assert_allclose(truth,y,atol=2e-5)
    np.testing.assert_allclose(delay,t,atol=1e-5)
    np.testing.assert_allclose(lead,(start[:,:9]-ns[:,79::10])*1e-6,atol=1e-4)
    last=x[:,160:].copy()
    last[:,:,3:]+=v[:,120:121,3:]
    return np.concatenate((v,last),1),ns,start,truth,delay,ix

def choose(net,h,stamp):
    out={}
    for j in range(9):
        begin=time.perf_counter_ns()
        pred=net.infer(h[8+10*j:208+10*j])
        cost=(time.perf_counter_ns()-begin)*1.e-6
        for mode in ('offer','watch'):
            if pred[mode] and mode not in out:
                out[mode]=(j,pred,cost,(stamp[87+10*j]-stamp[79])*1.e-6)
        if len(out)==2:break
    return out

def run(out):
    out.mkdir(exist_ok=False,parents=True)
    net=Predictor()
    rows=[]
    summary={}
    for item in json.loads((confirm17.DATA/'manifest.json').read_text()):
        x,ns,start,y,t,ix=histories(item)
        for mode in ('offer','watch'):
            b=summary.setdefault(item['group']+'_'+mode,dict(n=0,picked=0,
                          exceeded=0,late=0,insufficient=0,on_time_good=0,on_time_bad=0))
            b['n']+=len(ix)
        for i,index in enumerate(ix):
            # No timestamps or outcomes for the target are passed to choose().
            hits=choose(net,x[i],ns[i,:168])
            for mode,(j,pred,cost,offset) in hits.items():
                gap=(start[i,j]-ns[i,87+10*j])*1.e-6
                valid=(gap-cost>=20 and offset+cost<=900 and t[i,j]<=.9000001)
                wrong=y[i,j]>1.5
                b=summary[item['group']+'_'+mode]
                b['picked']+=1
                b['exceeded']+=int(wrong)
                b['late']+=int(offset+cost>900 or t[i,j]>.9000001)
                b['insufficient']+=int(gap-cost<20)
                if valid:b['on_time_bad' if wrong else 'on_time_good']+=1
                rows.append([item['group'],item['key'],int(index),mode,j,pred['mu'],pred['upper'],
                            pred['prob'],cost,offset,gap,y[i,j],t[i,j],int(valid)])
    with (out/'choices.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('group key ix mode slot mu upper probability compute_ms read_ms gap_ms actual wait_s budget_ok'.split())
        w.writerows(rows)
    info=dict(machine=platform.machine(),summary=summary)
    (out/'summary.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    run(p.parse_args().out)
