"""TI x86 simulator only. Compare heights, not timing. No board claim."""
from pathlib import Path
import json
import sys
import numpy as np
import onnxruntime as ort
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from algila import CNN,locate
from girdi import tensor
opt=ort.SessionOptions()
opt.intra_op_num_threads=opt.inter_op_num_threads=1
cpu=CNN('cpu')
sim=ort.InferenceSession(str(cpu.path),sess_options=opt,providers=['TIDLExecutionProvider','CPUExecutionProvider'],
    provider_options=[{'tidl_tools_path':'/opt/tidl_tools','artifacts_folder':str(root/'model/tidl8')},{}])
sim.disable_fallback()
assert sim.get_providers()[0]=='TIDLExecutionProvider'
out={}
for p in sorted((root/'test-seti'/'yapay').glob('*.npz')):
    with np.load(p) as d:
        rgb=d['rgb']
        labels=d['ref_cm']
        span=float(d['span'])
    errors=[]
    shifts=[]
    missing=0
    for img,label in zip(rgb,labels):
        a=cpu.measure(img,span)[0]
        r=locate(sim.run(None,{'x':tensor(img)})[0])[0]
        b=None if r is None else span*(1-r/192)
        if (a is None)!=(b is None):missing+=1
        if a is not None and b is not None:shifts.append(abs(a-b)*192/span)
        if b is not None and np.isfinite(label):errors.append(abs(b-label))
    out[p.stem]=dict(n=len(rgb),uyusmayan_varlik=missing,ortak=len(shifts),
        bir_satir_icinde=sum(int(x<=1) for x in shifts),mae_cm=float(np.mean(errors)) if errors else None)
print('AQUA_RESULT',json.dumps(out,allow_nan=False),flush=True)
