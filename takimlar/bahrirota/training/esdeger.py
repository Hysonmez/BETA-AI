"""Same tensor for CPU and TIDL. Desktop simulation never supplies board evidence."""
import argparse,json,sys,platform
from pathlib import Path
import numpy as np
import onnxruntime as ort
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from algila import CNN,locate
from girdi import tensor
from holdout import cases

def frames(paths):
    for p in paths:
        with np.load(p,allow_pickle=False) as d:
            dry=d['su_yok'] if 'su_yok' in d else np.zeros(len(d['t']),bool)
            for rgb,y,empty in zip(d['rgb'],d['ref_cm'],dry):
                yield p.stem,rgb,float(y),bool(empty),float(d['span']),.5

def compare(cpu,accelerator,images):
    n=diff=0
    shifts=[]
    logits=[]
    timings=[]
    groups={}
    for family,rgb,ref,dry,span,tol in images:
        x=tensor(rgb)
        a=cpu.infer(x)
        b=accelerator.infer(x)
        timings.append((cpu.ms,accelerator.ms))
        logits.append(float(np.max(np.abs(a-b))))
        u,v=locate(a)[0],locate(b)[0]
        row=groups.setdefault(family,dict(kare=0,gorunur=0,susuz=0,kapali=0,
            cpu_isabet=0,alt_isabet=0,cpu_sahte=0,alt_sahte=0,uyusmayan_varlik=0))
        row['kare']+=1
        row['uyusmayan_varlik']+=int((u is None)!=(v is None))
        if dry:
            row['susuz']+=1
            row['cpu_sahte']+=int(u is not None)
            row['alt_sahte']+=int(v is not None)
        elif np.isfinite(ref):
            row['gorunur']+=1
            for name,y in [('cpu',u),('alt',v)]:
                row[name+'_isabet']+=int(y is not None and abs((1-y/192)*span-ref)<=tol)
        else:
            row['kapali']+=1
        n+=1
        diff+=int((u is None)!=(v is None))
        if u is not None and v is not None:shifts.append(abs(u-v))
    if not n:raise ValueError('Boş karşılaştırma')
    out=dict(kare=n,uyusmayan_varlik=diff,ortak=len(shifts),bir_satir_icinde=sum(int(t<=1) for t in shifts),
             en_buyuk_satir_farki=max(shifts,default=None),en_buyuk_logit_farki=max(logits))
    for row in groups.values():
        row['isabet_farki']=row['alt_isabet']-row['cpu_isabet']
        row['sahte_farki']=row['alt_sahte']-row['cpu_sahte']
    count=sum(r['gorunur'] for r in groups.values())
    out['aileler']=groups
    out['gorunur']=count
    out['isabet_farki_puan']=100*sum(r['isabet_farki'] for r in groups.values())/count if count else None
    if accelerator.mode=='tidl8' and n>=320:
        out['son_300_cnn_ms_p50_p95']=dict(zip(('cpu','tidl8'),np.percentile(timings[-300:],[50,95],axis=0).T.tolist()))
    return out

class Simulator:
    mode='simulator'
    ms=None
    def __init__(self,cpu):
        if platform.machine()!='x86_64' or 'TIDLExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('TI x86 öykünüm ortamı gerekli')
        so=ort.SessionOptions()
        so.intra_op_num_threads=so.inter_op_num_threads=1
        self.net=ort.InferenceSession(str(cpu.path),sess_options=so,
            providers=['TIDLExecutionProvider','CPUExecutionProvider'],
            provider_options=[dict(tidl_tools_path='/opt/tidl_tools',artifacts_folder=str(ROOT/'model/tidl8')),{}])
        self.net.disable_fallback()
        if self.net.get_providers()[0]!='TIDLExecutionProvider':raise RuntimeError('TIDL oturumu açılamadı')
    def infer(self,x):
        return self.net.run(None,{'x':x})[0]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--simulator',action='store_true')
    p.add_argument('--out',type=Path,default=Path('esdeger.json'))
    a=p.parse_args()
    cpu=CNN('cpu')
    alt=Simulator(cpu) if a.simulator else CNN('tidl8')
    report=dict(motor=alt.mode,mimari=platform.machine(),ort=ort.__version__)
    test=ROOT/'test-seti'
    for group,folder in [('yapay',test/'yapay'),('test',test)]:
        paths=sorted(folder.glob('*.npz'))
        if paths:report[group]=compare(cpu,alt,frames(paths))
    report['zorlayici']=compare(cpu,alt,((key,img,ref,ref is None,16,.3) for key,img,ref in cases()))
    report['tidl_dogrulanan_cagri']=0 if a.simulator else alt.calls
    s,h=report['yapay'],report['zorlayici']
    report['uyum_hedefi']=(s['kare']==320 and s['uyusmayan_varlik']==0 and
                            s['bir_satir_icinde']==s['ortak']==310 and h['uyusmayan_varlik']<=.05*h['kare'])
    if 'test' in report:
        delta=report['test']['isabet_farki_puan']
        report['test_isabet_hedefi']=delta is not None and abs(delta)<=2
        report['uyum_hedefi'] &= report['test_isabet_hedefi']
    text=json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)
    a.out.write_text(text+'\n')
    print(text)
    if not report['uyum_hedefi']:raise SystemExit(2)

if __name__=='__main__':main()
