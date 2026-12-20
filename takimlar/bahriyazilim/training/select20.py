"""Choose models using calibration only, before the new voyage."""
from pathlib import Path
import argparse, hashlib, json, shutil
from src.upgrade20 import ROOT

def select(paths,out):
    reports=[]
    for k,src in zip(('initial','pohang','sea'),paths,strict=True):
        fit=json.loads((src/'fit.json').read_text())
        cal=json.loads((src/'calibration.json').read_text())
        pol=json.loads((src/'policy.json').read_text())
        if hashlib.sha256((src/'transition.onnx').read_bytes()).hexdigest()!=pol['sha256'] or pol['sha256']!=fit['sha256']:
            raise ValueError('model data mismatch')
        reports.append(dict(name=k,sha256=pol['sha256'],
            histories=sum(x['kept'] for x in fit['fit'].values()),
            transitions=sum(x['kept_transitions'] for x in fit['fit'].values()),
            dev=[min(x['dev_loss']) for x in fit['runs']],brier=cal['brier'],cutoff=pol['cutoff']))
    win=min((i for i,q in enumerate(reports) if q['cutoff'] is not None),
            key=lambda i:reports[i]['brier']['mix'])
    out.mkdir(exist_ok=True,parents=True)
    for file in ('fit.json','policy.json','calibration.json','transition.onnx'):
        shutil.copyfile(paths[win]/file,out/file)
    r=dict(chosen=reports[win]['name'],candidates=reports)
    (out/'selection.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',nargs=3,type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    select(a.paths,a.out)
