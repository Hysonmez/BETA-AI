"""Alternative CPU graph. Same requests, decision thresholds and timestamps."""
from pathlib import Path
import argparse,hashlib
from src.fast19 import FastTeam
from .replay19 import verify,ALL,save,clips,cases,series,DOC,ROOT

def check_bundle():
    digest=verify()
    f=DOC/'fast/bundle.sha256'
    for line in f.read_text().splitlines():
        h,k=line.split('  ',1)
        if hashlib.sha256((ROOT/k).read_bytes()).hexdigest()!=h:raise ValueError(k)
    return digest

def run(out,groups,board):
    digest=check_bundle()
    team=FastTeam()
    out.mkdir(parents=True,exist_ok=False)
    raw={}
    for group in groups:
        for key,*data in cases(group):
            a=series(team,key,*data,clips(group,key,*data))
            raw['v19.'+group+'.'+key]=a
            print('done',group,key,len(a),flush=True)
        s=save(out,raw,board,digest,'fused')['v19.'+group]
        print(group,s['correct'],s['wrong'],s['over20'],s['lead_failures'],s['step95_ms'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--board',default='local')
    p.add_argument('--groups',nargs='+',choices=ALL,default=ALL)
    args=p.parse_args()
    if len(set(args.groups))!=len(args.groups):p.error('duplicate group')
    run(args.out,args.groups,args.board)
