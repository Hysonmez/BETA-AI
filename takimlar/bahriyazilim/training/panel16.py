"""Build the self-contained, read-only offline evidence explorer."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from .replay16 import ROOT,ALL,streams

DOC=ROOT/'docs/v16'
def read(name):
    return json.loads((DOC/name).read_text())

def table(name):
    with (DOC/(name+'.csv')).open() as h:return list(csv.DictReader(h))

def points(z):
    ans={}
    for group in ALL:
        tracks=[]
        for key,ix,g,y,t in streams(group):
            a=z['gru.'+group+'.'+key]
            b=z['stop.'+group+'.'+key]
            for i,x in enumerate(ix):
                obs=[]
                for v in (a[i],b[i]):
                    j=int(v[1])
                    if v[0]!=x or abs(v[6]-y[i,j])>1.e-5:raise ValueError('trace')
                    obs.append([j,int(v[2]),float(v[3]),float(v[4]),float(v[9])])
                tracks.append([key,int(x),y[i].tolist(),(t[i]*1000.).tolist(),*obs])
        ans[group]=tracks
    return ans

def generate(dest):
    with np.load(DOC/'board/trace.npz',allow_pickle=False) as z:d=points(z)
    summary={k:{} for k in ALL}
    for r in table('groups'):
        if r['protocol']=='normal' and r['group'] in ALL:summary[r['group']][r['mode']]=r
    intervals={r['group']:r for r in table('paired') if r['rival']=='gru' and r['protocol']=='normal'}
    out=dict(data=d,stats=summary,interval=intervals)
    payload=json.dumps(out,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    if '</' in payload:raise ValueError('invalid source')
    src=(ROOT/'web/rapor16.html').read_text()
    dest.write_text(src.replace('/* DATA */null',payload))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'STABIL-V16.html')
    generate(p.parse_args().out)
