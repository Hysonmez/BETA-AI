"""Offline V2.1 calibration results. All counters are computed from frozen CSV rows."""
from .check21 import records,key,PROFILES,SIX,DOC,ROOT,verify
import json,csv
def make():
    folder=DOC/'replay'
    verify(folder)
    allrows=[{key(r):r for r in records(folder/p) if r['group'] in SIX} for p in PROFILES]
    data={}
    for k,r in allrows[0].items():
        def status(y,g):
            return 0 if y=='0' else 1 if g=='1' else -1
        flags=[status(r['old_yes'],r['old_ok'])]+[status(a[k]['yes'],a[k]['ok']) for a in allrows]
        data.setdefault(k[0],[]).append([r['key'],int(r['closed']),int(r['n_mild']),int(r['n_rough']),
            round(float(r['bias_mild']),5),round(float(r['bias_rough']),5),int(r['reachable']),flags])
    with (DOC/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('group profile requests reachable correct wrong missed'.split())
        for name,rows in data.items():
            for j,mode in enumerate(('v20',*PROFILES)):
                yes=sum(r[7][j]==1 for r in rows)
                err=sum(r[7][j]<0 for r in rows)
                reachable=sum(r[6] for r in rows)
                w.writerow([name,mode,len(rows),reachable,yes,err,reachable-yes])
    html=(ROOT/'training/panel_v21.template').read_text()
    (ROOT/'STABIL-V21.html').write_text(html.replace('__RESULTS__',json.dumps(data,separators=(',',':'))))
if __name__=='__main__':make()
