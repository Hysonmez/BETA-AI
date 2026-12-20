"""Render a fully offline comparison from CPU replays."""
import json
from .eval14 import datasets,GROUPS,ROOT

def render(folder):
    records={}
    for k in GROUPS:
        rows=json.loads((folder/(k+'.json')).read_text())
        values=[]
        for key,ix,G,Y,T in datasets(k):
            for i,idx in enumerate(ix):
                r=rows[len(values)]
                assert key==r['source'] and idx==r['index']
                def pick(name):
                    d=r['methods'][name]
                    return [d['j'],d['approve'],round(d['estimate'],4),round(d['upper'],4),round(d['delay']*1000,2)]
                h=r['methods']['hybrid']
                values.append([key,i+1,[float(z) for z in Y[i]],pick('gru'),pick('hybrid'),round(h['p']*100,3),r['feasible']])
        assert len(rows)==len(values)
        records[k]=values
    payload=json.dumps(records,separators=(',',':'),allow_nan=False)
    template=(ROOT/'web/compare14.html').read_text()
    return template.replace('/*DATA14*/null',payload)
if __name__=='__main__':
    (ROOT/'STABIL-V14.html').write_text(render(ROOT/'run/eval14'))
