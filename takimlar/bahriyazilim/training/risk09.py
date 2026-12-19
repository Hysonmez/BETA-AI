"""Descriptive budget sweep on frozen timings. No threshold optimization."""
from src.evaluate09 import ROOT, np, json
from src.budget09 import rate_limit
def sweep(a,b,bounds):
    rows=[]
    for angle in [.05,.10,.15,.25,.5,1,1.5,2,3,4,5]:
        cap=rate_limit(angle,1)
        valid=b<=cap
        accepted=bounds<=cap
        wrong=accepted&~valid
        rows.append(dict(angle=angle,limit=cap,now=int(sum(a<=cap)),possible=int(sum(valid)),
            accepted=int(sum(accepted)),wrong=int(sum(wrong)),lost=int(sum(~accepted&valid)),
            success=int(sum(accepted&valid)),risk=float(wrong.sum()/accepted.sum()) if accepted.any() else None))
    return rows
def cross(rows,metric):
    triples=[]
    for t in range(1,6):
        p=[r for r in rows if r['trip']==t and r['gru'][metric]>=0 and r['now'][metric]>=0]
        triples.append([sum(r[k][metric] for r in p) for k in ['now','gru']])
    # Enumerate every ordered cluster bootstrap sample of size five.
    data=np.array(triples)
    r=np.indices([5]*5).reshape(5,-1).T
    aa,bb=data[r].sum(1).T
    return np.percentile(100*(1-bb/aa),[2.5,97.5]).tolist()
def main():
    a=json.loads((ROOT/'docs/external09.json').read_text())['rows']
    b=json.loads((ROOT/'docs/card09/kararlar.json').read_text())['rows'][1686:]
    h=[np.array([r[k]['speed'] for r in a]) for k in ('now','gru')]+[np.array([r['bound'] for r in a])]
    c=[np.array([r[k] for r in b]) for k in ('first','measured','upper')]
    out=dict(canoe=sweep(*c),h2=sweep(*h),ci={k:cross(a,k) for k in ('speed','imu2','imu3','yaw','dvl')})
    print(out['ci'])
    for v in out['h2'][2:9]:print(v)
    (ROOT/'docs/risk09.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
