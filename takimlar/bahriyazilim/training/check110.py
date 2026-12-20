"""Paired CPU validation for all STABIL 1.10 policies. Run in the team directory."""
import argparse,csv,hashlib,io,json,tempfile
from pathlib import Path
import numpy as np
from .replay110 import ALL,ROOT,DOC,COLS,verify,run,stats,cases

def read(p):
    return json.loads(p.read_text())

def require(test,message):
    if not test:raise ValueError(message)

def parity(a,b):
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),'bad trace')
    hard=[0,1,2,5,6,7,8,10,11,20,24,27,28,29,30,35,38,39,42,43,47]
    soft=[i for i in range(len(COLS)) if i not in hard+[9,25,26,37]]
    np.testing.assert_array_equal(a[:,hard],b[:,hard])
    np.testing.assert_allclose(a[:,soft],b[:,soft],atol=.0002,rtol=.0002)

def collect(traces,previous,ancient):
    csvfile=io.StringIO()
    out=csv.writer(csvfile,lineterminator='\n')
    out.writerow(['group','n','reachable','selected_ok','correct18','wrong18','correct19',
        'wrong19','correct110','wrong110','late110','added_correct','lost_correct',
        'prevented_wrong','new_wrong','gain_percent','over20_last','offers_over20'])
    for group in ALL:
        suffix=['.'+group+'.'+k for k,*_ in cases(group)]
        a,b,c=[np.concatenate([d[v+key] for key in suffix]) for d,v in
               ((traces,'v110'),(previous,'v19'),(ancient,'v18'))]
        j=[0,1,5,6,7]
        np.testing.assert_array_equal(a[:,j],b[:,j])
        np.testing.assert_array_equal(a[:,j],c[:,j])
        yes,old,first=[x[:,2]==1 for x in (a,b,c)]
        ok=(a[:,6]<=1.5)&(a[:,7]<=.9000001)
        s=stats(a)
        out.writerow([group,len(a),s['reachable'],s['selected_ok'],sum(first&ok),sum(first&~ok),
            sum(old&ok),sum(old&~ok),s['correct'],s['wrong'],s['late'],sum(yes&~old&ok),
            sum(~yes&old&ok),sum(~yes&old&~ok),sum(yes&~old&~ok),round(s['gain'],7),
            s['over20'],sum(yes&(a[:,37]>20))])
    return csvfile.getvalue()

def check(folder,write=False,local=False):
    lock=verify()
    for line in (DOC/'realtime.sha256').read_text().splitlines():
        sha,name=line.split('  ',1)
        require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha,name)
    meta=read(folder/'metrics.json')
    require(meta['lock']==lock and meta['columns']==COLS and meta['engine']=='CPUExecutionProvider','engine')
    if not local:require(meta['machine']=='aarch64' and meta['board']=='O1-11','unexpected device')
    with (np.load(folder/'trace.npz',allow_pickle=False) as data,
          np.load(ROOT/'docs/v19/board/trace.npz',allow_pickle=False) as old,
          np.load(ROOT/'docs/v18/board/trace.npz',allow_pickle=False) as before,
          np.load(DOC/'local/trace.npz',allow_pickle=False) as cpu):
        table=collect(data,old,before)
        dest=DOC/('local-comparisons.csv' if local else 'comparisons.csv')
        if write:dest.write_text(table)
        # New runs can have different processor timings in the last two columns.
        stable=lambda text:[line.rsplit(',',2)[0] for line in text.splitlines()]
        if folder not in (DOC/'local',DOC/'board'):
            require(stable(table)==stable(dest.read_text()),'paired results differ')
        else:require(table==dest.read_text(),'paired decisions differ')
        found=set()
        totals=np.zeros(4,dtype=int)
        prior={}
        for group in ALL:
            rows=[]
            for k,ix,g,y,t in cases(group):
                name='v110.'+group+'.'+k
                a=data[name]
                parity(a,cpu[name])
                found.add(name)
                j=a[:,1].astype(int)
                require(np.all((a[:,1]==j)&(j>=0)&(j<=8)),'invalid slot')
                idx=np.arange(len(a))
                np.testing.assert_array_equal(a[:,[0,5,6,7]],np.c_[ix,y[:,0],y[idx,j],t[idx,j]])
                np.testing.assert_array_equal(a[:,28],((y[:,:9]<=1.5)&(t[:,:9]<=.9000001)).any(1))
                require(not np.any((a[:,2]>0)&(a[:,4]>1.50)),'margin')
                if group=='prior':
                    prior.update({(k,int(r[0])):r for r in a})
                rows.append(a)
            a=np.concatenate(rows)
            s=stats(a)
            for key,val in s.items():
                np.testing.assert_allclose(meta['summary']['v110.'+group][key],val,rtol=1e-6)
            totals+=np.array([s['n'],s['correct'],s['wrong'],s['late']])
            if group=='legacy' and not local:
                official=read(folder/'v110-durum.json')
                require(official['durum']=='basarili','official')
                np.testing.assert_allclose(s['gain'],official['sonuc']['metrik_degeri'])
                with np.load(folder/'official.npz',allow_pickle=False) as z:parity(a,z['decisions'])
        require(set(data.files)==found and totals[0]==12496,'coverage')
    if not local:
        for part in ['handoff','handoff2','handoff3']:
            summary=read(DOC/part/'summary.json')
            events=read(DOC/part/'events.json')
            require({(r['key'],r['ix']) for r in events}==set(prior) and len(events)==173,'handoff count')
            require(summary['lock']==lock and summary['machine']=='aarch64' and
                    summary['mode']=='joined','handoff setup')
            for e in events:
                v=prior[e['key'],e['ix']]
                require(e['slot']==v[1] and (e['decision']=='oner')==bool(v[2]),'handoff parity')
                np.testing.assert_allclose(e['actual'],v[6],atol=.00003)
                if e['delivered']:
                    require(v[2] and e['state']=='selected' and e['actual']<=1.5 and
                            e['lead_ms']-e['through_ms']>=20 and e['delay_ms']<=900.0001,'invalid release')
            require(sum(e['delivered'] for e in events)==summary['counts']['correct']==2,'early count')
        for name in ('buffer/summary.json','window/summary.json'):
            require(read(folder/name)==read(DOC/name),'window parity '+name)
        require(read(folder/'window/profile.json')['delivered']==16,'rolling window result')
        require(read(DOC/'shifts/summary.json')['lock']==lock,'phase drift')
        joint=read(folder/'joint/summary.json')
        require(joint['lock']==lock and not joint['closed_invalid'] and not joint['early_invalid'],'integrated timings')
        with (folder/'joint/events.csv').open() as f:events=list(csv.DictReader(f))
        require(len(events)==joint['n']==173,'integrated coverage')
        A={(e['key'],int(e['ix'])) for e in events if e['early']=='True'}
        B={(e['key'],int(e['ix'])) for e in events if e['recorded']=='True'}
        require((len(A),len(B),len(A&B),len(A|B))==
                tuple(joint[k] for k in ('early','recorded','both','unique')),'overlap')
        for e in events:
            v=prior[e['key'],int(e['ix'])]
            require(int(e['slot'])==v[1] and bool(v[2])==(e['decision']=='oner'),'integrated timing')
            if e['recorded']=='True':
                require(float(e['recorded_ms'])<=900 and max(float(e['rms100']),float(e['rms10']))<=1.5,'buffer')

    print('requests correct wrong late',*totals)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',action='store_true')
    p.add_argument('--write',action='store_true')
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    check(DOC/('local' if a.local else 'board'),a.write,a.local)
    if a.full:
        with tempfile.TemporaryDirectory() as d:
            fresh=Path(d)/'run'
            run(fresh,ALL,'local')
            check(fresh,local=True)
