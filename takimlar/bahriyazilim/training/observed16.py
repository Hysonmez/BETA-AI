"""A passive logging comparison on H2OmniX. No packet or validation IMU informs the choice."""
import argparse,csv
from pathlib import Path
import numpy as np
from src.task import ROOT
from src.observed16 import Recorder

DOC=ROOT/'docs/v16/observed'
METHODS=('first','gru','stop')
def rows():
    with (DOC.parent/'benefit/requests.csv').open() as f:
        aux={(int(r['voyage']),int(r['request']),r['method']):r for r in csv.DictReader(f)}
    with np.load(DOC.parent/'choices.npz',allow_pickle=False) as choices:
        for group,keys in [('prior',range(1,6)),('seen',(12,13))]:
            for k in keys:
                with np.load(ROOT/'data'/f'motion11-{k}.npz',allow_pickle=False) as z:
                    ids,v,t,ref2,ref3=[z[n] for n in ('ix','speed','t','imu2','imu3')]
                    for name in METHODS:
                        rec=Recorder()
                        for i,ix in enumerate(ids):
                            if name=='first':
                                slot,yes=0,False
                            else:
                                req,slot0,ok=choices[f'{name}.{group}.DMIAN-{k:02d}'][i]
                                assert req==ix
                                slot,yes=int(slot0),bool(ok)
                            rec.commit(int(ix),slot,yes)
                            status=rec.close(int(ix)+slot+2,float(v[i,slot]),float(t[i,slot]))
                            # The checks below cannot affect the tag, other requests, or the predictor.
                            a=aux[k,i+1,name]
                            assert int(a['slot'])==slot
                            np.testing.assert_allclose(float(a['motion_target']),v[i,slot],atol=1.e-5)
                            verified=status.recorded and max(ref2[i,slot],ref3[i,slot])<=1.5
                            packet=bool(verified and int(a['within_target']))
                            first=aux[k,i+1,'first']['packet_ms']
                            good=bool(packet and first and a['motion_packet']
                                  and float(a['motion_packet'])<=1.5
                                  and 0<=float(a['packet_ms'])-float(first)<=900.0001)
                            opportunity=np.any((np.maximum(np.maximum(v[i],ref2[i]),ref3[i])<=1.5)&(t[i]<=.9000001))
                            yield dict(group=group,method=name,key=k,request=int(ix),slot=slot,
                                    agreed_opportunity=int(opportunity),approval=int(yes),marked=int(status.recorded),
                                    agreed=int(verified),extra=int(verified and not yes),unconfirmed=int(status.recorded and not verified),
                                    in_block=int(packet),packet_match=int(good),
                                    end_ms=round(float(a['target_end_ms']),4))

def totals(data):
    for tag in ('prior','seen'):
        for name in METHODS:
            v=[x for x in data if x['group']==tag and x['method']==name]
            d={k:sum(x[k] for x in v) for k in ('agreed_opportunity','approval','marked','agreed','extra','unconfirmed','in_block','packet_match')}
            if name=='first':d.update(approval='',extra='')
            yield dict(group=tag,method=name,n=len(v),**d,mean_end_ms=round(np.mean([x['end_ms'] for x in v]),1))

def compute(dest):
    dest.mkdir(exist_ok=True,parents=True)
    a=list(rows())
    b=list(totals(a))
    for name,items in [('requests',a),('summary',b)]:
        with (dest/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=items[0].keys(),lineterminator='\n')
            w.writeheader()
            w.writerows(items)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=DOC)
    compute(cli.parse_args().out)
