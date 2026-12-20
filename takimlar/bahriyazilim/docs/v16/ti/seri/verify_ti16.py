"""Offline audit and summaries for downloaded O1 serial CPU fallback tests."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'arsiv'))

import margin_ti16 as m
from audit_archive_ti16 import read_rows, zipped_csv
from audit_guard_ti16 import verify_info


def checksum(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def require(state,message):
    if not state:
        raise RuntimeError(message)


def audit_mode(data,mode,truth,dt):
    y,v,b,u=(data[k] for k in ('rows','trace','marks','update'))
    n=len(truth)
    require(y.shape==(n,len(m.COLS)) and b.shape==(n,10,len(m.MARKS)) and u.shape==(n,)
            and v.shape==(n,10,len(m.TRACE)) and v.dtype==np.uint64 and u.dtype==np.uint64
            and np.isfinite(y).all() and np.isfinite(b).all() and np.all(u>0),'shape or finite')
    j=y[:,0].astype(int)
    require((j==y[:,0]).all() and j.min()>=0 and j.max()<=9 and np.isin(y[:,1],[0.,1.]).all(),'choice')
    require(np.array_equal(truth[:,0],y[:,2]) and np.array_equal(truth[np.arange(n),j],y[:,3])
            and np.array_equal(dt[np.arange(n),j],y[:,4]),'wrong observation')
    live=np.arange(10)[None,:]<=j[:,None]
    require(not v[~live].any() and not b[~live].any(),'lookahead past selected slot')
    elapsed,cpu,ti,guard,used,reason=v[live].T
    require((elapsed>=cpu+ti+guard).all() and (elapsed>0).all(),'timing')
    require(np.isin(used,[0,1]).all() and np.array_equal(used,cpu>0),'CPU calls')
    require(((ti>0)==(mode!='cpu')).all() and ((guard>0)==(mode not in ('cpu','tidl'))).all(),'TI calls')
    if mode in ('cpu','tidl'):
        require((used==(mode=='cpu')).all() and not reason.any() and not b.any(),'baseline mismatch')
    else:
        expected=np.asarray([m.rule(features,10-int(slot),mode)
                            for features,slot in zip(b[live],np.nonzero(live)[1])])
        require(np.array_equal(reason,expected) and np.array_equal(used,expected!=0),'fallback mask')
    return y,v,b,u


def decisions(group,mode,data,ref,without):
    y,v,b,u=data
    cpu,ti=ref[0],without[0]
    slot,yes,first,selected,delay=y[:,:5].T
    timing=slot==cpu[:,0]
    same=yes==cpu[:,1]
    match=timing&same
    simple=(ti[:,:2]==cpu[:,:2]).all(1)
    wrong=(selected>1.5)&(yes==1)
    late=(delay>.9000001)&(yes==1)
    used=v[:,:,4].astype(int)
    calls=used.sum()
    active=int((v[:,:,0]>0).sum())
    triggers=v[:,:,5]
    return dict(group=group,mode=mode,n=len(y),timing=int(timing.sum()),advice=int(same.sum()),
                both=int(match.sum()),fixed=int((match&~simple).sum()),introduced=int((simple&~match).sum()),
                unchanged_mismatch=int((~simple&~match).sum()),advised=int(yes.sum()),
                wrong=int(wrong.sum()),late=int(late.sum()),correct_on_time=int(((yes==1)&~late&~wrong).sum()),
                gain=100*(1-selected.mean()/first.mean()),steps=active,ti_steps=int((v[:,:,2]>0).sum()),
                cpu_steps=calls,cpu_percent=100*calls/active,requests_with_cpu=int(used.any(1).sum()),
                final_step_cpu=int(used[np.arange(len(slot)),slot.astype(int)].sum()),
                **{'reason'+str(r):int((triggers==r).sum()) for r in range(1,6)})


def timing(run,group,mode,data,base):
    _,v,_,update=data
    d=v[:,:,0].sum(1)/1.e6
    steps=v[:,:,0][v[:,:,0]>0]/1.e6
    cpu_ms=base[1][:,:,0].sum()/1.e6
    return dict(run=run,group=group,mode=mode,n=len(d),step_count=len(steps),
                total_ms=d.sum(),cpu_infer_ms=v[:,:,1].sum()/1.e6,ti_infer_ms=v[:,:,2].sum()/1.e6,
                guard_ms=v[:,:,3].sum()/1.e6,observe_ms=update.sum()/1.e6,
                step_p50_ms=np.median(steps),step_p95_ms=np.percentile(steps,95),
                over100_ms=int((steps>100).sum()),request_p50_ms=np.median(d),request_p95_ms=np.percentile(d,95),
                request_max_ms=d.max(),relative_to_cpu=d.sum()/cpu_ms)


def audit(archive,root,out):
    archive,root,out=map(Path,(archive,root,out))
    references={key:info for key,info,_ in read_rows(root/'result-validate',archive)}
    runs=[s for s in ('a','b') if (root/('result-margin-'+s)).is_dir()]
    require(runs,'nothing to validate')
    records=[]
    clocks=[]
    metadata={}
    previous={}
    for run in runs:
        folder=root/('result-margin-'+run)
        meta=json.loads((folder/'info.json').read_text())
        verify_info(meta['cpu'],references['cpu1'])
        verify_info(meta['ti'],references['x4b1'])
        require(meta['order']==run and meta['runner']==checksum(m.__file__) and meta['groups']==m.GROUPS,
                'runner mismatch')
        for source,sha in meta['sources'].items():
            require(checksum(sys.modules[source].__file__)==sha,'different source '+source)
        for field,want in [('columns',m.COLS),('trace',m.TRACE),('mark',m.MARKS)]:
            require(tuple(meta[field])==want,'column error')
        log=(folder/'run.log').read_text(errors='replace')
        require(re.search(r'Offloaded Nodes\s*-\s*10,\s*Total Nodes\s*-\s*10',log),'missing TI offload')
        metadata[run]=meta
        for group,n in m.GROUPS.items():
            expected=list(m.stream(group))
            for _,ix,g,y,t in expected:
                m.check(ix,g,y,t)
            truth=np.concatenate([a[3] for a in expected])
            dt=np.concatenate([a[4] for a in expected])
            require(len(truth)==n,'missing history')
            values={}
            for mode in m.MODES:
                source=folder/f'{group}-{mode}.npz'
                with np.load(source,allow_pickle=False) as raw:
                    data=audit_mode(raw,mode,truth,dt)
                values[mode]=data
                k=(group,mode)
                sig=hashlib.sha256(data[0].tobytes()+data[1][:,:,4:].tobytes()+data[2].tobytes()).hexdigest()
                require(previous.setdefault(k,sig)==sig,'reordered run changed predictions')
                if group=='legacy' and mode in ('cpu','tidl'):
                    prior=root/'result-sequence'/('cpu' if mode=='cpu' else 'x4')
                    info=json.loads((prior/'info.json').read_text())
                    require(meta['first'][group]==info['first_history_sha256'],'different legacy inputs')
                    with np.load(prior/'decisions.npz',allow_pickle=False) as raw:
                        y=raw['records'][:,1,:]
                    require(np.array_equal(y,data[0][:,[0,1,3,4,2]]),'changed baseline decisions')
            for mode,data in values.items():
                row=decisions(group,mode,data,values['cpu'],values['tidl'])
                if run==runs[0]:
                    records.append(row)
                x=timing(run,group,mode,data,values['cpu'])
                clocks.append(x)
                print(run,group,mode,row['both'],'/',n,'calls',row['cpu_steps'],'/',row['steps'],
                      'total_ms',round(x['total_ms'],2))
    if len(runs)>1:
        require(metadata['a']['first']==metadata['b']['first'],'changed inputs')
    out.mkdir(exist_ok=True,parents=True)
    zipped_csv(out/'decisions.csv',records)
    zipped_csv(out/'times.csv',clocks)
    (out/'identities.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('archive','root','out'):
        p.add_argument(name)
    audit(**vars(p.parse_args()))
