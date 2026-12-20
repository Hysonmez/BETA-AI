"""Full streaming replay. Reports the two calibrated alternatives separately."""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np

from src.model14 import single,decode
from src.policy14 import Policy
from src.predict09 import Candidate
from src.final08 import POHANG
from training.eval14 import datasets
from archive_ti16 import open_net, digest

MODES=('raw','adapt','hybrid')


def play(work, engine, out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    sess,info=open_net(work,engine,1)
    gru=Candidate()
    count=0
    begin=time.perf_counter()
    inputs=hashlib.sha256()
    rows=[]
    traces=[]
    for key,ix,G,Y,T in datasets('legacy'):
        policies={m:Policy(sess,gru,mode=m) for m in MODES}
        for i,index in enumerate(ix):
            if i and key not in POHANG and index-ix[i-1]!=50:
                for policy in policies.values():
                    policy.reset()
            taken={}
            seen=[]
            for j in range(10):
                # Do not run any later slot until this slot has been processed.
                past=G[i,j:j+20]
                x,s=single(past)
                if not j:
                    inputs.update(key.encode())
                    inputs.update(np.asarray(index,dtype='<i8').tobytes())
                    inputs.update(x.tobytes())
                if engine=='cpu':
                    q=sess.run(None,{'x':x})[0].reshape(30)
                else:
                    v=np.zeros((1,16,4,16),dtype='f')
                    v[:,:,:,1:11]=x
                    q=sess.run(None,{'x':v})[0][0,:,0,1].copy()
                if not np.isfinite(q).all():
                    raise RuntimeError('invalid CNN output')
                seen.append(q.copy())
                pred=np.stack([v[0] for v in decode(q,s)])
                for mode in MODES:
                    if mode in taken:
                        continue
                    result=policies[mode].step(past,j,prediction=pred)
                    if result['state']=='selected':
                        taken[mode]=result
                if len(taken)==len(MODES):
                    break
            if len(taken)!=len(MODES):
                raise RuntimeError('uncommitted decision')
            # Only now reveal labels. Each policy uses its own earlier choices.
            ys,dt=Y[i],T[i]
            report=[]
            for mode in MODES:
                result=taken[mode]
                pos=int(result['slot'])
                obs=float(ys[pos])
                policies[mode].cal.observe(result['estimate'],obs)
                report.append((pos,int(result['decision']=='oner'),obs,float(dt[pos]),float(ys[0])))
            rows.append(report)
            traces.append(np.stack(seen))
            count+=1
        print('REPLAY',key,count,flush=True)
    if count!=3286:
        raise ValueError('unexpected main set size')
    y=np.asarray(rows)
    lengths=np.array([len(v) for v in traces],dtype=np.int16)
    preds=np.concatenate(traces)
    np.savez_compressed(out/'decisions.npz',records=y)
    np.savez_compressed(out/'scores.npz',lengths=lengths,scores=preds)
    info.update(count=count,total_predictions=len(preds),seconds=time.perf_counter()-begin,
                first_history_sha256=inputs.hexdigest(),modes=list(MODES))
    (out/'info.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('REPLAY_OK',engine,count,len(preds),flush=True)


def describe(folder, project=None):
    folder=Path(folder)
    raw=[]
    for name in ('cpu','x2','x4'):
        base=folder/name
        info=json.loads((base/'info.json').read_text())
        with np.load(base/'decisions.npz',allow_pickle=False) as d:
            y=d['records']
        with np.load(base/'scores.npz',allow_pickle=False) as d:
            lengths,scores=d['lengths'],d['scores']
        if not (y.shape==(3286,3,5) and lengths.shape==(3286,) and np.isfinite(y).all()
                and (1<=lengths).all() and (lengths<=10).all() and np.isfinite(scores).all()
                and scores.shape==(int(lengths.sum()),30)):
            raise ValueError('damaged serial data')
        raw.append((name,info,y,lengths,np.split(scores,np.cumsum(lengths)[:-1])))
    ref=raw[0]
    results={}
    board_ref='not provided'
    if project:
        file=Path(project)/'docs/v14/board/cpu-choices.json'
        if file.exists():
            original=json.loads(file.read_text())['legacy']
            expected=np.asarray([r[2][2:5] for r in original])
            board_ref=int(np.sum(np.all(expected==ref[2][:,:,:2],axis=(1,2))))
    for name,info,y,lengths,scores in raw:
        if info['first_history_sha256']!=ref[1]['first_history_sha256'] or not np.array_equal(y[:,:,4],ref[2][:,:,4]):
            raise ValueError('initial histories or reference movement changed')
        trace=np.concatenate([np.abs(a[:min(len(a),len(b))].astype('d')-b[:min(len(a),len(b))]) for a,b in zip(ref[4],scores)])
        metrics={'shared_predictions':len(trace),'mean_raw_diff':float(trace.mean()),
                 'max_raw_diff':float(trace.max()),'head_mae':trace.reshape(-1,3,10).mean((0,2)).tolist()}
        for m,key in enumerate(MODES):
            slot,yes,value,wait,initial=y[:,m].T
            target,approval=ref[2][:,m,:2].T
            t=slot==target
            a=yes==approval
            ok=value<=1.5
            late=wait>.9000001
            metrics[key]=dict(identical_timing=int(t.sum()),identical_advice=int(a.sum()),
                              both_matches=int((t&a).sum()),gain=100.*float(1.-value.mean()/initial.mean()),
                              suggestions=int(yes.sum()),wrong=int((yes.astype(bool)&~ok).sum()),
                              late=int((yes.astype(bool)&late).sum()),
                              timely_correct=int((yes.astype(bool)&ok&~late).sum()),
                              mean_wait_ms=float(1000.*wait.mean()))
        results[name]=metrics
    result=dict(n=3286,all_cpu_policies_matching_v14=board_ref,methods=results)
    (folder/'paired.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('VALIDATED',board_ref,'V1.4 matches')
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--work',default='.')
    ap.add_argument('--engine',choices=('cpu','tidl16'))
    ap.add_argument('--out',required=True)
    ap.add_argument('--summary',action='store_true')
    ap.add_argument('--project')
    args=ap.parse_args()
    if args.summary:
        describe(args.out,args.project)
    else:
        play(args.work,args.engine,args.out)
