"""Optional offline audit of downloaded archive measurements. Device execution is separate."""
from pathlib import Path
import argparse
import csv
import json
import hashlib
import re
import numpy as np


def checksum(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def report_scores(cpu,ti):
    if cpu.shape!=ti.shape or any(not np.isfinite(v).all() for v in (cpu,ti)):
        raise ValueError('unpaired scores')
    ref,cand=cpu[:,:10],ti[:,:10]
    p,q=ref.argmin(1),cand.argmin(1)
    diff=np.abs(cpu.astype(float)-ti)
    margin=np.diff(np.sort(ref,axis=1)[:,:2],axis=1)[:,0]
    return dict(n=len(p),distinct=len(np.unique(ti,axis=0)),
                argmin10=int((p==q).sum()),first_is_min=int(((p==0)==(q==0)).sum()),
                raw_mae=float(diff.mean()),raw_p99=float(np.percentile(diff,99)),raw_max=float(diff.max()),
                errors_over_005=int((diff.max(1)>.05).sum()),
                movement_max=float(diff[:,:10].max()),logit_max=float(diff[:,10:20].max()),
                quantile_max=float(diff[:,20:].max()),
                largest_argmin_disagreement_gap=float(margin[p!=q].max()) if (p!=q).any() else None)


def read_rows(root,archive):
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():continue
        files=list(folder.glob('*.json'))
        if len(files)!=1:
            raise RuntimeError('missing or duplicate summary: '+folder.name)
        f=files[0]
        m=json.loads(f.read_text())
        mode=folder.name
        b=m['batch']
        ti=m['engine']=='tidl16'
        if b not in (1,16,32,96) or m['machine']!='aarch64':
            raise RuntimeError('unexpected board or batch size')
        if m['threads']!=(4 if mode.startswith('threads') else 1):
            raise RuntimeError('unexpected thread count')
        if ti and mode not in ('x2b'+str(b),'x4b1'):
            raise RuntimeError('unexpected TI mode')
        if not ti and mode not in ('cpu'+str(b),'threads'+str(b)):
            raise RuntimeError('unexpected CPU mode')
        if not (ti or m['engine']=='cpu') or m['input_sha256']!=checksum(archive/'full.npy'):
            raise RuntimeError('input identity failed')
        src=(archive/'range4' if mode=='x4b1' else archive)/('a'+str(b))
        if m['model']!=checksum(src/('model.onnx' if ti else 'cpu.onnx')):
            raise RuntimeError('different ONNX')
        if ti:
            if m['artifacts']!={p.name:checksum(p) for p in (src/'tidl16').glob('*.bin')}:
                raise RuntimeError('different artifacts')
            log=(root/(mode+'.log')).read_text(errors='replace')
            if not re.search(r'Offloaded Nodes\s*-\s*10,\s*Total Nodes\s*-\s*10',log):
                raise RuntimeError('offload not verified')
        with np.load(f.with_suffix('.npz'),allow_pickle=False) as z:
            arrays={k:z[k] for k in ('check','main')}
        if arrays['check'].shape!=(345,30) or arrays['main'].shape!=(3286,30):
            raise RuntimeError('bad counts')
        if m['batches']*b-m['blank_rows']!=3286 or m['repeat_count']!=len(m['times']):
            raise RuntimeError('bad iteration accounting')
        for v in m['times']:
            if not all(map(np.isfinite,v.values())) or min(v.values())<0 or abs(v['total_ms']-v['pack_ms']-v['infer_ms']-v['unpack_ms'])>1e-4:
                raise RuntimeError('bad timing')
        yield mode,m,arrays


def zipped_csv(path,rows):
    if not rows:raise ValueError('no measurements')
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def report(archive,root,output):
    archive,root,output=Path(archive),Path(root),Path(output)
    canonical={k:(m,z) for k,m,z in read_rows(root/'result-validate',archive)}
    if set(canonical)!={'cpu1','cpu16','cpu32','cpu96','x2b1','x2b16','x2b32','x2b96','x4b1'}:
        raise RuntimeError('missing validation')
    base=canonical['cpu1'][1]
    out=[]
    for mode,(m,z) in canonical.items():
        b=m['batch']
        for group in ('check','main'):
            samples=z[group]
            results=report_scores(base[group],samples)
            x86_diff=None
            if m['engine']=='tidl16':
                x86=archive/('emu4' if mode=='x4b1' else 'emu')/f'tidl16-{b}-1.npz'
                meta=json.loads(x86.with_suffix('.json').read_text())
                if (meta['input_sha256'],meta['model'],meta['artifacts']) != (m['input_sha256'],m['model'],m['artifacts']):
                    raise ValueError('board and emulation inputs differ')
                with np.load(x86,allow_pickle=False) as ref:
                    x86_diff=float(abs(samples-ref[group]).max())
            out.append(dict(mode=mode,group=group,batch=b,reverse_max=m['reverse_max'],emu_raw_max=x86_diff,**results))
            if group=='main':
                print(mode,'argmin10',results['argmin10'],'take',results['first_is_min'],'max',results['raw_max'],'emu_max',x86_diff)
    output.mkdir(exist_ok=True,parents=True)
    zipped_csv(output/'archive-check.csv',out)
    details={k:{name:value for name,value in m.items() if name not in ('times','startup_ms')}
             for k,(m,_) in canonical.items()}
    (output/'archive-identities.json').write_text(json.dumps(details,indent=2,allow_nan=False)+'\n')
    raw=[]
    timing=[]
    for name in ('validate','bench-a','bench-b'):
        path=root/('result-'+name)
        if not path.exists():continue
        start=(path/'start').read_text().strip()
        end=(path/'end').read_text().strip()
        verified=list(read_rows(path,archive))
        if name!='validate':
            want=({k for k in canonical if k!='x4b1'}|{'threads16','threads32','threads96'})
            if set(key for key,_,_ in verified)!=want or any(m['repeat_count']!=3 for _,m,_ in verified):
                raise RuntimeError('incomplete benchmark')
        for mode,m,z in verified:
            n=m['batch']
            key=('cpu'+str(n)) if m['engine']=='cpu' else mode
            diff=max(float(np.max(np.abs(z[g]-canonical[key][1][g]))) for g in ('check','main'))
            meta=dict(run=name,mode=mode,batch=n,threads=m['threads'],engine=m['engine'],
                      start_utc=start,end_utc=end,startup_ms=m['startup_ms'],empty_rows=m['blank_rows'],
                      vs_initial_raw_max=diff,reverse_max=m['reverse_max'],repeat_max=m['repeat_max'])
            for j,v in enumerate(m['times']):
                raw.append(dict(**meta,trial=j+1,**v))
            times=[v['total_ms'] for v in m['times']]
            timing.append(dict(**meta,n_runs=len(times),median_ms=float(np.median(times)),
                               min_ms=min(times),max_ms=max(times),windows_per_s=float(3286000./np.median(times))))
    zipped_csv(output/'archive-times.csv',timing)
    zipped_csv(output/'archive-times-all.csv',raw)
    ratio=[]
    for key in ('bench-a','bench-b','paired'):
        eligible=[row for row in raw if row['run'] in (('bench-a','bench-b') if key=='paired' else (key,))]
        if not eligible or (key=='paired' and len(set(v['run'] for v in eligible))!=2):
            continue
        modes=sorted(set(v['mode'] for v in eligible))
        med={name:float(np.median([v['total_ms'] for v in eligible if v['mode']==name])) for name in modes}
        direct=min((k for k in med if k.startswith(('cpu','threads'))),key=med.get)
        for b in (1,16,32,96):
            t=med['x2b'+str(b)]
            ratio.append(dict(run=key,batch=b,samples=3286,tidl16_ms=t,
                          original_cpu_serial_ms=med['cpu1'],original_cpu_same_batch_ms=med['cpu'+str(b)],
                          fastest_cpu=direct,fastest_cpu_ms=med[direct],
                          speed_vs_serial=med['cpu1']/t,speed_vs_single_thread_same_batch=med['cpu'+str(b)]/t,
                          speed_vs_fastest_cpu=med[direct]/t))
    if ratio:zipped_csv(output/'archive-ratios.csv',ratio)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('archive')
    p.add_argument('root')
    p.add_argument('output')
    report(**vars(p.parse_args()))
