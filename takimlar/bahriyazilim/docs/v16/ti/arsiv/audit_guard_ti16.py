"""Audit guard indices against the earlier, unguarded TI and CPU data."""
from pathlib import Path
import argparse
import csv
import json
import re
import numpy as np
from audit_archive_ti16 import read_rows, zipped_csv, report_scores
from guard_ti16 import guard, tolerance


def verify_info(guarded, original):
    for key in ('runtime','engine','model','threads','machine','batch','artifacts'):
        if guarded.get(key)!=original.get(key):
            raise ValueError('engine identity changed '+key)


def compare(archive, root, out):
    archive,root,out=map(Path,(archive,root,out))
    original={key:(info,z) for key,info,z in read_rows(root/'result-validate',archive)}
    cpu,ref=original['cpu16']
    rows,clock=[],[]
    runs=[s for s in ('test','a','b') if (root/('result-guard-'+s)).is_dir()]
    for phase in runs:
        d=root/('result-guard-'+phase)
        start=(d/'start').read_text().strip()
        end=(d/'end').read_text().strip()
        for b in (16,32,96):
            key=f'a{b}'
            info=json.loads((d/(key+'.json')).read_text())
            snap,raw=original[f'x2b{b}']
            if snap['input_sha256']!=info['sha256']:
                raise ValueError('input identity changed')
            verify_info(info['cpu'],cpu)
            verify_info(info['ti'],snap)
            if not re.search(r'Offloaded Nodes\s*-\s*10,\s*Total Nodes\s*-\s*10',(d/(key+'.log')).read_text(errors='replace')):
                raise ValueError('unverified TI runtime')
            with np.load(d/(key+'.npz'),allow_pickle=False) as stored:
                for mode,tol in (('ties',0.),('near',tolerance(raw['check']))):
                    result=info['results'][mode]
                    if result['tol']!=tol or len(result['times'])!=3:
                        raise ValueError('bad trial')
                    for group,count in (('check','check_rows'),('main','cpu_rows')):
                        index=guard(raw[group],tol)
                        if len(index)!=result[count] or not np.array_equal(stored[f'{mode}_{group}_ids'],index):
                            raise ValueError('indices changed')
                        corrected=raw[group].copy()
                        corrected[index]=ref[group][index]
                        if not np.array_equal(stored[f'{mode}_{group}'],corrected):
                            raise ValueError('unreproducible output')
                        scored=report_scores(ref[group],corrected)
                        rows.append(dict(run=phase,batch=b,rule=mode,threshold=tol,group=group,
                                         cpu_rechecks=len(index),**scored))
                    for i,values in enumerate(result['times'],1):
                        if (min(values.values())<0 or not all(map(np.isfinite,values.values()))
                            or abs(sum(values.values())-2*values['total_ms'])>1e-4):
                            raise ValueError('bad elapsed times')
                        clock.append(dict(run=phase,batch=b,rule=mode,trial=i,rows=3286,
                                          cpu_rows=result['cpu_rows'],start_utc=start,end_utc=end,
                                          cpu_init_ms=info['cpu']['startup_ms'],ti_init_ms=info['ti']['startup_ms'],**values))
                    print(phase,b,mode,'CPU',len(index),'match',scored['argmin10'])
    out.mkdir(parents=True,exist_ok=True)
    zipped_csv(out/'guard-check.csv',rows)
    zipped_csv(out/'guard-times.csv',clock)
    if 'a' in runs and 'b' in runs:
        with (out/'archive-ratios.csv').open() as f:
            best={int(r['batch']):r for r in csv.DictReader(f) if r['run']=='paired'}
        comparisons=[]
        for b in (16,32,96):
            for mode in ('ties','near'):
                eligible=[v['total_ms'] for v in clock if v['run'] in ('a','b') and v['batch']==b and v['rule']==mode]
                if len(eligible)!=6:
                    raise ValueError('missing trials')
                med=np.median(eligible)
                entry=best[b]
                comparisons.append(dict(batch=b,rule=mode,median_ms=med,min_ms=min(eligible),
                                         max_ms=max(eligible),primary_only_ms=entry['tidl16_ms'],
                                         cpu_serial_ms=entry['original_cpu_serial_ms'],
                                         cpu_same_batch_ms=entry['original_cpu_same_batch_ms'],
                                         fastest_cpu=entry['fastest_cpu'],fastest_cpu_ms=entry['fastest_cpu_ms'],
                                         speed_vs_fastest_cpu=float(entry['fastest_cpu_ms'])/med))
        zipped_csv(out/'guard-ratios.csv',comparisons)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('archive','root','out'):
        p.add_argument(name)
    compare(**vars(p.parse_args()))
