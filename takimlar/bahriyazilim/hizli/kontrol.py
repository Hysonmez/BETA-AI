"""Audit summary against measured timings, without redoing any inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def check(condition, note):
    if not condition:
        raise ValueError(note)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(folder):
    data = json.loads((folder/'summary.json').read_text())
    src = Path(__file__).with_name('gru_hiz.py')
    check(data['code_sha256'] == sha(src), 'script changed')
    check(data['times_sha256'] == sha(folder/'times.csv'), 'CSV changed')
    n, rounds = data['n'], data['rounds']
    cases = ('one','default','one_io','one_vec','one_vec_io')
    check(n == 1387 == sum(data['groups'].values()), 'request count')
    check(data['batch']==1 and data['passed'] and data['feature_abs_max']<=1e-6,'equivalence')
    check(sum(data['decision_counts'].values()) == n, 'decision count')
    check(set(data['cases'])==set(cases), 'missing method')
    check(rounds==5 and data['warmup']==64, 'report requires five rounds and 64 warm-up calls')
    for pos in range(5):
        check({order[pos] for order in data['order']} == set(cases),'unbalanced order')
    times = {name: np.empty((rounds,n,2),'int64') for name in cases}
    with (folder/'times.csv').open(newline='') as f:
        reader=csv.DictReader(f)
        for j, order in enumerate(data['order']):
            for name in order:
                for i in range(n):
                    row=next(reader)
                    check([int(row['round']),row['case'],int(row['index'])]==[j+1,name,i],'wrong timing sequence')
                    whole,sub=int(row['decision_ns']),int(row['ort_call_ns'])
                    check(whole>=sub>0, 'impossible clock reading')
                    times[name][j,i]=whole,sub
        check(next(reader,None) is None,'extra records')
    print('method   p50_us p95_us p99_us  p50_ratio (range over rounds) exact')
    reference = times['one'][:,:,0]
    for name in cases:
        info = data['cases'][name]
        check(info['forward_calls']==n and info['provider']==['CPUExecutionProvider'],'forward pass count/provider')
        check(len(info['runs'])==rounds and info['matched'],'method not fully measured')
        base_hash = data['cases']['one']['runs'][0]['predictions_sha256']
        for record in info['runs']:
            check(record['mismatch']==0 and record['outside_tolerance']==0, name+' changed a decision or output')
            if info['bit_equal']:
                check(record['predictions_sha256']==base_hash and record['unequal_rows']==0,name+' bit-equality mismatch')
        for col,label in enumerate(('decision_us','ort_call_us')):
            t=times[name][:,:,col]
            for a,b in [(t,info)]+list(zip(t,info['runs'])):
                got=np.percentile(a.astype(float)/1000,[50,95,99,100])
                expect=[b[label][k] for k in ('p50','p95','p99','max')]
                check(np.allclose(got,expect,atol=.00051,rtol=0),'percentiles')
        whole=times[name][:,:,0]
        ratios=np.median(reference,axis=1)/np.median(whole,axis=1)
        for p in (50,95):
            ratio=np.percentile(reference,p)/np.percentile(whole,p)
            check(np.isclose(ratio,info['p%d_speedup'%p],atol=1e-10,rtol=0),'speedup')
        print(name,*[info['decision_us'][k] for k in ('p50','p95','p99')], round(info['p50_speedup'],3),
              (round(min(ratios),3),round(max(ratios),3)),info['bit_equal'])
    print('Verified',n*rounds*len(cases),'timestamps.',data['hardware'],data['ort'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    main(parser.parse_args().folder)
