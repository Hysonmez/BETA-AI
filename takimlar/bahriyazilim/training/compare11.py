"""Compare actual per-packet scores and decisions, not just aggregate metrics."""
import json, sys
from pathlib import Path
import numpy as np


def compare(root,engines):
    def read(pattern,e):
        return json.loads((root/(pattern.format(e)+'.json')).read_text())
    key='quality11-confirm-{}'
    ref=read(key+'-probes','cpu')
    student=read('bench11-student-{}','cpu')
    quality=read('bench11-quality-{}','cpu')
    results={}
    for e in engines:
        pr=read(key+'-probes',e)
        summary=read(key,e)
        st=read('bench11-student-{}',e)
        qu=read('bench11-quality-{}',e)
        if ([(p['i'],p['ix'],p['n']) for p in ref]!=[(p['i'],p['ix'],p['n']) for p in pr]
                or st['histories_sha256']!=student['histories_sha256']
                or qu['input_sha256']!=quality['input_sha256']
                or [p['index']['neural'] for p in pr]!=qu['choices']
                or len(pr)!=182 or st['test_requests']!=3286):
            raise ValueError('unpaired runs')
        expected='CPUExecutionProvider' if e=='cpu' else 'TIDLExecutionProvider'
        if not all(m['providers'][0]==expected and m['engine']==e for m in [st,qu]):
            raise ValueError('provider mismatch')
        err=np.concatenate([abs(np.array(a['score'])-b['score']) for a,b in zip(ref,pr)])
        if not np.isfinite(err).all() or len(err)!=816:
            raise ValueError('invalid probes')
        quality_flips=sum(a['index']['neural']!=b['index']['neural'] for a,b in zip(ref,pr))
        timing={k:dict(ms=st[k]['ms'],different_cpu=int(np.sum(
                      np.array(st[k]['slots'])!=student['serial']['slots'])))
                     for k in ('serial','packed','hybrid') if k in st}
        results[e]=dict(architecture=st['machine'],dvl_choices_changed=quality_flips,
            score_mae=float(err.mean()),max_abs_delta=float(err.max()),
            dvl_error=summary['all']['methods']['neural']['mean'],
            dvl_p95_ms=qu['timings_ms']['with_preprocessing']['p95'],
            student_replay=timing,serial_vs_packed=st['flips'])
    return results

if __name__=='__main__':
    root=Path(sys.argv[1])
    data=compare(root,sys.argv[2:])
    txt=json.dumps(data,indent=2,allow_nan=False)
    (root/'comparison.json').write_text(txt+'\n')
    print(txt)
