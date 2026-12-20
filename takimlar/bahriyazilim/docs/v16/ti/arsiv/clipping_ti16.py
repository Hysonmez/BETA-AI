"""Trace the same outlier through multiple calibration schedules. No fitting."""
import argparse
from pathlib import Path
import numpy as np
from audit_archive_ti16 import read_rows, zipped_csv, report_scores


def compare(archive,root,width_verify,out):
    archive,root,width_verify,out=map(Path,(archive,root,width_verify,out))
    original={key:(info,z['check']) for key,info,z in read_rows(root/'result-validate',archive)}
    ref=original['cpu1'][1]
    with np.load(width_verify/'cpu.npz',allow_pickle=False) as z:
        old_cpu=z['raw']
    with np.load(width_verify/'tidl16.npz',allow_pickle=False) as z:
        initial=z['raw']
    np.testing.assert_allclose(ref,old_cpu,rtol=1e-4,atol=1e-4)
    peak=np.unravel_index(np.argmax(np.abs(old_cpu.astype('d')-initial)),ref.shape)
    candidates=[('width',initial)]+[(k,a) for k,(_,a) in original.items() if k.startswith('x')]
    audit=[]
    per_group=[]
    for tag,y in candidates:
        low=y.min()
        audit.append(dict(mode=tag,row=int(peak[0]),column=int(peak[1]),cpu=float(ref[peak]),
                          tidl16=float(y[peak]),minimum=float(low),at_minimum=int((y==low).sum()),
                          step_estimate=float(np.diff(np.unique(y)).min()),
                          max_abs=float(abs(y.astype('d')-ref).max())))
        for group,ix in [('H2OmniX',slice(0,173)),('CANOE',slice(173,None))]:
            per_group.append(dict(mode=tag,group=group,**report_scores(ref[ix],y[ix])))
    out.mkdir(parents=True,exist_ok=True)
    zipped_csv(out/'outlier.csv',audit)
    zipped_csv(out/'target-sets.csv',per_group)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('archive','root','width_verify','out'):
        p.add_argument(name)
    compare(**vars(p.parse_args()))
