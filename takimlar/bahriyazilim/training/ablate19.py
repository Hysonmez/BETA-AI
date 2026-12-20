"""Paired component analysis on fixed V1.8 / V1.9 replays, no refitting.

Run each mode from the first request of each trace. Never reuse the full
policy's calibrated uncertainty in a modified model. No hardware timings.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from . import replay18 as old
from . import replay19 as new

MODES = ('full','v18','static','no_risk','no_mix','no_physics','blocks','strict_hf')
IDX = {k:i for i,k in enumerate(new.COLS)}
LIMIT = 1.5
DEADLINE = .9000001


def _produce(mode, folder, groups):
    if mode=='v18':
        old.run(folder,groups,'local')
    else:
        new.run(folder,groups,'local',mode)


def _read(folder, mode, groups, locks):
    meta = json.loads((folder/'metrics.json').read_text())
    name = 'v18' if mode=='v18' else 'v19'
    cols = old.COLS if mode=='v18' else new.COLS
    if (meta['lock']!=locks[name] or meta['columns']!=cols
            or meta['engine']!='CPUExecutionProvider'
            or (mode!='v18' and meta['mode']!=mode)):
        raise ValueError(f'{mode} replay provenance mismatch')
    with np.load(folder/'trace.npz',allow_pickle=False) as z:
        entries = [k for k in z.files if k.startswith(name+'.')]
        rows = {k.split('.',1)[1]:z[k] for k in entries}
    if (len(entries)!=len(rows) or {k.split('.',1)[0] for k in rows}!=set(groups)
            or any(v.ndim!=2 or v.shape[1]!=len(cols) or not np.isfinite(v).all()
                   for v in rows.values())):
        raise ValueError(f'{mode} invalid trace')
    return rows


def _same(x, y, what):
    if not np.array_equal(x,y):
        raise ValueError('unpaired '+what)


def _validate(full, other, mode):
    # Group and key are checked by the caller. Within that pair, preserving
    # chronological order is mandatory for every feedback-based ablation.
    for col in ('ix','slot','first','selected','delay','possible','model'):
        _same(full[:,IDX[col]],other[:,IDX[col]],col)
    if mode=='v18':
        _same(full[:,IDX['base_yes']],other[:,IDX['yes']],'V1.8 offer')
        _same(full[:,IDX['base_mu']],other[:,IDX['mu']],'V1.8 forecast')
        return
    for col in ('base_yes','base_mu','base_upper','reachable','wave','sparse'):
        _same(full[:,IDX[col]],other[:,IDX[col]],col)
    if mode in ('strict_hf','blocks'):
        coarse = full[:,IDX['hf']]==0
        _same(full[coarse,IDX['yes']],other[coarse,IDX['yes']],'coarse fallback')
    if mode=='static' and np.ptp(other[:,IDX['q']])!=0:
        raise ValueError('static multiplier varies')
    if mode=='no_risk' and other[:,IDX['risk']].any():
        raise ValueError('risk gate still active')
    if mode=='blocks':
        if other[:,IDX['hf']].any():
            raise ValueError('unexpected high frequency observations')
    else:
        for col in ('hf','hf_prob','hf_mu','hf_upper','strong'):
            _same(full[:,IDX[col]],other[:,IDX[col]],col)
    if mode not in ('no_mix','no_physics'):
        _same(full[:,IDX['mix']],other[:,IDX['mix']],'mixture')
    if mode=='no_mix':
        _same(other[:,IDX['mix']],other[:,IDX['wave']],'wave-only estimate')
    if mode=='no_physics' and other[:,IDX['physics_weight']].any():
        raise ValueError('oscillator weight is active')
    if mode=='strict_hf':
        hf = other[:,IDX['hf']].astype(bool)
        _same(other[hf,IDX['yes']],other[hf,IDX['strong']],'strict raw consent')


def _truth(trace, groups):
    # Independent check of source coverage, chosen label, prior label and clock.
    keys = []
    for group in groups:
        for key,ix,g,y,t in new.cases(group):
            tag = group+'.'+key
            keys.append(tag)
            if tag not in trace:
                raise ValueError('missing '+tag)
            a = trace[tag]
            _same(a[:,IDX['ix']],ix,tag+' identifiers')
            using_raw = new.clips(group,key,ix,g,y,t) is not None
            _same(a[:,IDX['hf']],np.full(len(ix),using_raw),tag+' raw coverage')
            slot = a[:,IDX['slot']].astype(int)
            if np.any((slot<0)|(slot>8)) or np.any(slot!=a[:,IDX['slot']]):
                raise ValueError('invalid slot')
            ind = (np.arange(len(ix)),slot)
            _same(a[:,IDX['first']],y[:,0],tag+' initial value')
            _same(a[:,IDX['selected']],y[ind],tag+' outcome')
            _same(a[:,IDX['delay']],t[ind],tag+' timing')
            _same(a[:,IDX['reachable']],((y[:,:9]<=LIMIT)&(t[:,:9]<=DEADLINE)).any(1),tag+' feasibility')
    if len(keys)!=len(set(keys)) or set(trace)!=set(keys):
        raise ValueError('unexpected sources')
    return keys


def _masks(a):
    flag = a[:,IDX['yes']]
    if not np.isin(flag,[0,1]).all():
        raise ValueError('invalid decision')
    yes = flag.astype(bool)
    unsafe = a[:,IDX['selected']]>LIMIT
    late = a[:,IDX['delay']]>DEADLINE
    return yes,yes & ~unsafe & ~late,yes & unsafe,yes & late


def compare(full, variant, mode):
    """All deltas point from the indicated comparator to the full policy."""
    _validate(full,variant,mode)
    fy,fc,fw,fl = _masks(full)
    vy,vc,vw,vl = _masks(variant)
    def error(a,field):
        return float(np.mean(np.abs(a[:,IDX[field]]-a[:,IDX['selected']])))
    mae = error(variant,'mu')
    mix = None if mode=='v18' else error(variant,'mix')
    return dict(mode=mode,n=len(variant),yes=int(vy.sum()),correct=int(vc.sum()),
                wrong=int(vw.sum()),late=int(vl.sum()),changed=int((fy!=vy).sum()),
                true_added=int((fc&~vc).sum()),true_lost=int((vc&~fc).sum()),
                wrong_avoided=int((vw&~fw).sum()),wrong_added=int((fw&~vw).sum()),
                late_avoided=int((vl&~fl).sum()),late_added=int((fl&~vl).sum()),
                mae=mae,mix_mae=mix,
                mix_mae_reduction=None if mix is None else mix-error(full,'mix'),
                mix_changed=None if mix is None else int((abs(
                    variant[:,IDX['mix']]-full[:,IDX['mix']])>1e-6).sum()))


def analyze(work, groups, report, full_dir=None):
    locks = dict(v18=old.verify(),v19=new.verify())
    full = _read(full_dir or work/'full','full',groups,locks)
    keys = _truth(full,groups)
    reference = np.concatenate([full[k] for k in keys])
    where = np.concatenate([np.repeat(k.split('.',1)[0],len(full[k])) for k in keys])
    hf = reference[:,IDX['hf']].astype(bool)
    sets = {'all':np.ones(len(reference),dtype=bool),'raw':hf,'coarse':~hf,
            **{group:where==group for group in groups}}
    rows = []
    hashes = {}
    changed_sources = {}
    mix_edits = {}
    for mode in MODES:
        traces = full if mode=='full' else _read(work/mode,mode,groups,locks)
        if set(traces)!=set(keys):
            raise ValueError('source mismatch '+mode)
        for key in keys:
            _validate(full[key],traces[key],mode)
        variant = np.concatenate([traces[k] for k in keys])
        changed_sources[mode] = sum(not np.array_equal(
            full[k][:,IDX['yes']],traces[k][:,IDX['yes']]) for k in keys)
        if mode in ('no_mix','no_physics'):
            mix_edits[mode] = variant[:,IDX['yes']]!=reference[:,IDX['yes']]
        # Exclude system timing and record the per-key paired decisions only.
        digest = hashlib.sha256()
        for key in keys:
            digest.update((key+'\n').encode())
            digest.update(traces[key][:,[0,1,2,5,6,7]].astype('<f8').tobytes())
        hashes[mode] = digest.hexdigest()
        for group,mask in sets.items():
            if mask.any():
                row = dict(group=group,**compare(reference[mask],variant[mask],mode))
                rows.append(row)
                if group=='all':
                    print(mode,row['correct'],row['wrong'],row['changed'],row['mix_mae'])
    report.mkdir(parents=True,exist_ok=True)
    with (report/'paired.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    info = dict(locks=locks,groups=list(groups),keys=len(keys),requests=len(reference),
                engine='CPUExecutionProvider',numpy=np.__version__,ort=new.ort.__version__,
                direction='comparator to full',decision_sha256=hashes,
                changed_sources=changed_sources,
                mix_physics_common_edits=int((mix_edits['no_mix'] & mix_edits['no_physics']).sum()))
    (report/'audit.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('work',type=Path,help='fresh scratch folder for all traces')
    p.add_argument('--report',type=Path,help='default WORK/report')
    p.add_argument('--full',type=Path,help='already evaluated replay19 full folder')
    p.add_argument('--reuse',action='store_true',help='read existing mode traces')
    p.add_argument('--workers',type=int,choices=(1,2,3),default=1)
    p.add_argument('--groups',nargs='+',choices=new.ALL,default=new.ALL)
    args = p.parse_args()
    if len(set(args.groups))!=len(args.groups):
        p.error('duplicate group')
    if not args.reuse:
        modes = [m for m in MODES if not (m=='full' and args.full)]
        if any((args.work/m).exists() for m in modes):
            p.error('choose a fresh scratch directory')
        old.verify()
        new.verify()
        if args.workers==1:
            for m in modes:
                _produce(m,args.work/m,args.groups)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                jobs = [pool.submit(_produce,m,args.work/m,args.groups) for m in modes]
                for job in jobs:
                    job.result()
    analyze(args.work,args.groups,args.report or args.work/'report',args.full)


if __name__=='__main__':
    main()
