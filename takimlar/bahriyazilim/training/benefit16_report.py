"""Paired summaries from the locked, location-free, first-packet matrix."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .benefit16 import (ROOT, DOC, GROUPS, MODELS, METHODS, CLOCK_MS, ZERO, MAX_GAP,
                        DEADLINE, COUNT, SEED, PIN14, read_matrix, require, controls, check_lock)


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        out = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def select_rows(matrix):
    """Never read a DVL, error or timing field to select a step."""
    chosen = controls(matrix['observed_rms'])
    chosen.update({m: matrix[m][:, 0] for m in MODELS})
    return chosen


def derived(data):
    idx = np.arange(len(data['trip']))
    schedule = select_rows(data)
    cols = {}
    for method in METHODS:
        slot = schedule[method]
        trigger = data['ends'][idx, slot+1]
        end = data['ends'][idx, slot+2]
        chosen = data['packet'][idx, slot]
        gap = chosen-trigger
        valid = chosen > trigger
        cols[method] = dict(slot=slot, commitment=data['ends'][idx, slot],
                            trigger=trigger, end=end, received=chosen, gap=gap, present=valid,
                            target=valid & (chosen <= end),
                            rms=data['rms'][idx, slot],
                            packet_rms=data['packet_rms'][idx, slot],
                            error=data['error'][idx, slot],
                            late_from_first=chosen-data['packet'][:,0] > DEADLINE,
                            late_from_open=chosen-data['ends'][:,1] > DEADLINE,
                            approved=(data[method][:,1] == 1 if method in MODELS else None))
    return cols


def eligible(cols, methods, max_gap=MAX_GAP, target=False, all_offsets=False):
    """Match the *same* request rows for all compared policies and offsets."""
    common = None
    for m in methods:
        c = cols[m]
        valid = c['present'].copy()
        if max_gap is not None:
            valid &= c['gap'] <= max_gap
        if target:
            valid &= c['target']
        if all_offsets:
            valid &= (c['error'] >= 0.).all(axis=1)
        else:
            valid &= c['error'][:,ZERO] >= 0.
        common = valid if common is None else common & valid
    return common


def gain(a, b):
    return 100.*(1.-np.sum(b)/np.sum(a)) if len(a) and np.sum(a)>0 else None


def interval(trip, baseline, value):
    ids = np.unique(trip)
    if len(ids) < 2:
        return [None, None]
    sums = np.asarray([[baseline[trip == i].sum(), value[trip == i].sum()] for i in ids])
    rng = np.random.default_rng(SEED)
    sample = rng.integers(len(ids), size=(COUNT,len(ids)))
    x = sums[sample].sum(axis=1)
    return np.percentile(100.*(1-x[:,1]/x[:,0]), [2.5,97.5]).tolist()


def one(data, cols, rows, method, offset=ZERO, boot=False):
    a = cols['first']
    b = cols[method]
    n = int(rows.sum())
    out = dict(method=method, n=n, distinct_voyages=int(len(np.unique(data['trip'][rows]))))
    names = ('first_error', 'method_error', 'gain_pct', 'lo', 'hi', 'first_median', 'method_median',
             'p95_error','lower','higher','equal','same_packet','target_gain_pct','packet_rms_n',
             'packet_rms_gain_pct','target_hit','elapsed_ms','p95_elapsed_ms','trigger_lag_ms',
             'from_request_ms','late_from_first','late_from_open','approved')
    if not n:
        return dict(out, **{k: None for k in names})
    first = a['error'][rows,offset]
    y = b['error'][rows,offset]
    require((first >= 0).all() and (y >= 0).all(), 'excluded reference in matched sample')
    times = b['received'][rows]
    same = times == a['received'][rows]
    np.testing.assert_array_equal(y[same], first[same])
    lag = times-a['received'][rows]
    require(np.min(lag) >= 0., 'earlier than baseline')
    low, high = interval(data['trip'][rows], first, y) if boot else (None,None)
    rm = rows & (a['packet_rms'] >= 0.) & (b['packet_rms'] >= 0.)
    out.update(first_error=first.mean(), method_error=y.mean(), gain_pct=gain(first, y), lo=low, hi=high,
               first_median=np.median(first), method_median=np.median(y), p95_error=np.percentile(y,95),
               lower=int(sum(y < first)), higher=int(sum(y > first)), equal=int(sum(y == first)),
               same_packet=int(same.sum()), target_gain_pct=gain(a['rms'][rows], b['rms'][rows]),
               packet_rms_n=int(sum(rm)), packet_rms_gain_pct=gain(a['packet_rms'][rm],b['packet_rms'][rm]),
               target_hit=int(sum(b['target'][rows])), elapsed_ms=1000.*lag.mean(),
               p95_elapsed_ms=float(1000.*np.percentile(lag,95)), trigger_lag_ms=1000.*b['gap'][rows].mean(),
               from_request_ms=1000.*times.mean(), late_from_first=int(sum(b['late_from_first'][rows])),
               late_from_open=int(sum(b['late_from_open'][rows])),
               approved=int(sum(b['approved'][rows])) if method in MODELS else None)
    require(out['lower']+out['higher']+out['equal'] == n, 'inconsistent paired counts')
    require(list(out)[3:] == list(names), 'summary schema changed')
    return out


def shuffle_slots(data, cols, group_rows, method):
    """Diagnostic only: randomize slot order within a voyage, preserving its histogram."""
    available = ((data['packet'] > data['ends'][:,1:11]) &
                 (data['packet']-data['ends'][:,1:11] <= MAX_GAP) &
                 (data['error'][:,:,ZERO] >= 0.)).all(1)
    rows = group_rows & available
    require(rows.any(), 'insufficient all-slots coverage')
    rng = np.random.default_rng(SEED)
    simulated = np.zeros(COUNT)
    for trip in np.unique(data['trip'][rows]):
        current = rows & (data['trip'] == trip)
        y = data['error'][current,:,ZERO]
        s = cols[method]['slot'][current]
        simulated_idx = rng.permuted(np.broadcast_to(s, (COUNT,len(s))), axis=1)
        simulated += y[np.arange(len(s)), simulated_idx].sum(1)
    simulated /= rows.sum()
    observed = cols[method]['error'][rows,ZERO].mean()
    low, med, high = np.percentile(simulated, [2.5, 50, 97.5])
    return dict(method=method, n=int(rows.sum()), actual=observed,
                first=cols['first']['error'][rows,ZERO].mean(),
                shuffle_lo=low, shuffle_median=med, shuffle_hi=high,
                delta_vs_median_pct=100.*(1.-observed/med),
                shuffled_as_good_or_better=int(sum(simulated <= observed)), repetitions=COUNT)


def diagnostic(data, cols, take, paired, group):
    """Descriptive checks added after the primary analysis. Never change a decision."""
    for method in MODELS:
        first, c = cols['first'], cols[method]
        approved = take & c['approved']
        scored = approved & c['present'] & first['present'] & (c['gap'] <= MAX_GAP)
        local_motion = scored & (c['packet_rms'] >= 0.)
        valid_target = c['rms'] <= 1.5
        valid_packet = c['packet_rms'] <= 1.5
        within = ~c['late_from_first']
        # Recompute the mean error ratio omitting each single request in turn.
        # This does not select which request to keep or modify the main sample.
        a = first['error'][paired, ZERO]
        b = c['error'][paired, ZERO]
        leave_one = 100.*(1.-(b.sum()-b)/(a.sum()-a))
        yield dict(group=group, method=method,
                   approved=int(approved.sum()), paired_approval_timing=int(local_motion.sum()),
                   target_calm=int((valid_target & local_motion).sum()),
                   packet_calm=int((valid_packet & local_motion).sum()),
                   packet_calm_ontime=int((valid_packet & local_motion & within).sum()),
                   both_calm_ontime=int((valid_target & valid_packet & local_motion & within).sum()),
                   packet_extra_late=int((~within & local_motion).sum()),
                   late_from_open=int((c['late_from_open'] & local_motion).sum()),
                   primary_size=int(paired.sum()), minimum_drop_one=leave_one.min(),
                   maximum_drop_one=leave_one.max(), sign_flips=int(sum(leave_one*gain(a,b) < 0)))


def head_to_head(data, cols, paired, group):
    a, b = (cols[m]['error'][paired, ZERO] for m in MODELS)
    low, high = interval(data['trip'][paired], a, b)
    return dict(group=group, n=int(paired.sum()), stop_over_gru_gain=gain(a,b),
                lo=low, hi=high, stop_lower=int(sum(a>b)), equal=int(sum(a==b)),
                stop_higher=int(sum(a<b)))


def detail_rows(data, cols, common):
    """No absolute timestamps, coordinates or packet vectors in the public trace."""
    for i, trip in enumerate(data['trip']):
        for name in ('first',*MODELS):
            v = cols[name]
            available = v['present'][i]
            reference_ok = v['error'][i,ZERO] >= 0.
            yield dict(voyage=int(trip), request=int(data['row'][i]), method=name,
                       primary=int(common[i]), slot=int(v['slot'][i]),
                       approval=int(v['approved'][i]) if name in MODELS else None,
                       commit_ms=round(1000*v['commitment'][i],4),
                       prep_end_ms=round(1000*v['trigger'][i],4),
                       packet_ms=round(1000*v['received'][i],4) if available else None,
                       target_end_ms=round(1000*v['end'][i],4),
                       within_target=int(v['target'][i]), motion_target=v['rms'][i],
                       motion_packet=v['packet_rms'][i] if v['packet_rms'][i] >= 0. else None,
                       error=v['error'][i,ZERO] if reference_ok else None)


def produce(path, out):
    data = read_matrix(path)
    cols = derived(data)
    core = ('first', *MODELS)
    common = eligible(cols, core)
    results, by_trip, aux, shuffle, profile = [], [], [], [], []
    checks, versus = [], []
    for group, trips in GROUPS.items():
        take = np.isin(data['trip'], trips)
        expected = {'prior':173, 'seen':182}[group]
        require(take.sum() == expected, 'unexpected request count')
        paired = take & common
        checks.extend(diagnostic(data, cols, take, paired, group))
        versus.append(head_to_head(data, cols, paired, group))
        for m in core:
            results.append(dict(group=group, requests=expected, **one(data, cols, paired, m, boot=True)))
            for i in trips:
                voyage = data['trip'] == i
                by_trip.append(dict(group=group, voyage=int(i), requests=int(voyage.sum()),
                                    **one(data, cols, paired & voyage, m)))
            c = cols[m]
            own = take & eligible(cols, (m,))
            profile.append(dict(group=group, method=m, requested=expected, valid=int(own.sum()),
                                no_packet=int((take & ~c['present']).sum()),
                                lag_over_300=int((take & c['present'] & (c['gap']>MAX_GAP)).sum()),
                                no_reference=int((take & c['present'] & (c['error'][:,ZERO]<0.)).sum()),
                                target_hit=int((take & c['target']).sum()),
                                approved=int(sum(take & c['approved'])) if m in MODELS else None,
                                approved_valid=int(sum(own & c['approved'])) if m in MODELS else None,
                                late_from_first=int(sum(take & c['present'] & cols['first']['present'] & c['late_from_first'])),
                                late_from_open=int(sum(take & c['present'] & c['late_from_open']))))
        def sensitivity(kind, rows, methods=core, offset=ZERO):
            for m in methods:
                aux.append(dict(group=group, experiment=kind, shift_ms=CLOCK_MS[offset],
                                **one(data, cols, take & rows, m, offset)))
        for limit in (.1,.2,.4):
            sensitivity(f'wait_{round(limit*1000)}ms', eligible(cols, core, max_gap=limit))
        sensitivity('own_target_block', eligible(cols, core, max_gap=None, target=True))
        sensitivity('simple_controls', eligible(cols, METHODS), METHODS)
        for m in MODELS:
            allowed = eligible(cols, ('first',m)) & cols[m]['approved']
            sensitivity('approved_'+m, allowed, ('first',m))
            shuffle.append(dict(group=group, **shuffle_slots(data, cols, take, m)))
        sensitivity('approved_both', common & cols['gru']['approved'] & cols['stop']['approved'])
        time_rows = eligible(cols, core, all_offsets=True)
        for z in range(len(CLOCK_MS)):
            sensitivity('reference_shift', time_rows, offset=z)
    out.mkdir(parents=True, exist_ok=True)
    for file, table in [('primary',results), ('voyages',by_trip), ('availability',profile),
                        ('sensitivity',aux), ('shuffle',shuffle), ('diagnostics',checks),
                        ('head_to_head',versus), ('requests',list(detail_rows(data,cols,common)))]:
        write_csv(out/(file+'.csv'), table)
    info = dict(lock=check_lock(), v14_pin=PIN14, replay='IMU only; DVL at first timestamp strictly after preparation',
                groups=GROUPS, methods=METHODS, max_gap_s=MAX_GAP, shifts_ms=CLOCK_MS, seed=SEED,
                bootstrap_count=COUNT, rows=len(data['trip']),
                plan_sha256=hashlib.sha256((DOC/'plan.md').read_bytes()).hexdigest(),
                array_sha256={},
                primary=results, availability=profile, shuffle=shuffle)
    with np.load(path,allow_pickle=False) as arrays:
        info['array_sha256']={k:hashlib.sha256(arrays[k].tobytes()).hexdigest() for k in arrays.files}
    (out/'summary.json').write_text(json.dumps(info,allow_nan=False, indent=2)+'\n')
    for r in results:
        print(r['group'],r['method'],r['n'],*(round(r[k],3) for k in
              ['target_gain_pct','packet_rms_gain_pct','gain_pct','lo','hi','elapsed_ms']),
              r['lower'],r['higher'],r['same_packet'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=DOC/'forward.npz')
    p.add_argument('--out',type=Path,default=ROOT/'run/benefit16/report')
    options = p.parse_args()
    produce(options.source, options.out)
