"""Frozen V1.4 GRU replay under MITO-like processing. Offline CPU only."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from src.mission10 import Planner
from src.predict09 import Candidate
from .build_mito16 import GROUPS, OUT, ROOT, STAGES
from .eval14 import check, datasets

DEADLINE = .9000001  # V1.4 floating point tolerance
LIMIT = 1.5


def replay(model, ix, histories, sensor_labels):
    """The scheduler sees current history and its own past measurements only."""
    policy = Planner(model)
    decisions = []
    for i, origin in enumerate(ix):
        if i and origin-ix[i-1] != 50:
            policy.reset()
        for slot in range(10):
            result = policy.evaluate(histories[i, slot:slot+20], slot)
            if result['fallback']:
                raise RuntimeError('forecast fallback')
            if result['state'] == 'selected':
                break
        if result['state'] != 'selected' or slot != result['slot']:
            raise RuntimeError('no target')
        decisions.append((slot, result['decision'] == 'oner', result['estimate'], result['upper']))
        policy.cal.observe(result['estimate'], float(sensor_labels[i, slot]))
    return np.array(decisions, dtype=np.float64)


def score(paths, truth, baseline, delay, labels, histories):
    """Rows include the cross-counts needed to distinguish drift in labels vs decisions."""
    slot = paths[:, 0].astype(int)
    index = (np.arange(len(paths)), slot)
    mu, bound = paths[:, 2:].T
    approved = paths[:, 1].astype(bool)
    np.testing.assert_array_equal(approved, bound <= LIMIT)
    selected = truth[index]
    possible = ((truth <= LIMIT) & (delay <= DEADLINE)).any(axis=1)
    timely = delay[index] <= DEADLINE
    good = selected <= LIMIT
    usable = good & timely
    hits = approved & usable
    original = (np.arange(len(paths)), baseline[:, 0].astype(int))
    original_approved = baseline[:, 1].astype(bool)
    original_hits = original_approved & (truth[original] <= LIMIT) & (delay[original] <= DEADLINE)
    movement = np.sqrt((histories[:, :20].astype(float)**2).sum(2).mean(1))
    record = dict(
        n=len(slot), opportunity=int(possible.sum()),
        missed_time_or_motion=int((possible & ~usable).sum()),
        high_prediction=int((usable & (mu > LIMIT)).sum()),
        blocked_margin=int((usable & (mu <= LIMIT) & ~approved).sum()),
        correct=int(hits.sum()), approvals=int(approved.sum()),
        over_limit=int((~good & approved).sum()), late=int((~timely & approved).sum()),
        both=int((~good & ~timely & approved).sum()),
        motion_gain_pct=round(float(100*(1-selected.mean(dtype='d')/truth[:, 0].mean(dtype='d'))), 5),
        wait_ms=round(float(1000*delay[index].mean()), 3),
        target_mae_dps=round(float(abs(selected-mu).mean()), 6),
        selected_mean_dps=round(float(selected.mean(dtype='d')), 6),
        past_median_dps=round(float(np.median(movement)), 6),
        rms_p01_dps=round(float(np.quantile(labels, .01)), 6),
        slot_changed=int((slot != baseline[:, 0]).sum()),
        approval_changed=int((approved != baseline[:, 1]).sum()),
        added_approvals=int((approved & ~original_approved).sum()),
        lost_approvals=int((~approved & original_approved).sum()),
        added_hits=int((hits & ~original_hits).sum()),
        lost_hits=int((~hits & original_hits).sum()),
        target_switches=int(((labels <= LIMIT) != (truth <= LIMIT)).sum()),
        sensor_under_only=int(((labels <= LIMIT) & (truth > LIMIT)).sum()),
        sensor_over_only=int(((labels > LIMIT) & (truth <= LIMIT)).sum()),
        rms_difference_dps=round(float(abs(labels-truth).mean(dtype='d')), 6),
    )
    if record['opportunity'] != sum(record[k] for k in
            ('missed_time_or_motion', 'high_prediction', 'blocked_margin', 'correct')):
        raise ValueError('incomplete decomposition')
    if record['correct'] != record['approvals']-record['over_limit']-record['late']+record['both']:
        raise ValueError('approval mismatch')
    if (record['added_approvals'] + record['lost_approvals'] != record['approval_changed']
            or record['added_hits']-record['lost_hits'] != record['correct'] - original_hits.sum()
            or record['sensor_over_only']+record['sensor_under_only'] != record['target_switches']):
        raise ValueError('transition mismatch')
    return record


def evaluate(folder=OUT):
    model = Candidate()
    ref = json.loads((ROOT/'docs/v14/board/cpu-choices.json').read_text())
    frozen = {(group, k, i): r[0] for group, rows in ref.items() for k, i, r in rows}
    records, checks = [], {}
    with np.load(folder/'chains.npz', allow_pickle=False) as arrays:
        for group in GROUPS + ('mito',):
            collected = {}
            stages = ('native', 'weighted') if group == 'mito' else ('native',) + STAGES
            checked = 0
            for key, ix, raw_g, raw_y, t in datasets(group):
                np.testing.assert_array_equal(ix, arrays[f'{group}_{key}_ix'])
                for stage in stages:
                    if stage == 'native':
                        g, y = raw_g, raw_y
                    else:
                        prefix = f'{group}_{key}_{stage}_'
                        g, y = arrays[prefix+'g'], arrays[prefix+'y']
                    check(ix, g, y, t)
                    paths = replay(model, ix, g, y)
                    if stage == 'native':
                        reference = np.array([frozen[group, key, int(i)] for i in ix])
                        np.testing.assert_array_equal(paths[:, :2], reference)
                        baseline = paths
                        checked += len(ix)
                    # Evaluate a fixed decision trace under both label conventions.
                    for view in (('source',) if stage == 'native' else ('source', 'sensor')):
                        target = raw_y if view == 'source' else y
                        args = (paths, target, baseline, t, y, g)
                        records.append(dict(group=group, voyage=key, stage=stage, target=view,
                                            **score(*args)))
                        collected.setdefault((stage, view), []).append(args)
            for (stage, view), runs in collected.items():
                total = score(*(np.concatenate(xs) for xs in zip(*runs)))
                records.append(dict(group=group, voyage='all', stage=stage, target=view, **total))
            checks[group] = checked
    if checks != {'fresh': 859, 'prior': 173, 'mito': 535}:
        raise ValueError('unexpected sizes')
    return records, checks


def outputs(folder=OUT):
    results, counts = evaluate(folder)
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=results[0].keys(), lineterminator='\n')
    w.writeheader()
    w.writerows(results)
    manifest = dict(source_decisions_matched=counts, limits=dict(motion_dps=LIMIT, wait_s=DEADLINE),
                    chained_inputs_sha256=hashlib.sha256((folder/'chains.npz').read_bytes()).hexdigest(),
                    gru_sha256=hashlib.sha256((ROOT/'model/gru09.onnx').read_bytes()).hexdigest(),
                    settings_sha256=hashlib.sha256((ROOT/'model/choice09.json').read_bytes()).hexdigest())
    return {'comparison.csv': out.getvalue(), 'audit.json': json.dumps(manifest, indent=2)+'\n'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=OUT)
    parser.add_argument('--write', action='store_true', help='regenerate derived summaries')
    args = parser.parse_args()
    for file, content in outputs(args.folder).items():
        target = args.folder/file
        if args.write:
            target.write_text(content)
        elif target.read_text() != content:
            raise ValueError(f'check failed: {target.name}')
        print('created' if args.write else 'matched', target.name)


if __name__ == '__main__':
    main()
