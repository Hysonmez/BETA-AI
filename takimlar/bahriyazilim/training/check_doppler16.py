"""Verify the DVL16 evidence package offline, without PyTorch, SDK or raw data."""
import argparse
from pathlib import Path
import csv
import json

import numpy as np

from .doppler16 import DEV, METHODS, OFFSETS, PAIRS, PREVIOUS, REPORT, ROOT, SEEDS, TRIALS, fit_ids
from .doppler16_report import digest, permutation_score


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def close(a, b):
    np.testing.assert_allclose(float(a), float(b), rtol=0, atol=1e-10)


def check(folder=REPORT):
    meta = json.loads((folder/'summary.json').read_text())
    trials = rows(folder/'permutations.csv')
    trips = rows(folder/'voyages.csv')
    times = rows(folder/'clock.csv')
    for p, sha in meta['inputs'].items():
        path = (ROOT / p).resolve()
        checked(path.is_relative_to(ROOT.resolve()) and digest(path) == sha,
                'Pinned file mismatch: '+p)
    checked(len(trials) == TRIALS+1 and len(trips) == len(trials)*len(DEV), 'Wrong trial count')
    checked(meta['trainings'] == (TRIALS+1)*(len(DEV)+len(PAIRS))*len(SEEDS),
            'Wrong number of fits')
    expected = [dict(held=list(h), train=list(fit_ids(h))) for h in PAIRS+tuple((i,) for i in DEV)]
    checked(meta['fits'] == expected, 'Fold schema mismatch')
    checked(meta['verified'] == dict(outer=11, windows=629, inner_scores=550),
            'Real-label replay has not passed')
    checked(meta['leakage']['duplicate_signatures_across_trips'] == 0 and
            not meta['leakage']['overlapping_intervals'], 'Voyages are not disjoint')
    previous = json.loads((PREVIOUS/'doppler.json').read_text())
    close(trials[0]['nested_gain'], previous['nested']['total']['methods']['nested']['gain'])
    close(trials[0]['rank_gain'], previous['oof']['methods']['rank']['gain'])
    for j, r in enumerate(trials):
        tr = [a for a in trips if int(a['trial']) == j]
        checked(int(r['trial']) == j and int(r['n']) == 629, 'Incomplete trial')
        checked(sorted(int(a['trip']) for a in tr) == list(DEV), 'Incomplete development set')
        for a in tr:
            checked(int(a['n']) == meta['per_trip'][a['trip']]['test'], 'Wrong trip size')
            if j == 0:
                checked(a['selected'] == previous['nested']['chosen'][a['trip']], 'Gate changed')
            checked(a['selected'] in METHODS, 'Unknown gate')
        for m in METHODS:
            checked(int(r['n_'+m]) == sum(a['selected'] == m for a in tr), 'Gate counts')
        for a in tr+[r]:
            checked(int(a['wins'])+int(a['losses']) <= int(a['changes']) <= int(a['n']),
                    'Outcome accounting')
            for method in ('rank', 'nested'):
                close(a[method+'_gain'], 100*(1-float(a[method])/float(a['slow'])))
        for k in ('wins', 'losses', 'changes', 'n'):
            checked(int(r[k]) == sum(int(a[k]) for a in tr), 'Count mismatch')
        for k in ('slow', 'nested', 'rank'):
            close(r[k], sum(int(a['n'])*float(a[k]) for a in tr)/629)
    for k in ('nested_gain','rank_gain','actual_nested_gain','actual_rank_gain'):
        q = permutation_score(float(trials[0][k]), [float(r[k]) for r in trials[1:]])
        for key, value in q.items():
            close(meta['score'][k][key], value)
    for name in ('01-11', '06-09', '01-05+10-11'):
        series = [r for r in times if r['group'] == name]
        checked([int(r['reference_shift_ms']) for r in series] == list(OFFSETS), 'Clock shifts')
        checked(len(set(r['n'] for r in series)) == 1, 'Changing clock subset')
        for r in series:
            for method in ('rank', 'nested'):
                close(r[method+'_gain'], 100*(1-float(r[method])/float(r['slow'])))
        if name == '01-11':
            checked(int(series[0]['n']) == 629, 'Clock subset changed')
            close(series[OFFSETS.index(0)]['nested_gain'], trials[0]['nested_gain'])
    print('DVL16 OK · 21 trials, 231 trip results, 9 reference offsets, 629 windows.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=REPORT)
    check(p.parse_args().folder)
