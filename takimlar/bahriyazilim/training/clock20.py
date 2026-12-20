"""Black-box stream audit. Run with PYTHONPATH=. from the team directory.

The integer replay clock never advances during callback work. This tests
deadline semantics and prefix consistency, not real CPU latency.
"""
import importlib
import json
import sys
from collections import Counter

import numpy as np
from training.continuous110 import check, continuous


def audit(factory):
    counts = Counter()
    now = [0]
    api = factory(clock_ns=lambda: now[0])
    for key, indices, stamps, a in continuous():
        check(key, indices, stamps, a)
        starts = set(indices.tolist())
        baseline = None
        for mode in ('nominal', 'expired'):
            api.reset()
            observations = {}
            planned = {}
            captured = {}
            for seq, stamp in enumerate(stamps[9::10]):
                end = int(stamp)
                now[0] = end
                block = a[10*seq:10*(seq+1)].copy()
                event = api.push_imu(seq, end, block, seq in starts)
                block[:] = np.nan
                if seq in starts:
                    assert event['incoming'] == 'accepted'
                assert event['state'] not in ('reset','aborted'), (key, seq, event)
                if 'passive_target' in event:
                    req=event['request_seq']
                    assert req in starts and req not in planned
                    assert seq+2==event['passive_target']
                    planned[req]=seq+2
                if 'passive_reading' in event:
                    obs=event['passive_reading']
                    req=obs['request_seq']
                    assert req not in captured and planned[req]==obs['target_seq']==seq
                    reference=np.sqrt(np.square(a[seq*10:seq*10+10,:3].astype(float)).sum()/10)
                    assert abs(reference-obs['rms'])<1.e-5
                    captured[req]=obs['rms']
                if event['state'] != 'selected':
                    assert event.get('decision') != 'oner'
                    continue
                origin = event['request_seq']
                j = event['slot']
                assert origin in starts and origin not in observations
                assert 0 <= j <= 8 and seq == origin+j
                assert event['target_seq'] == seq+2
                cutoff = min(int(stamps[origin*10+9])+900000000, end+20000000)
                assert event['release_by_ns'] == cutoff
                yes = event['decision'] == 'oner'
                if yes:
                    assert np.isfinite(event['estimate']) and 0 <= event['estimate'] <= 1.5
                    assert np.isfinite(event['upper']) and event['estimate'] <= event['upper'] <= 1.5
                assert not api.take(dict(event))
                now[0] = cutoff + int(mode=='expired')
                assert bool(api.take(event)) == (yes and mode=='nominal')
                assert not api.take(event)
                observations[origin] = (int(j), yes)
            assert set(observations) == starts == set(captured) == set(planned)
            if mode=='nominal':counts['passive']+=len(captured)
            if mode == 'nominal':
                baseline = observations
            else:
                assert observations == baseline
        # Read truth only after both full recordings have finished replaying.
        for origin, (j, yes) in baseline.items():
            first = 10*(origin+2)
            k = first+10*j
            rms = float(np.sqrt(np.square(a[k:k+10,:3].astype(float)).sum()/10))
            ms = int(stamps[k+9]-stamps[first+9])
            counts['requests'] += 1
            if yes:
                counts['correct' if rms<=1.5 and ms<=900000100 else 'bad'] += 1
                assert stamps[k]-stamps[k-11] >= 40000000
    if hasattr(api, 'close'):
        api.close()
    return dict(counts)


if __name__ == '__main__':
    for mod in sys.argv[1:]:
        print(json.dumps({'class':mod, **audit(importlib.import_module(mod).Delivery)}, sort_keys=True))
