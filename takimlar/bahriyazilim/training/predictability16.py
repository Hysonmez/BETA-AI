"""Fixed V1.4 / V1.6 DMIAN 01–05 diagnostics. Does not calibrate a new operating point."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from src.mission10 import Planner as GRU
from src.predict09 import Candidate
from src.stop16 import Planner as Stop
from .build_predictability16 import ROOT, TRIPS, OUT, LIMIT

DEADLINE = .9000001
LOCK = {
    'model/gru09.onnx': '4ae4be1151a82b3a1ec8c261de032fc9e793a789c7957e7bf64dfc150718da16',
    'model/choice09.json': '0f23692a463ae170e5272abad527305d65e69c914d741dd83136d72bca5850f5',
    'model/v16/decision.json': 'da16f3040b7fbc5d09f90a4380db11cc04743b3857fd3b1729b9cc22e3b3b6b4',
    'model/v16/stop-1602.onnx': 'e2184d3f76b3dc85c3ea6d9895dcbea63d5a50ce45d2b5d8ff5fdb61ce6295b8',
    'src/stop16.py': 'ef1ee183b44d4143731d2775ecefa1e6f632416099ed35a473432fab5fceb741',
    'src/mission10.py': '04f2f43757b6f855b09f6d8389b2649afd979c24bbdb759c40b1243f51cb751a'
}


def checked_inputs(folder):
    for path, sha in LOCK.items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != sha:
            raise ValueError('frozen comparator changed: '+path)
    series = {}
    with np.load(folder/'blocks.npz', allow_pickle=False) as z:
        for i in TRIPS:
            d = {k.split('_', 1)[1]: z[k] for k in z if k.startswith(f'{i}_')}
            if (not all(np.isfinite(v).all() and len(v) == len(d['g']) for v in d.values())
                    or np.any(np.diff(d['end']) <= 0) or d['g'].shape[1:] != (3,)):
                raise ValueError('invalid continuous series')
            ix, _ = origins(d['end'], 0)
            h = ix[:, None] + np.arange(-19, 10)
            c = ix[:, None] + np.arange(2, 12)
            with np.load(ROOT/'data'/f'motion11-{i}.npz', allow_pickle=False) as ref:
                np.testing.assert_array_equal(ix, ref['ix'])
                np.testing.assert_array_equal(d['g'][h], ref['g'])
                for k in ('imu2', 'imu3', 'speed'):
                    np.testing.assert_array_equal(d[k][c], ref[k])
                np.testing.assert_array_equal(d['end'][c]-d['end'][c[:, :1]], ref['t'])
            series[i] = d
    return series


def origins(end, phase):
    if phase not in range(50):
        raise ValueError('expected a 0–49 phase')
    requested = np.arange(19+phase, len(end)-11, 50)
    dt = np.diff(end)[requested[:, None]+np.arange(-19, 11)]
    ok = np.all(np.abs(dt-.10) <= .06, 1)
    return requested[ok], int((~ok).sum())


def run_length(safe, pos):
    """Count neighbors outside the request too. Only for retrospective diagnostics."""
    if not safe[pos]:
        return 0
    a = b = pos
    while a > 0 and safe[a-1]:
        a -= 1
    while b+1 < len(safe) and safe[b+1]:
        b += 1
    return int(b-a+1)


def midrank(x):
    """Rows are ranked independently. Ties share the arithmetic mean of their ranks."""
    lower = (x[:, :, None] < x[:, None, :]).sum(1)
    equal = (x[:, :, None] == x[:, None, :]).sum(1)
    return 1.+lower+(equal-1)*.5


def order_stats(truth, pred):
    """Spearman within the ten candidates; the predictor has only the initial 20 blocks."""
    if truth.shape != pred.shape or truth.ndim != 2:
        raise ValueError('unaligned horizons')
    actual, forecast = midrank(truth), midrank(pred)
    a = actual-actual.mean(1, keepdims=True)
    b = forecast-forecast.mean(1, keepdims=True)
    den = np.sqrt((a*a).sum(1)*(b*b).sum(1))
    rho = np.divide((a*b).sum(1), den, out=np.full(len(a), np.nan), where=den > 0)
    rows = np.arange(len(a))
    best = pred.argmin(1)
    return dict(rho=rho, actual_rank_at_forecast_min=actual[rows, best],
                forecast_rank_at_actual_min=forecast[rows, truth.argmin(1)],
                chosen_min_correct=truth[rows, best] == truth.min(1),
                mean_abs_rank_error=np.abs(actual-forecast).mean(1))


def replay(app, speed, g, ix):
    """Use the original streaming decisions and feed back the selected label only after commitment."""
    app.reset()
    rows, forecasts, ranks = [], [], []
    for i, origin in enumerate(ix):
        if i and origin-ix[i-1] != 50:
            app.reset()
        for j in range(app.profile.cap+1):
            end = origin+j
            history = g[end-19:end+1]
            if j == 0 and isinstance(app, Stop):
                # Call the exact decision function once, retaining both diagnostic heads.
                z = app.net.infer(history[None])[0]
                r = app.decide(z, 0)
                forecasts.append(z[:10])
                ranks.append(-z[10:20])
            else:
                r = app.evaluate(history, j)
                if j == 0:
                    forecasts.append(r['forecast'])
            if r['fallback']:
                raise RuntimeError('unexpected inference fallback')
            if r['state'] == 'selected':
                break
        if r['state'] != 'selected':
            raise RuntimeError('uncommitted request')
        rows.append((j, r['decision'] == 'oner', r['estimate'], r['upper']))
        # Next request starts 50 blocks later. Its earliest history begins after this result.
        app.cal.observe(r['estimate'], float(speed[origin+j+2]))
    out = {'speed': np.asarray(forecasts)}
    if ranks:
        out['rank'] = np.asarray(ranks)
    return np.asarray(rows, dtype=float), out


def opportunities(trip, ix, d):
    end, speed = d['end'], d['speed']
    c = ix[:, None]+np.arange(2, 12)
    y = speed[c]
    delay = end[c]-end[c[:, :1]]
    safe = speed <= LIMIT
    calm = safe[c]
    usable = calm & (delay <= DEADLINE)
    either = calm.any(1)
    timely = usable.any(1)
    events = []
    for n in np.flatnonzero(either):
        # For a late-only request preserve the late block but exclude it from on-time rates.
        j = int(np.flatnonzero(calm[n])[0])
        k = int(c[n, j])
        two = d['imu2'][k]
        three = d['imu3'][k]
        agree = (d['imu2'][c[n]] >= 0) & (d['imu2'][c[n]] <= LIMIT)
        agree &= (d['imu3'][c[n]] >= 0) & (d['imu3'][c[n]] <= LIMIT)
        lengths = [run_length(safe, p) for p in c[n][calm[n]]]
        events.append(dict(
            trip=trip, origin=int(ix[n]), feasible=int(timely[n]), first_slot=j,
            first_target=k, in_window=int(calm[n].sum()), timely_slots=int(usable[n].sum()),
            within_stop_cap=int(usable[n, :9].any()),
            first_run=lengths[0], longest_touching=max(lengths),
            before_left=int(safe[k-1] and j == 0),
            after_right=int(calm[n, -1] and c[n, -1]+1 < len(safe) and safe[c[n, -1]+1]),
            rms_two_before=round(speed[k-2], 6), preparation=round(speed[k-1], 6),
            calm_at_decision=int(safe[k-2]), calm_in_preparation=int(safe[k-1]),
            first_sample_lead_ms=round((d['start'][k]-end[k-2])*1000, 5),
            completed_lead_ms=round((end[k]-end[k-2])*1000, 5),
            first_delay_ms=round(delay[n, j]*1000, 5), imu1=round(speed[k], 6),
            imu2=round(two, 6), imu3=round(three, 6),
            imu2_skew_ms=round(d['skew2'][k], 5), imu3_skew_ms=round(d['skew3'][k], 5),
            match2=int(two >= 0), match3=int(three >= 0),
            agree2=int(0 <= two <= LIMIT), agree3=int(0 <= three <= LIMIT),
            all3_first=int(agree[j]), all3_any=int((usable[n] & agree).any()),
            samples_in_100ms=int(d['count'][k]), rms_100ms=round(d['alt'][k], 6),
            agree_100ms=int(0 <= d['alt'][k] <= LIMIT),
            first_span_ms=round((end[k]-d['start'][k])*1000, 5)))
    return y, delay, timely, usable, events


def summarize_events(events):
    rows = [r for r in events if r['feasible']]
    by = lambda k: sum(r[k] for r in rows)
    return dict(possible_ignoring_delay=len(events), possible=len(rows), within_stop_cap=by('within_stop_cap'),
                first_matched2=by('match2'), first_matched3=by('match3'),
                first_calm2=by('agree2'), first_calm3=by('agree3'),
                first_all3=by('all3_first'), any_all3=by('all3_any'),
                single_inside=sum(r['in_window'] == 1 for r in rows),
                single_even_outside=sum(r['longest_touching'] == 1 for r in rows),
                first_calm_two_before=by('calm_at_decision'), first_calm_one_before=by('calm_in_preparation'),
                first_calm_100ms=by('agree_100ms'))


def model_rows(trip, ix, paths, y, delay, possible, usable, forecasts, source):
    rows = []
    ranks = midrank(y)
    for n, origin in enumerate(ix):
        slot, yes, mu, upper = paths[n]
        j = int(slot)
        good = bool(usable[n, j])
        if bool(yes) != (upper <= LIMIT):
            raise ValueError('decision mismatch')
        target = int(origin)+j+2
        rows.append(dict(trip=trip, origin=int(origin), possible=int(possible[n]), slot=j,
                         target=target, imu2=source['imu2'][target], imu3=source['imu3'][target],
                         alternate_100ms=source['alt'][target],
                         approved=int(yes), selected_ok=int(good), correct=int(good and yes),
                         high_mu=int(good and mu > LIMIT),
                         margin=int(good and mu <= LIMIT and not yes),
                         missed_slot=int(possible[n] and not good),
                         wrong=int(yes and y[n, j] > LIMIT),
                         late=int(yes and delay[n, j] > DEADLINE),
                         chosen_dps=y[n, j], initial_dps=y[n, 0], delay_ms=delay[n, j]*1000,
                         chosen_rank=ranks[n, j], initial_mu=forecasts['speed'][n, j],
                         commit_mu=mu, upper=upper))
    return rows


def summarize_model(rows):
    total = lambda k: sum(r[k] for r in rows)
    fields = ('possible', 'selected_ok', 'missed_slot', 'high_mu', 'margin', 'approved',
              'correct', 'wrong', 'late')
    d = {k: total(k) for k in fields}
    if d['possible'] != d['missed_slot']+d['high_mu']+d['margin']+d['correct']:
        raise ValueError('miss accounting')
    d['n'] = len(rows)
    d['selected_confirmed'] = sum(
        r['selected_ok'] and all(0 <= r[k] <= LIMIT for k in ('imu2', 'imu3', 'alternate_100ms'))
        for r in rows)
    d['motion_gain_pct'] = round(100*(1-total('chosen_dps')/total('initial_dps')), 5)
    d['mean_delay_ms'] = round(total('delay_ms')/len(rows), 4)
    return d


def csv_text(records):
    target = io.StringIO()
    writer = csv.DictWriter(target, fieldnames=records[0].keys(), lineterminator='\n')
    writer.writeheader()
    for row in records:
        writer.writerow({k: round(float(v), 6) if isinstance(v, (np.floating, float)) else v
                         for k, v in row.items()})
    return target.getvalue()


def comparisons(methods, d, trip, phase, reference):
    ix, excluded = origins(d['end'], phase)
    y, delay, possible, usable, events = opportunities(trip, ix, d)
    decisions, orders = {}, {}
    for name, app in methods.items():
        paths, heads = replay(app, d['speed'], d['g'], ix)
        if phase == 0:
            # Deliberately read the five prior keys only.
            ref = reference[f'{name}.prior.DMIAN-{trip:02d}']
            np.testing.assert_array_equal(np.column_stack((ix, paths[:, :2])), ref)
        decisions[name] = model_rows(trip, ix, paths, y, delay, possible, usable, heads, d)
        for label, ahead in heads.items():
            orders[name+'_'+label] = order_stats(y, ahead)
    return decisions, orders, events, excluded


def combine_phase(parts, phase):
    decisions = {}
    for method in ('gru', 'stop'):
        decisions[method] = [r for item in parts for r in item[0][method]]
    events = [r for item in parts for r in item[2]]
    excluded = sum(item[3] for item in parts)
    eligible = np.array([bool(r['possible']) for r in decisions['gru']])
    order_rows = []
    for head in parts[0][1]:
        order = {field: np.concatenate([r[1][head][field] for r in parts])
                 for field in parts[0][1][head]}
        for subset, mask in [('all', np.ones(len(eligible), bool)), ('opportunity', eligible)]:
            sel = mask & np.isfinite(order['rho'])
            if not sel.any():
                raise ValueError('empty rank comparison')
            means = {k: float(v[sel].mean()) for k, v in order.items()}
            order_rows.append(dict(phase=phase, head=head, subset=subset, n=int(mask.sum()),
                                   nonconstant=int(sel.sum()), **means))
    phases = []
    for name, rows in decisions.items():
        phases.append(dict(phase=phase, method=name, excluded=excluded, **summarize_model(rows)))
    return phases, order_rows, events, decisions


def summaries(folders, phases, events, decisions, approvals):
    baseline = {key: summarize_model(rows) for key, rows in decisions.items()}
    above = []
    for name, rows in decisions.items():
        chosen = [r for r in rows if r['selected_ok']]
        above.append(dict(method=name, correct_slot=len(chosen),
                          mu_min=round(float(min(r['commit_mu'] for r in chosen)), 6),
                          mu_median=round(float(np.median([r['commit_mu'] for r in chosen])), 6),
                          mu_max=round(float(max(r['commit_mu'] for r in chosen)), 6)))
    pairs = list(zip(decisions['gru'], decisions['stop']))
    if any((a['trip'], a['origin']) != (b['trip'], b['origin']) for a, b in pairs):
        raise ValueError('alignment')
    paired = dict(both_good=sum(a['selected_ok'] and b['selected_ok'] for a, b in pairs),
                  only_gru_good=sum(a['selected_ok'] and not b['selected_ok'] for a, b in pairs),
                  only_stop_good=sum(b['selected_ok'] and not a['selected_ok'] for a, b in pairs),
                  neither_good=sum(a['possible'] and not a['selected_ok'] and not b['selected_ok']
                                   for a, b in pairs),
                  same_slot=sum(a['slot'] == b['slot'] for a, b in pairs))
    sweep = {}
    for name in decisions:
        s = [r for r in phases if r['method'] == name]
        profiles = {}
        for key in ('n', 'possible', 'selected_ok', 'selected_confirmed', 'high_mu', 'margin', 'approved', 'correct', 'wrong',
                    'motion_gain_pct'):
            vals = [r[key] for r in s]
            profiles[key] = dict(low=min(vals), median=float(np.median(vals)), high=max(vals))
        offers = [r for r in approvals if r['method'] == name]
        unique = {(r['trip'], r['target']) for r in offers}
        profiles['offer_phases'] = len({r['phase'] for r in offers})
        profiles['correct_phases'] = len({r['phase'] for r in offers if r['correct']})
        profiles['distinct_offered_targets'] = len(unique)
        profiles['distinct_correct_targets'] = len({(r['trip'], r['target']) for r in offers if r['correct']})
        sweep[name] = profiles
    g = [r for r in phases if r['method'] == 'gru']
    s = [r for r in phases if r['method'] == 'stop']
    sweep['stop_vs_gru'] = {k: dict(win=sum(v[k] > u[k] for u, v in zip(g, s)),
                                    tie=sum(v[k] == u[k] for u, v in zip(g, s)),
                                    loss=sum(v[k] < u[k] for u, v in zip(g, s)))
                            for k in ('selected_ok', 'selected_confirmed', 'motion_gain_pct')}
    sweep['unique_starts'] = sum(r['n'] for r in g)
    sweep['excluded'] = sum(r['excluded'] for r in g)
    on_time = [r for r in events if r['feasible']]
    timing = {}
    for key in ('first_sample_lead_ms', 'completed_lead_ms', 'first_span_ms', 'samples_in_100ms'):
        v = [r[key] for r in on_time]
        timing[key] = dict(low=min(v), median=float(np.median(v)), high=max(v))
    checks = {k: hashlib.sha256((folders/k).read_bytes()).hexdigest()
              for k in ('blocks.npz', 'timing.csv')}
    report = dict(inputs=checks, phase_zero=baseline, zero_pairs=paired, selected_mu=above,
                  first_target=summarize_events(events), timing=timing, all_phases=sweep)
    return json.dumps(report, indent=2, allow_nan=False, default=lambda z: z.item())+'\n'


def outputs(folder):
    series = checked_inputs(folder)
    methods = {'gru': GRU(Candidate()), 'stop': Stop()}
    phases, ranks, agreement, approvals = [], [], [], []
    with np.load(ROOT/'docs/v16/choices.npz', allow_pickle=False) as frozen:
        for phase in range(50):
            parts = [comparisons(methods, series[i], i, phase, frozen) for i in TRIPS]
            rows, order, events, decisions = combine_phase(parts, phase)
            phases.extend(rows)
            ranks.extend(order)
            agreement.append(dict(phase=phase, **summarize_events(events)))
            approvals.extend(dict(phase=phase, method=method, **r)
                             for method, seq in decisions.items() for r in seq if r['approved'])
            if phase == 0:
                zero_events, zero_decisions = events, decisions
    summary = summaries(folder, phases, zero_events, zero_decisions, approvals)
    details = [dict(method=name, **r) for name, rows in zero_decisions.items() for r in rows]
    return {'phases.csv': csv_text(phases), 'ranks.csv': csv_text(ranks),
            'agreement.csv': csv_text(agreement), 'events.csv': csv_text(zero_events),
            'slots.csv': csv_text(details), 'approvals.csv': csv_text(approvals),
            'summary.json': summary}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=OUT)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    for name, text in outputs(args.folder).items():
        dest = args.folder/name
        if args.write:
            dest.write_text(text)
        elif dest.read_text() != text:
            raise ValueError('different results: '+name)
        print('created' if args.write else 'matched', name)
