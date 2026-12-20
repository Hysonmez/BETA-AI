"""Post hoc sensitivity of frozen paired V1.4 and V1.6 O1 decisions.

This analysis never loads a network. It pools archived observations, dropping
every segment of a voyage together. It neither fits nor selects anything.
Run python -B -m training.influence16 to verify the committed results.
"""
import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np


DOC = Path(__file__).resolve().parents[1]/'docs/v16'
OUT = DOC/'influence'
INPUTS = {
    'voyages.csv': '7956a4e7755b79ec6fea9c571649733ae5cb6ee138b286c48211070ae26be9f7',
    'board/trace.npz': '3b8a04f26253a7c12069860582c508c9fac078e73701e7c9bb3a7fc22e85cb4e',
}
POHANG = ('04', '05')
LATER = ('20-16-07', '20-18-07', '21-11-31', '21-14-08')
SEGMENTS = {
    'legacy': POHANG + LATER + ('21-19-16', '28-14-13', '28-14-50', '28-16-15')
              + tuple('suffix-'+k for k in LATER),
    'holdout': LATER,
}
LIMIT = 1.5
DEADLINE = .9000001  # Same seconds and floating-point tolerance as replay16.
IX, SLOT, YES, MU, UPPER, FIRST, VALUE, DELAY, POSSIBLE, CPU_MS = range(10)
STATUS = ('withheld', 'correct', 'late', 'wrong', 'wrong_late')


@dataclass(frozen=True)
class Pair:
    group: str
    key: str
    gru: np.ndarray
    v16: np.ndarray

    @property
    def voyage(self):
        return self.key.removeprefix('suffix-')

    @property
    def family(self):
        return 'Pohang' if self.voyage in POHANG else 'CANOE'


def masks(a):
    approved = a[:, YES] == 1
    wrong = approved & (a[:, VALUE] > LIMIT)
    late = approved & (a[:, DELAY] > DEADLINE)
    good = approved & ~wrong & ~late
    return approved, wrong, late, good


def classes(a):
    yes, wrong, late, _ = masks(a)
    return np.select([~yes, wrong & late, wrong, late],
                     ['withheld', 'wrong_late', 'wrong', 'late'], default='correct')


def scores(a):
    baseline = a[:, FIRST].sum()
    if baseline <= 0:
        raise ValueError('zero initial motion')
    yes, wrong, late, correct = masks(a)
    return dict(n=len(a), gain=float(100*(1-a[:, VALUE].sum()/baseline)),
                wait_ms=float(a[:, DELAY].mean()*1000), yes=int(yes.sum()),
                wrong=int(wrong.sum()), late=int(late.sum()), both=int((wrong & late).sum()),
                correct=int(correct.sum()), opportunities=int(a[:, POSSIBLE].sum()))


def validate(pair, references):
    """Check both table summaries and the identity of each paired request."""
    a, b = pair.gru, pair.v16
    for mode, x, cap in (('gru', a, 9), ('v16', b, 8)):
        if (x.ndim != 2 or x.shape[1] != 10 or not len(x) or not np.isfinite(x).all()
                or (x < 0).any() or (np.diff(x[:, IX]) < 50).any()
                or (np.mod(x[:, [IX, SLOT]], 1) != 0).any() or (x[:, SLOT] > cap).any()
                or not np.isin(x[:, [YES, POSSIBLE]], [0, 1]).all()
                or (x[:, MU] > x[:, UPPER]).any()
                or not np.array_equal(x[:, YES], x[:, UPPER] <= LIMIT)
                or ((x[:, VALUE] <= LIMIT) & (x[:, DELAY] <= DEADLINE) & (x[:, POSSIBLE] != 1)).any()):
            raise ValueError(f'invalid {mode} trace for {pair.key}')
        expected = references[pair.group, pair.key, mode]
        for k, value in scores(x).items():
            if not math.isclose(value, float(expected[k]), abs_tol=1.e-8, rel_tol=1.e-10):
                raise ValueError(f'trace differs from voyages.csv: {pair.key} {mode} {k}')
    if not np.array_equal(a[:, [IX, FIRST, POSSIBLE]], b[:, [IX, FIRST, POSSIBLE]]):
        raise ValueError('unpaired requests')
    same = a[:, SLOT] == b[:, SLOT]
    if not np.array_equal(a[same][:, [VALUE, DELAY]], b[same][:, [VALUE, DELAY]]):
        raise ValueError('same slot has inconsistent measurement')


def inputs(doc=DOC):
    data = {f: (doc/f).read_bytes() for f in INPUTS}
    for f, sha in INPUTS.items():
        if hashlib.sha256(data[f]).hexdigest() != sha:
            raise ValueError('source changed: '+f)
    references = {}
    for r in csv.DictReader(io.StringIO(data['voyages.csv'].decode('utf-8'))):
        if r['group'] not in SEGMENTS or r['mode'] not in ('gru', 'v16'):
            continue
        k = r['group'], r['key'], r['mode']
        if k in references:
            raise ValueError('duplicate summary')
        references[k] = r
    expected = {(group, key, m) for group, keys in SEGMENTS.items() for key in keys
                for m in ('gru', 'v16')}
    if set(references) != expected:
        raise ValueError('incomplete voyage manifest')
    result = {}
    with np.load(io.BytesIO(data['board/trace.npz']), allow_pickle=False) as traces:
        for group, keys in SEGMENTS.items():
            result[group] = []
            for k in keys:
                p = Pair(group, k, traces[f'gru.{group}.{k}'], traces[f'stop.{group}.{k}'])
                validate(p, references)
                result[group].append(p)
    return result


def pool(parts):
    if not parts or len({p.group for p in parts}) != 1 or len({p.key for p in parts}) != len(parts):
        raise ValueError('expected distinct segments from exactly one evaluation group')
    return tuple(np.concatenate([getattr(p, m) for p in parts]) for m in ('gru', 'v16'))


def metrics(parts):
    # Weight each recorded request as in replay16; never average percentages.
    a, b = pool(parts)
    u, v = scores(a), scores(b)
    row = dict(n=len(a), voyages=len({p.voyage for p in parts}), segments=len(parts))
    for field in ('gain', 'wrong', 'correct', 'late', 'both', 'yes', 'wait_ms'):
        row['gru_'+field], row['v16_'+field] = u[field], v[field]
        delta = 'gain_pp' if field == 'gain' else field
        row['delta_'+delta] = v[field]-u[field]
    _, a_bad, _, a_hit = masks(a)
    _, b_bad, _, b_hit = masks(b)
    for label, before, after in [('wrong', a_bad, b_bad), ('correct', a_hit, b_hit)]:
        row[label+'_new'] = int((~before & after).sum())
        row[label+'_gone'] = int((before & ~after).sum())
        row[label+'_both_methods'] = int((before & after).sum())
    return row


def partitions(parts):
    """Single whole voyages and their complements, kept in separate groups."""
    for voyage in sorted({p.voyage for p in parts}):
        inside = [p for p in parts if p.voyage == voyage]
        outside = [p for p in parts if p.voyage != voyage]
        if not outside:
            raise ValueError('at least two voyages required')
        yield voyage, inside, outside


def transition(parts):
    a, b = pool(parts)
    before, after = classes(a), classes(b)
    for old in STATUS:
        for new in STATUS:
            mask = (before == old) & (after == new)
            yield dict(gru=old, v16=new, n=int(mask.sum()),
                       same_slot=int((mask & (a[:, SLOT] == b[:, SLOT])).sum()))


def errors(p):
    """Emit all holdout error pairs, including errors removed by the candidate."""
    if p.group != 'holdout':
        raise ValueError('error detail is for holdout only')
    a, b = p.gru, p.v16
    old, new = masks(a)[1], masks(b)[1]
    ca, cb = classes(a), classes(b)
    for i in np.flatnonzero(old | new):
        kind = 'shared' if old[i] and new[i] else 'v16_only' if new[i] else 'gru_only'
        event = dict(voyage=p.voyage, ix=int(a[i, IX]), kind=kind,
                     same_slot=int(a[i, SLOT] == b[i, SLOT]), possible=int(a[i, POSSIBLE]))
        for m, x, c in [('gru', a[i], ca[i]), ('v16', b[i], cb[i])]:
            event[m+'_status'] = str(c)
            event[m+'_slot'] = int(x[SLOT])
            event[m+'_mu'] = float(x[MU])
            event[m+'_upper'] = float(x[UPPER])
            event[m+'_actual'] = float(x[VALUE])
            event[m+'_delay_ms'] = float(x[DELAY]*1000)
            event[m+'_excess'] = float(x[VALUE]-LIMIT)
            event[m+'_headroom'] = float(LIMIT-x[UPPER])
        yield event


def worst(parts):
    """Most adverse movement change, including requests with no approval."""
    top = None
    for p in parts:
        delta = p.v16[:, VALUE]-p.gru[:, VALUE]
        i = int(np.argmax(delta))
        if top is not None and delta[i] <= top['delta_deg_s']:
            continue
        top = dict(group=p.group, voyage=p.voyage, segment=p.key, ix=int(p.gru[i, IX]),
                   first=float(p.gru[i, FIRST]), gru_slot=int(p.gru[i, SLOT]),
                   v16_slot=int(p.v16[i, SLOT]), gru_actual=float(p.gru[i, VALUE]),
                   v16_actual=float(p.v16[i, VALUE]), delta_deg_s=float(delta[i]),
                   gru_status=str(classes(p.gru)[i]), v16_status=str(classes(p.v16)[i]))
    return top


def distances(parts):
    for key, subset in [('all', parts)]+[(k, v) for k, v, _ in partitions(parts)]:
        for family, mode, kinds in [
            ('gru_all', 'gru', ('gru_only', 'shared')),
            ('v16_all', 'v16', ('v16_only', 'shared')),
            ('v16_new', 'v16', ('v16_only',)),
            ('gru_removed', 'gru', ('gru_only',)),
            ('v16_shared', 'v16', ('shared',)),
        ]:
            events = [e for p in subset for e in errors(p) if e['kind'] in kinds]
            row = dict(voyage=key, subset=family, n=len(events),
                       same_slot=sum(e['same_slot'] for e in events),
                       possible=sum(e['possible'] for e in events))
            for field in ('excess', 'headroom'):
                v = [e[mode+'_'+field] for e in events]
                for label, f in [('min', min), ('median', np.median), ('max', max)]:
                    row[field+'_'+label] = float(f(v)) if v else None
            yield row


def as_csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def chart(omitted):
    """Show all omissions. The quantitative scale stays fixed across the two groups."""
    dark, grey, teal, orange = '#17334a', '#445e73', '#006a77', '#ac4816'
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="748" viewBox="0 0 1060 748" role="img" aria-labelledby="title desc">',
        '<title id="title">Seyirleri tek tek çıkarınca kalan farklar</title>',
        '<desc id="desc">V1.6 eksi V1.4. Ana grupta kazanç ve doğru sayısı farkı hep pozitif. '
        'Yanlış öneri sayısının yönü, çıkarılan seyre bağlı.</desc>',
        '<rect width="1060" height="748" fill="#fff"/>',
        '<g font-family="Arial, DejaVu Sans, sans-serif" font-variant-numeric="tabular-nums">',
    ]
    def text(x, y, label, size=15, color=dark, bold=400, anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{bold}" text-anchor="{anchor}">{label}</text>')
    text(25, 36, 'Tek bir seyri çıkarınca fark nasıl değişiyor?', 25, bold=700)
    text(25, 63, 'Kalan isteklerde V1.6 − V1.4. Yanlış öneri sütununda eksi değer, daha az hata demektir.', 16, grey)
    text(25, 101, 'Çıkarılan seyir', 15, bold=700)
    text(212, 101, 'Kalan', 15, bold=700, anchor='end')
    columns = [
        ('delta_gain_pp', 'Hareket kazancı (puan)', 308, 464, 40),
        ('delta_wrong', 'Yanlış öneri (adet)', 603, 725, 11),
        ('delta_correct', 'Zamanında doğru (adet)', 787, 1024, 1.55),
    ]
    for _, title, origin, right, _ in columns:
        text(right-111, 101, title, 15, bold=700, anchor='middle')
    for code, label, start in [('legacy', 'Ana test  ·  10 seyir', 115),
                               ('holdout', 'Yeni CANOE kesitleri  ·  4 seyir', 500)]:
        rows = [r for r in omitted if r['group'] == code]
        out.append(f'<rect x="15" y="{start}" width="1030" height="33" rx="4" fill="#e4eff4"/>')
        text(25, start+22, label, 15, bold=700)
        for i, row in enumerate(rows):
            y = start+57+i*34
            if i % 2:
                out.append(f'<rect x="15" y="{y-22}" width="1030" height="34" fill="#f6f9fb"/>')
            k = row['omitted']
            text(25, y, ('Pohang ' if k in POHANG else '')+k, 15, bold=600)
            text(212, y, row['n'], 15, grey, anchor='end')
            for key, _, origin, right, scale in columns:
                v = row[key]
                delta = v*scale
                c = teal if (v < 0 if key == 'delta_wrong' else v > 0) else orange
                out.append(f'<path d="M{origin} {y-22}v34" stroke="#aac0cd"/>')
                out.append(f'<rect x="{origin+min(delta,0):.2f}" y="{y-11}" width="{abs(delta):.2f}" '
                           f'height="11" rx="2" fill="{c}"/>')
                signed = f'{v:+.3f}' if key == 'delta_gain_pp' else f'{v:+d}'
                text(right, y, signed.replace('.', ',').replace('-', '−'), 15, c, 700, 'end')
    text(25, 717, 'Her seyrin ana kesiti ve devamı birlikte çıkarıldı. Kararlar sabit kaldı.', 15, grey)
    out.append('</g></svg>')
    return '\n'.join(out)+'\n'


def run():
    data = inputs()
    families, singles, omitted, switches, losses = [], [], [], [], []
    report = dict(inputs=INPUTS, groups={})
    for group, parts in data.items():
        full = metrics(parts)
        families.append(dict(group=group, family='all', **full))
        for family in sorted({p.family for p in parts}):
            families.append(dict(group=group, family=family,
                                 **metrics([p for p in parts if p.family == family])))
        for key, inside, outside in partitions(parts):
            chosen, rest = metrics(inside), metrics(outside)
            singles.append(dict(group=group, family=inside[0].family, voyage=key,
                                pieces='+'.join(p.key for p in inside), **chosen))
            omitted.append(dict(group=group, omitted=key, omitted_n=chosen['n'],
                                omitted_segments=chosen['segments'], **rest))
            losses.append(worst(inside))
        switches.extend(dict(group=group, **r) for r in transition(parts))
        summary = dict(pooled=full)
        for label, rows, key in [('leave_one_out', omitted, 'omitted'), ('per_voyage', singles, 'voyage')]:
            scoped = [r for r in rows if r['group'] == group]
            summary[label] = {}
            for metric in ('delta_gain_pp', 'delta_wrong', 'delta_correct'):
                values = [r[metric] for r in scoped]
                extremes = {}
                for name, target in [('min', min(values)), ('max', max(values))]:
                    extremes[name] = dict(value=target, voyages=[r[key] for r in scoped if r[metric] == target])
                summary[label][metric] = dict(**extremes, positive=sum(v > 0 for v in values),
                                             negative=sum(v < 0 for v in values),
                                             equal=sum(v == 0 for v in values))
        report['groups'][group] = summary
    error_rows = [row for p in data['holdout'] for row in errors(p)]
    outputs = {name+'.csv': as_csv(rows) for name, rows in [
        ('families', families), ('voyages', singles), ('omitted', omitted), ('transitions', switches),
        ('holdout_errors', error_rows), ('distances', list(distances(data['holdout']))), ('worst', losses)]}
    outputs['summary.json'] = json.dumps(report, indent=2, allow_nan=False)+'\n'
    outputs['influence.svg'] = chart(omitted)
    return outputs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='generate the diagnostic tables')
    args = parser.parse_args()
    files = run()
    if args.write:
        OUT.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        path = OUT/name
        if args.write:
            path.write_text(text, encoding='utf-8')
        elif text != path.read_text(encoding='utf-8'):
            raise RuntimeError('diagnostic table mismatch: '+name)
    print('Created' if args.write else 'Verified', len(files), 'diagnostic files')
