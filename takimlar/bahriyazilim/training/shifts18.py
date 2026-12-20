"""Matched stress test on synthetic joins of already published real windows.

This isolates the V1.8 router. The experts retain their source histories. No
regime label, join marker, or future value enters the continuous router.
"""
import argparse
import csv
from dataclasses import replace
import hashlib
import io
from pathlib import Path

import numpy as np

from .replay17 import app, baseline, cases, DOC
from src.ensemble18 import agreement

OUT = DOC.parent / 'v18' / 'shifts'
PLAN_SHA = '805a28def55d0869c557167c33072805d5d5daa21fd9feb6b24e24371b93588e'
NAMES = ('v17', 'v16', 'v14cap8')
ARMS = ('v17', 'reset', 'carry')
# label, source group, source key, start offset, requests
SCHEDULE = {
    'A': [segment for j in range(9) for segment in (
        ('calm', 'legacy', '21-14-08', 40*j, 40),
        ('rough', 'external', 'zenodo18390431', 40*j, 40))],
    'B': [segment for j, (boat, off) in enumerate(
        [(2, 0), (2, 20), (3, 0), (4, 0), (4, 20), (5, 0)]) for segment in (
        ('rough', 'prior', f'DMIAN-{boat:02d}', off, 20),
        ('calm', 'fresh', '20-18-07', 20*j, 20))],
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_sources():
    require(hashlib.sha256((OUT/'plan.md').read_bytes()).hexdigest() == PLAN_SHA, 'plan modified')
    need, assigned = {}, {}
    for name, schedule in SCHEDULE.items():
        for _, group, key, start, count in schedule:
            tag = group, key
            require(assigned.setdefault(tag, name) == name, 'source shared across sequences')
            require(need.get(tag, 0) == start, 'source reused or out of order')
            need[tag] = start+count
    require(sum(need.values()) == 960, 'schedule size')
    cap = app('v14')
    cap.profile = replace(cap.profile, cap=8)
    out = {}
    with np.load(DOC/'board'/'trace.npz', allow_pickle=False) as board:
        for group in sorted({k[0] for k in need}):
            for key, ix, g, y, dt in cases(group):
                tag = group, key
                if tag not in need:
                    continue
                n = need[tag]
                ix, g, y, dt = ix[:n], g[:n], y[:n], dt[:n]
                require(len(ix) == n and np.all(np.diff(ix) == 50), 'nonconsecutive source')
                baseline.check(ix, g, y, dt)
                v14 = baseline.series(cap, key, ix, g, y, dt)
                rows = [board[f'{name}.{group}.{key}'][:n] for name in NAMES[:2]] + [v14]
                cube = np.stack(rows, axis=1)
                require(cube.shape == (n, 3, 10) and np.isfinite(cube).all(), 'expert trace')
                require(np.all(cube[:, :, 0] == ix[:, None]), 'task mismatch')
                require(np.isin(cube[:, :, 2], (0, 1)).all(), 'approval flag')
                require(np.array_equal(cube[:, :, 2], cube[:, :, 4] <= baseline.LIMIT), 'approval rule')
                require(np.isin(cube[:, :, 1], np.arange(9)).all(), 'late slot')
                slot = cube[:, :, 1].astype(int)
                for col, expected in [(5, y[:, 0, None]), (6, y[np.arange(n)[:, None], slot]),
                                      (7, dt[np.arange(n)[:, None], slot])]:
                    require(np.allclose(cube[:, :, col], expected, atol=1.e-6, rtol=1.e-6), 'label alignment')
                out[tag] = (np.ascontiguousarray(g[:, :20], dtype=np.float32), cube)
    require(set(out) == set(need), 'missing source')
    return out


def veto_for(model, slots, offers):
    """Release in decision order; a subsequent reference choice is unavailable."""
    now = int(slots[model])
    visible = [int(slot) if slot <= now else -1 for slot in slots]
    decisions = [bool(offers[k]) if slot >= 0 else None for k, slot in enumerate(visible)]
    return agreement(model, visible, decisions)


def replay(sources):
    from src.route18 import Router
    records = []
    for seq, schedule in SCHEDULE.items():
        routers = {'reset': Router(), 'carry': Router()}
        for leg, (regime, group, key, start, length) in enumerate(schedule):
            histories, trace = sources[group, key]
            routers['reset'].reset()
            for local in range(length):
                index = start+local
                hist = histories[index]
                # Both decisions precede access to this row of outcomes.
                choices = {name: r.begin(hist.copy()) for name, r in routers.items()}
                # Snapshot scalar outputs before the feedback step can mutate state.
                choices = {name: dict(value) for name, value in choices.items()}
                current = trace[index]
                scores = {name: int(r['model']) for name, r in choices.items()}
                require(all(0 <= v <= 2 for v in scores.values()), 'model index')
                require(leg or scores['reset'] == scores['carry'], 'startup should be matched')
                require(local or choices['reset']['past'] == 0, 'reset history')
                slots, offered = current[:, 1], current[:, 2]
                veto = {arm:veto_for(idx, slots, offered) for arm, idx in scores.items()}
                # The veto changes the released suggestion only. Shadow losses
                # must use each expert's own untouched recommendation.
                rms, elapsed = current[:, 6], current[:, 7]
                for router in routers.values():
                    router.observe(rms.copy(), elapsed.copy(), offered.copy())
                row = dict(sequence=seq, leg=leg, regime=regime, position=local+1, group=group,
                           source=key, ix=int(current[0, 0]),
                           history_rms=float(np.sqrt(np.mean(np.sum(hist.astype(float)**2, axis=1)))),
                           first=float(current[0, 5]))
                for arm, idx in {'v17': 0, **scores}.items():
                    choice = choices.get(arm)
                    row.update({f'{arm}_model': NAMES[idx], f'{arm}_slot': int(current[idx, 1]),
                                f'{arm}_yes': int(bool(offered[idx]) and not veto.get(arm, False)),
                                f'{arm}_actual': float(rms[idx]),
                                f'{arm}_wait': float(elapsed[idx])})
                    if choice:
                        row[f'{arm}_raw_yes'] = int(offered[idx])
                        row[f'{arm}_veto'] = int(veto[arm])
                        row[f'{arm}_past'] = int(choice['past'])
                        row[f'{arm}_switch'] = int(choice['switch'])
                records.append(row)
    require(len(records) == len({(r['group'], r['source'], r['ix']) for r in records}) == 960, 'duplicate')
    return records


def summarise(records, before=False):
    summaries = []
    def add(seq, phase, band, rs):
        first = sum(r['first'] for r in rs)
        require(first > 0, 'no motion')
        for arm in ARMS:
            actual = np.array([r[arm+'_actual'] for r in rs])
            key = arm+('_raw_yes' if before and arm != 'v17' else '_yes')
            offers = np.array([bool(r[key]) for r in rs])
            delay = np.array([r[arm+'_wait'] for r in rs])
            wrong = actual > baseline.LIMIT
            late = delay > baseline.DEADLINE
            models = [r[arm+'_model'] for r in rs]
            summaries.append(dict(sequence=seq, phase=phase, band=band, arm=arm, n=len(rs),
                gain_pct=100*(1-actual.sum()/first), wait_ms=1000*delay.mean(),
                offered=int(offers.sum()), correct=int((offers & ~wrong & ~late).sum()),
                wrong=int((offers & wrong).sum()), late=int((offers & late).sum()),
                model_v17=models.count(NAMES[0]), model_v16=models.count(NAMES[1]),
                model_v14cap8=models.count(NAMES[2]),
                switches=sum(r.get(arm+'_switch', 0) for r in rs)))
            if not before:
                summaries[-1]['vetoed'] = sum(r.get(arm+'_veto', 0) for r in rs)
    for seq in SCHEDULE:
        rows = [r for r in records if r['sequence'] == seq]
        add(seq, 'whole', 'all', rows)
        add(seq, 'startup', 'all', [r for r in rows if not r['leg']])
        post = [r for r in rows if r['leg']]
        add(seq, 'changes', 'all', post)
        for regime in ('calm', 'rough'):
            same = [r for r in post if r['regime'] == regime]
            add(seq, regime, 'all', same)
            for lo, hi in ((1, 5), (6, 10), (11, 20), (21, 40)):
                rs = [r for r in same if lo <= r['position'] <= hi]
                if rs:
                    add(seq, regime, f'{lo}-{hi}', rs)
    add('AB', 'whole', 'all', records)
    add('AB', 'changes', 'all', [r for r in records if r['leg']])
    return summaries


def table(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    for r in rows:
        writer.writerow({k:round(v, 7) if isinstance(v, (float, np.floating)) else v for k,v in r.items()})
    return buf.getvalue()



def report(records, summary):
    arms = {'v17':'V1.7', 'reset':'V1.8 sıfırlı', 'carry':'V1.8 sürekli'}
    def fmt(x):
        return f'{x:.3f}'.replace('.', ',')
    def selected(seq, phase, band):
        return [r for r in summary if (r['sequence'], r['phase'], r['band']) == (seq, phase, band)]
    lines = [
        '# Ani hareket değişimleri · Ölçülen sonuçlar', '',
        '**28 yapay geçiş.** İki başlangıç bölümünde 60 ve sonraki bölümlerde 900 istek var. '
        'Aynı istekler üç yöntemle tekrarlandı. Sonuçlar önceden incelenmiş gerçek kayıtlardan '
        'oluşturulan iki yapay sıraya aittir. [Deney tasarımı](README.md) · [Tüm satırlar](trace.csv)', '',
        'Aynı hedefe ilişkin görüş ayrılığı denetimi bu eski görev sonuçları görüldükten sonra eklendi. '
        'Aşağıdaki sayılar bu denetimi içerir. [İlk sonuçlar](pre_veto.csv) korunmuştur.', '',
        '## Hareket ile öneri kalitesi', '',
        '| Kapsam | Yöntem | İstek | Hareket azalması | Ek bekleme, ms | Zamanında doğru | Hatalı | Geç | Başka model |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, seq, phase in [('A geçişleri','A','changes'),('B geçişleri','B','changes'),
                             ('Tüm geçişler','AB','changes'),('Başlangıç dahil','AB','whole')]:
        for r in selected(seq, phase, 'all'):
            lines.append(f"| {name} | {arms[r['arm']]} | {r['n']} | %{fmt(r['gain_pct'])} | "
                         f"{fmt(r['wait_ms'])} | {r['correct']} | {r['wrong']} | {r['late']} | "
                         f"{r['model_v16']+r['model_v14cap8']} |")
    lines += ['', 'Hareket azalması, ilk fırsattaki RMS toplamına göre seçilen hedefteki RMS toplamının '
              'ne kadar düştüğünü gösterir. Bu hesaba çekimser seçimler de dahildir. Doğru öneri için '
              'hareket en çok 1,50 °/s ve ek bekleme en çok 900 ms olmalıdır. Hatalı ve geç sayıları '
              'yalnız olumlu önerilerdir. Son sütun V1.7 dışında bir model kullanılan istek sayısıdır.', '',
              '## Geçişten sonra tepki', '',
              'Her hücrede iki değer var. İlk değer hareket azalması, ikincisi V1.7 dışında bir model '
              'kullanılan istek sayısıdır. Aynı sıranın aynı yöndeki geçişlerini birlikte saydık. '
              'İlk 10 istekte sıfırlı yönlendiricinin geçmişi değişim için yetersiz kalabilir.', '',
              '| Sıra | Yeni koşul | Bölümdeki istek | Toplam | V1.7 | V1.8 sıfırlı | V1.8 sürekli |',
              '|---|---|---|---:|---:|---:|---:|']
    for seq in SCHEDULE:
        for phase, name in [('rough','Hareketli'),('calm','Sakin')]:
            for band in ('1-5','6-10','11-20','21-40'):
                batch = selected(seq, phase, band)
                if not batch:
                    continue
                cols = ' | '.join(f"%{fmt(r['gain_pct'])} / {r['n']-r['model_v17']}" for r in batch)
                lines.append(f"| {seq} | {name} | {band} | {batch[0]['n']} | {cols} |")
    vetoes = [(r, arm) for r in records for arm in ('reset', 'carry') if r[arm+'_veto']]
    lines += ['', '## Aynı hedefe ilişkin görüş ayrılığı', '',
              'V1.7 ve seçilen alternatif aynı adımda aynı hedefi seçtiğinde, V1.7 çekimserse alternatifin '
              'olumlu önerisi de durdurulur. Karar süresi uzamaz. Daha sonraki bir seçim dikkate alınmaz.', '',
              '| Sıra / bölüm / konum | Kaynak ve istek | Yöntem | Model | Adım | Gerçek °/s | Durdurulan öneri |',
              '|---|---|---|---|---:|---:|---|']
    for r, arm in vetoes:
        valid = r[arm+'_actual'] <= baseline.LIMIT and r[arm+'_wait'] <= baseline.DEADLINE
        lines.append(f"| {r['sequence']} / {r['leg']} / {r['position']} | {r['source']} / {r['ix']} | "
                     f"{arms[arm]} | {r[arm+'_model']} | {r[arm+'_slot']} | {fmt(r[arm+'_actual'])} | "
                     f"{'Doğru' if valid else 'Hatalı veya geç'} |")
    conflicts = [(r, arm) for r in records for arm in ARMS
                 if r[arm+'_yes'] and (r[arm+'_actual'] > baseline.LIMIT or r[arm+'_wait'] > baseline.DEADLINE)]
    errors = {(r['group'],r['source'],r['ix']) for r,_ in conflicts}
    lines += ['', '## Sınırı aşan olumlu öneriler', '',
              f'{len(errors)} farklı istekte toplam {len(conflicts)} sınır aşımı var. '
              'Aynı istek iki yöntemle sınırı aşmışsa aşağıda ayrı satırlarda görünür. '
              'Adım sıfır, izin verilen ilk hedeftir.', '']
    if conflicts:
        lines += ['| Sıra / bölüm / konum | Kaynak ve istek | Yöntem | Seçilen model | Adım | Gerçek °/s | V1.7 adımı | V1.7 önerdi mi? |',
                  '|---|---|---|---|---:|---:|---:|---|']
        for r, arm in conflicts:
            answer = 'Evet' if r['v17_yes'] else 'Hayır'
            lines.append(f"| {r['sequence']} / {r['leg']} / {r['position']} | {r['source']} / {r['ix']} | "
                         f"{arms[arm]} | {r[arm+'_model']} | {r[arm+'_slot']} | {fmt(r[arm+'_actual'])} | "
                         f"{r['v17_slot']} | {answer} |")
    lines += ['', 'Bu sınama tek başına teknenin gerçek hareket rejiminin ne zaman değiştiğini '
              'belirleyebildiğimizi veya farklı bir teknede hata olasılığını azalttığımızı göstermez.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Write tables. Default verifies the packaged CSVs.')
    dest = parser.parse_args().out
    records = replay(load_sources())
    summary = summarise(records)
    # Keep the first release immutable. Every pre-veto choice, request count,
    # gain and harm tally must be recoverable from exactly the same raw trace.
    require((OUT/'pre_veto.csv').read_text(encoding='utf-8') == table(summarise(records, before=True)),
            'pre-veto result changed')
    for file, content in [('trace.csv', table(records)), ('summary.csv', table(summary)),
                          ('results.md', report(records, summary))]:
        if dest is not None:
            dest.mkdir(parents=True, exist_ok=True)
            (dest/file).write_text(content, encoding='utf-8')
        else:
            require((OUT/file).read_text(encoding='utf-8') == content, file+' mismatch')
    for r in summary:
        if r['phase'] == 'changes':
            print(r['sequence'], r['arm'], r['n'], round(r['gain_pct'], 3), r['correct'], r['wrong'], r['late'])
    print('960 distinct real windows in artificial joins, 28 shifts')


if __name__ == '__main__':
    main()
