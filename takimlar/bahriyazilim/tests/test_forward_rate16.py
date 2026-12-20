"""Independent scalar reference and causality checks for the prefix diagnostic."""
import unittest
from unittest.mock import patch
import numpy as np

from training import forward_rate16 as fr
from training.fast16 import scores


def scalar_first(batch):
    """Use the full existing batched network evaluation and scan by hand."""
    result = []
    for request in batch:
        item = (-1, float('inf'))
        for j, (_, hi, p) in enumerate(request):
            if float(hi) <= 1.5 and float(p) >= float(np.float32(.90)):
                item = j, float(hi)
                break
        result.append(item)
    return result


class ForwardRate(unittest.TestCase):
    def test_full_independent_archive_oracle(self):
        # Independent of the new active-row scorer, quantile and counting code.
        # Compare every chosen slot and independently count labeled outcomes.
        nets = {m: fr.models_for(m) for m in ('coarse', 'fast')}
        tables = fr.run()
        published = {(r['trip'], r['target'], r['input_ms']): r for r in tables['results.csv']}
        checked = 0
        for key, p, q in fr.streams():
            with np.load(fr.DOC/p['cut'], allow_pickle=False) as old:
                past = old['g']
            with np.load(fr.DOC/q['cut'], allow_pickle=False) as new:
                g, y, t = new['g'], new['y'], new['t']
            for mode, ms in [('coarse', 100), ('fast', 20)]:
                previous, current = [scalar_first(scores(nets[mode], x, ms == 100))
                                     for x in (past, g)]
                _, hist = fr.predict_first(past, nets[mode], ms == 100)
                candidate = fr.predict_first(g, nets[mode], ms == 100)
                for target, d in [('25%', 4), ('50%', 2)]:
                    # Largest observed upper bound whose entire tie group fits.
                    costs = [hi for j, hi in previous if j >= 0]
                    fitting = [x for x in costs if d*sum(u <= x for u in costs) <= len(past)]
                    cut = (1.5 if costs and d*len(costs) < len(past)
                           else max(fitting, default=-1.))
                    expected = [j if hi <= cut else -1 for j, hi in current]
                    observed = fr.apply(candidate, fr.threshold(hist, d))
                    np.testing.assert_array_equal(expected, observed)
                    checked += len(observed)
                    ix = [(i, j) for i, j in enumerate(expected) if j >= 0]
                    row = published[key, target, ms]
                    self.assertEqual(row['issued'], len(ix))
                    self.assertEqual(row['wrong'], sum(y[i, j] > 1.5 for i, j in ix))
                    self.assertEqual(row['late'], sum(t[i, j] > .9000001 for i, j in ix))
                    self.assertEqual(row['correct'], sum(y[i, j] <= 1.5 and t[i, j] <= .9000001
                                                         for i, j in ix))
                    self.assertEqual(row['opportunities'], sum(any(
                        a <= 1.5 and b <= .9000001 for a, b in zip(yy, tt))
                        for yy, tt in zip(y, t)))
        self.assertEqual(checked, 2064)

    def test_past_labels_forbidden_and_later_labels_delayed(self):
        # Guard the actual archive API, including the ordering of the sensitivity runs.
        original = np.load
        class Guard:
            def __init__(self, path, *args, **kwargs):
                self.future = path.name.startswith('cut-fast-')
                self.raw = original(path, *args, **kwargs)
            def __enter__(self):
                if self.future:
                    self.assertion(cuts.call_count == 4, 'future gyro before thresholds')
                else:
                    cuts.reset_mock()
                    picks.reset_mock()
                return self
            def __exit__(self, *_):
                self.raw.close()
            def __getitem__(self, key):
                if key != 'g':
                    self.assertion(self.future, 'prefix labels accessed')
                    self.assertion(picks.call_count == 6, 'scoring before all decisions')
                return self.raw[key]
            @staticmethod
            def assertion(ok, reason):
                if not ok:
                    raise AssertionError(reason)

        with patch.object(fr, 'threshold', wraps=fr.threshold) as cuts, \
             patch.object(fr, 'apply', wraps=fr.apply) as picks, \
             patch.object(fr.np, 'load', Guard):
            fr.run()

    def test_no_future_gyro_at_decision(self):
        class Sure:
            def run(self, _, feeds):
                return [np.tile([0., 0., 10.], (len(feeds['x']), 1))]
        g = np.zeros((3, 140, 3), dtype='f')
        g[:, 100:] = np.nan  # reading a future sample through fast_input must fail
        for coarse in (True, False):
            slot, _ = fr.predict_first(g, [Sure()], coarse)
            np.testing.assert_array_equal(slot, [0, 0, 0])

    def test_first_rejection_is_final(self):
        asked = []
        def step(ix, j):
            asked.append((ix.tolist(), j))
            if j == 0:
                return np.array([[1., 1.39, .92], [0., .20, .89], [0., 1.51, .98]])
            self.assertEqual(ix.tolist(), [1, 2])  # no second chance for request 0
            return np.array([[0., .99, .90], [0., .30, .95]])
        got = fr.apply(fr.first(3, step), 1.1)
        np.testing.assert_array_equal(got, [-1, 1, 1])
        self.assertEqual(asked, [([0, 1, 2], 0), ([1, 2], 1)])

    def test_appended_future_requests_cannot_change_earlier_decisions(self):
        rng = np.random.default_rng(1629)
        z = rng.random((30, 9, 3))
        cut = fr.threshold([.2, .3, .8, 1.3, np.inf, np.inf], 2)
        def call(a):
            return fr.apply(fr.first(len(a), lambda idx, j: a[idx, j]), cut)
        before = call(z[:16])
        np.testing.assert_array_equal(before, call(z)[:16])
        z[16:] = [0., 0., 1.]
        np.testing.assert_array_equal(before, call(z)[:16])

    def test_abstentions_and_ties_in_prefix(self):
        self.assertEqual(fr.threshold([.1, .5, .9, 1.3] + [np.inf]*4, 4), .5)
        cut = fr.threshold([.1, .5, .5, .8], 2)
        chosen = fr.apply((np.array([1, 2, 3]), np.array([.1, .5, .8])), cut)
        np.testing.assert_array_equal(chosen, [1, -1, -1])
        self.assertEqual(fr.threshold([.1] + [np.inf]*7, 2), 1.5)
        self.assertEqual(fr.threshold([np.inf]*8, 4), -np.inf)
        self.assertEqual(fr.threshold([.1, .9], 4), -np.inf)
        with self.assertRaises(ValueError):
            fr.threshold([.5, np.nan], 2)
        with self.assertRaises(ValueError):
            fr.apply((np.array([0]), np.array([1.51])), 1.51)

    def test_pair_rejects_time_and_byte_overlap(self):
        _, p, q = next(fr.streams())
        for patch in (dict(key='unrelated'), dict(gap_s=-2), dict(gap_s=0),
                      dict(gap_s=np.nan), dict(offset=p['start'] + p['size'] - 1)):
            with self.assertRaises(ValueError):
                fr.validate_pair(p, {**q, **patch})

    def test_late_and_wrong_are_not_double_counted(self):
        y = np.full((4, 10), 2.)
        t = np.tile(np.arange(10)*.1, (4, 1))
        y[0, 9] = 1.5  # opportunity at the tenth goal, never issued
        y[1, 0] = 1.5  # exactly at the speed limit
        t[2:, 8:] += .15
        y[3, 8] = 1.0  # calm but late
        result = fr.counts(np.array([-1, 0, 8, 8]), y, t)
        self.assertEqual(result, dict(n=4, issued=3, wrong=1, late=2, correct=1, opportunities=2))


if __name__ == '__main__':
    unittest.main()
