"""Independent checks for the archived-decision sensitivity study."""
import csv
from dataclasses import replace
import math
import statistics
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from training.influence16 import (DEADLINE, DOC, LIMIT, OUT, classes, distances,
                                  errors, inputs, metrics, partitions, pool, run,
                                  scores, transition, validate, worst)


class InfluenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = inputs()
        with (DOC/'voyages.csv').open() as handle:
            cls.references = {(r['group'], r['key'], r['mode']): r for r in csv.DictReader(handle)}

    def test_merge_suffix_by_voyage_not_by_window_id(self):
        data = self.data['legacy']
        self.assertEqual(len(data), 14)
        folds = list(partitions(data))
        self.assertEqual(len(folds), 10)
        k, removed, kept = next(r for r in folds if r[0] == '20-18-07')
        self.assertEqual({p.key for p in removed}, {k, 'suffix-'+k})
        self.assertNotIn(k, {p.voyage for p in kept})
        # Local request indices can repeat across two physical segments.
        self.assertEqual(removed[0].gru[0, 0], removed[1].gru[0, 0])
        self.assertEqual(len(pool(removed)[0]), 801)
        self.assertEqual(len(pool(kept)[0]), 2485)
        self.assertEqual(sum(len(pool(x)[0]) for _, x, _ in folds), 3286)

    def test_reject_duplicate_segments_and_mixed_groups(self):
        first = self.data['legacy'][0]
        for parts in ([first, first], [first, self.data['holdout'][0]], []):
            with self.assertRaises(ValueError):
                pool(parts)

    def test_reject_pair_mismatch_even_when_summary_is_identical(self):
        first = self.data['legacy'][0]
        incorrect = first.v16.copy()
        incorrect[:, 0] += 1
        with self.assertRaisesRegex(ValueError, 'unpaired requests'):
            validate(replace(first, v16=incorrect), self.references)
        ref = self.references.copy()
        key = ('legacy', first.key, 'v16')
        ref[key] = dict(ref[key], wrong='99')
        with self.assertRaisesRegex(ValueError, 'voyages.csv'):
            validate(first, ref)

    def test_reaggregate_by_sums_and_check_every_complement(self):
        for parts in self.data.values():
            for k, _, kept in partitions(parts):
                recorded = metrics(kept)
                pairs = [(a, b) for p in parts if p.key not in (k, 'suffix-'+k)
                         for a, b in zip(p.gru, p.v16)]
                delta = math.fsum(x[6]-y[6] for x, y in pairs)
                initial = math.fsum(x[5] for x, _ in pairs)
                self.assertAlmostEqual(recorded['delta_gain_pp'], 100*delta/initial, places=10)
                bad = lambda r: int(r[2] == 1 and r[6] > 1.50)
                hit = lambda r: int(r[2] == 1 and r[6] <= 1.50 and r[7] <= .9000001)
                self.assertEqual(recorded['delta_wrong'], sum(bad(y)-bad(x) for x, y in pairs))
                self.assertEqual(recorded['delta_correct'], sum(hit(y)-hit(x) for x, y in pairs))

    def test_score_boundaries_and_double_failure(self):
        x = np.zeros((5, 10))
        x[:, 2] = [1, 1, 1, 1, 0]
        x[:, 5] = 1.
        x[:, 6] = [LIMIT, LIMIT+.01, LIMIT, LIMIT+.01, 3.]
        x[:, 7] = [DEADLINE, DEADLINE, .91, .91, .91]
        self.assertEqual(classes(x).tolist(), ['correct', 'wrong', 'late', 'wrong_late', 'withheld'])
        s = scores(x)
        self.assertEqual(s['yes'], s['correct'] + s['wrong'] + s['late'] - s['both'])
        self.assertEqual((s['wrong'], s['correct'], s['both']), (2, 1, 1))

    def test_sign_reversals_are_not_hidden(self):
        legacy = self.data['legacy']
        reduced = {k: metrics(remaining) for k, _, remaining in partitions(legacy)}
        self.assertTrue(all(r['delta_gain_pp'] > 0 and r['delta_correct'] > 0 for r in reduced.values()))
        self.assertEqual([k for k, r in reduced.items() if r['delta_wrong'] > 0], ['20-18-07'])
        self.assertEqual(reduced['20-18-07']['delta_wrong'], 1)
        pohang = [p for p in legacy if p.family == 'Pohang']
        self.assertLess(metrics(pohang)['delta_gain_pp'], 0.)
        self.assertEqual(metrics(pohang)['delta_correct'], 22)
        remaining = [p for p in self.data['holdout'] if p.voyage != '21-11-31']
        self.assertEqual(metrics(remaining)['delta_wrong'], -1)

    def test_added_errors_are_paired_by_request(self):
        records = [e for p in self.data['holdout'] for e in errors(p)]
        self.assertEqual(len(records), len({(e['voyage'], e['ix']) for e in records}))
        self.assertEqual([sum(e['kind'] == k for e in records)
                          for k in ('v16_only', 'gru_only', 'shared')], [16, 10, 8])
        new = [e for e in records if e['kind'] == 'v16_only']
        self.assertEqual(sum(e['same_slot'] for e in new), 8)
        self.assertEqual(sum(e['possible'] for e in new), 10)
        self.assertTrue(all(e['gru_status'] == 'withheld' for e in new))
        self.assertTrue(all(e['v16_excess'] > 0 and e['v16_headroom'] >= 0 for e in new))
        d = next(r for r in distances(self.data['holdout'])
                 if r['voyage'] == 'all' and r['subset'] == 'v16_new')
        self.assertAlmostEqual(d['excess_median'], statistics.median(e['v16_actual']-1.5 for e in new))
        self.assertAlmostEqual(d['headroom_median'], statistics.median(1.5-e['v16_upper'] for e in new))

    def test_transitions_and_worst_changes_cover_all_pairs(self):
        for parts in self.data.values():
            r = metrics(parts)
            rows = list(transition(parts))
            self.assertEqual(sum(row['n'] for row in rows), r['n'])
            self.assertEqual(sum(row['n'] for row in rows if row['v16'] == 'correct'), r['v16_correct'])
            loss = worst(parts)
            self.assertEqual(loss['delta_deg_s'], max(y[6]-x[6] for p in parts
                                                      for x, y in zip(p.gru, p.v16)))

    def test_all_output_reproduces_and_chart_contains_every_row(self):
        outputs = run()
        for path, content in outputs.items():
            self.assertEqual((OUT/path).read_text(encoding='utf-8'), content)
        svg = ET.fromstring(outputs['influence.svg'])
        labels = [e.text for e in svg.findall('.//{http://www.w3.org/2000/svg}text')]
        self.assertEqual(labels.count('20-18-07'), 2)
        self.assertEqual(labels.count('Pohang 05'), 1)


if __name__ == '__main__':
    unittest.main()
