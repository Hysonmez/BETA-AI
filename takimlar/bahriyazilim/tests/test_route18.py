"""Independent contract checks for V1.8. All generated IMU inputs are synthetic."""
import csv
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

import numpy as np

from src.route18 import Router, Policy, context
from src.ensemble18 import Team, agreement
from training.shifts18 import OUT, veto_for
from training.replay18 import series


STEADY = np.tile([.5, 0., 0.], (20, 1))
ROUGH = np.tile([[25., 0., 0.], [-25., 0., 0.]], (10, 1))
NONE = [0, 0, 0]
TIMES = [.0, .1, .2]


def teach(router, winner=1, n=12, history=STEADY):
    actual = [1., 1., 1.]
    actual[winner] = .1
    for _ in range(n):
        router.begin(history)
        router.observe(actual, TIMES, NONE)


class RouteTests(unittest.TestCase):
    def test_context_exact_steady_motion_and_changes(self):
        np.testing.assert_allclose(context(STEADY), [math.log1p(.5), 0., 1.])
        np.testing.assert_allclose(context(ROUGH), [math.log1p(25.), 2., 0.])
        np.testing.assert_array_equal(context(np.zeros((20, 3))), np.zeros(3))

    def test_orientation_and_units_have_different_effects(self):
        g = np.random.default_rng(18).normal(size=(20, 3))
        u, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))
        u[:, 0] *= np.linalg.det(u)
        self.assertAlmostEqual(np.linalg.det(u), 1.)
        np.testing.assert_allclose(context(g), context(g @ u), rtol=1e-12)
        self.assertGreater(context(2*g)[0], context(g)[0])
        np.testing.assert_allclose(context(g)[1:], context(2*g)[1:])

    def test_invalid_policy_and_history(self):
        for bad in (dict(memory=97), dict(memory=11), dict(minimum=1), dict(confidence=np.nan),
                    dict(change_cost=-.01), dict(half_life=np.inf)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(Policy(), **bad)
        r = Router()
        for data in (STEADY[:-1], np.zeros((21, 3)), np.zeros((20, 4)),
                     np.full((20, 3), np.nan), np.full((20, 3), 1000.1)):
            with self.assertRaises(ValueError):
                r.begin(data)
            self.assertIsNone(r.pending)
            self.assertFalse(r.history)

    def test_only_closed_valid_feedback_advances_history(self):
        r = Router()
        with self.assertRaises(RuntimeError):
            r.observe(TIMES, TIMES, NONE)
        r.begin(STEADY)
        with self.assertRaises(RuntimeError):
            r.begin(ROUGH)
        for malformed in (([.1], TIMES, NONE), (TIMES, [-.2, 0., 0.], NONE),
                          (TIMES, TIMES, [0, 2, 1]), ([np.nan]*3, TIMES, NONE),
                          (TIMES, [np.inf]*3, NONE), (TIMES, TIMES, [0, .5, 1])):
            with self.assertRaises(ValueError):
                r.observe(*malformed)
            self.assertFalse(r.history)
            np.testing.assert_array_equal(r.pending, context(STEADY))
        r.observe(TIMES, TIMES, NONE)
        self.assertEqual(len(r.history), 1)
        with self.assertRaises(RuntimeError):
            r.observe(TIMES, TIMES, NONE)

    def test_first_decision_after_warmup_can_choose_either_alternative(self):
        for winner in (1, 2):
            r = Router()
            teach(r, winner=winner, n=11)
            a = r.begin(STEADY)
            self.assertEqual((a['past'], a['model'], a['reason']), (11, 0, 'warmup'))
            values = [1.]*3
            values[winner] = .1
            r.observe(values, TIMES, NONE)
            b = r.begin(STEADY)
            self.assertEqual((b['past'], b['model'], b['reason']), (12, winner, 'paired_gain'))
            self.assertTrue(b['switch'])
            self.assertAlmostEqual(b['edge'], math.log(2.)-math.log(1.1)-.02*TIMES[winner])

    def test_context_fallback_despite_large_effective_sample(self):
        for contextual, expected in ((True, 0), (False, 1)):
            r = Router(Policy(use_context=contextual))
            teach(r, n=48)
            decision = r.begin(ROUGH)
            self.assertGreater(decision['effective'], 20.)
            self.assertEqual(decision['model'], expected)
            if contextual:
                self.assertEqual(decision['reason'], 'unfamiliar')

    def test_context_discriminates_opposite_preferences(self):
        r = Router()
        for _ in range(28):
            teach(r, 1, 1, STEADY)
            teach(r, 2, 1, ROUGH)
        self.assertEqual(r.begin(STEADY)['model'], 1)
        r.observe([.5, .1, 1.], TIMES, NONE)
        self.assertEqual(r.begin(ROUGH)['model'], 2)

    def test_tail_window_discards_old_errors_and_winners(self):
        r = Router()
        teach(r, 1, 96)
        self.assertEqual(r.begin(STEADY)['model'], 1)
        r.observe([.9, 2., .1], TIMES, [0, 1, 0])
        teach(r, 2, 96)
        self.assertEqual(len(r.history), 96)
        self.assertTrue(all(v[7] == 0 for v in r.history))
        row = r.begin(STEADY)
        self.assertEqual((row['past'], row['model']), (96, 2))

    def test_harm_guard_prevents_faster_inaccurate_or_late_recommendation(self):
        # Raw influence is positive even after the loss penalty. The explicit
        # excess-harm check must still withhold the more attractive method.
        for value, delay, expected in ((1.5, .9, 1), (1.5001, .9, 0), (1.5, .901, 0)):
            r = Router()
            for _ in range(16):
                r.begin(STEADY)
                r.observe([10., value, 15.], [0., delay, 0.], [0, 1, 0])
            self.assertGreater(r.history[0][4], .65)
            self.assertEqual(r.begin(STEADY)['model'], expected)

    def test_change_cost_blocks_marginal_gain(self):
        for fee, winner in ((0., 1), (.01, 0)):
            r = Router(Policy(change_cost=fee))
            for _ in range(16):
                r.begin(STEADY)
                r.observe([1., .99, 2.], [0.]*3, NONE)
            self.assertEqual(r.begin(STEADY)['model'], winner)

    def test_reference_tie_and_explicit_vessel_reset(self):
        r = Router()
        teach(r, n=24)
        self.assertEqual(r.begin(STEADY)['model'], 1)
        r.reset()
        with self.assertRaises(RuntimeError):
            r.observe(TIMES, TIMES, NONE)
        fresh = Router()
        for _ in range(20):
            self.assertEqual(r.begin(ROUGH), fresh.begin(ROUGH))
            self.assertEqual(r.current, 0)
            for obj in (r, fresh):
                obj.observe([1.]*3, [.1]*3, [1]*3)


class Expert:
    """A fixed causal schedule. Its delayed calibration records calls only."""
    def __init__(self, when, yes, cap=8):
        self.profile = SimpleNamespace(cap=cap)
        self.when = when
        self.yes = yes
        self.fault = {}
        self.cal = self
        self.reset()

    def reset(self):
        self.calls = []
        self.updates = []

    def evaluate(self, history, j):
        if j > self.when:
            raise AssertionError('decision evaluated again')
        self.calls.append(history.copy())
        selected = j == self.when
        row = dict(state='selected' if selected else 'wait', slot=j, fallback=False,
                   decision=('oner' if self.yes else 'temkinli') if selected else 'bekle',
                   estimate=.4, upper=.75 if self.yes else 2.)
        row.update(self.fault)
        return row

    def observe(self, estimate, value):
        self.updates.append((estimate, value))


def team_at(slots=(1, 1, 3), yes=(False, True, False), chosen=1):
    t = Team([Expert(j, a) for j, a in zip(slots, yes)])
    teach(t.router, winner=chosen)
    return t


class TeamTests(unittest.TestCase):
    def test_common_target_veto_uses_only_chosen_and_reference(self):
        for alternative in (1, 2):
            slots = [2, 2, 2]
            yes = [False, True, True]
            self.assertTrue(agreement(alternative, slots, yes))
            self.assertFalse(agreement(0, slots, yes))
            self.assertFalse(agreement(alternative, slots, [True]*3))
            self.assertFalse(agreement(alternative, slots, [False]*3))
            self.assertFalse(agreement(alternative, [-1, 2, 2], [None, True, True]))
            self.assertFalse(agreement(alternative, [1, 2, 2], yes))
            self.assertFalse(agreement(alternative, [3, 2, 2], yes))

    def test_veto_never_reads_future_approval(self):
        class Secret:
            def __bool__(self):
                raise AssertionError('queried future decision')
        for chosen, slots, offers in ((1, [3, 2, 7], [Secret(), True, Secret()]),
                                      (2, [6, 8, 1], [Secret(), Secret(), True])):
            self.assertFalse(veto_for(chosen, slots, offers))
        self.assertTrue(veto_for(1, [2, 2, 5], [False, True, Secret()]))

    def test_veto_preserves_shadow_feedback_for_next_request(self):
        t = team_at()
        self.assertEqual(t.step(STEADY, 0)['state'], 'wait')
        event = t.step(STEADY, 1)
        self.assertTrue(event['veto'])
        self.assertEqual((event['decision'], event['reason']), ('temkinli', 'same_target_disagreement'))
        self.assertEqual(t.decisions[1]['decision'], 'oner')
        for slot in (2, 3):
            self.assertEqual(t.step(STEADY, slot)['state'], 'shadow')
        self.assertEqual(len(t.router.history), 12)
        t.finish([1.8, 1.8, .8], [.1, .1, .3])
        # The raw expert still voted yes on 1.8. The emitted veto must not
        # erase this harm from the selector's next learning step.
        self.assertEqual(t.router.history[-1][7], 1.)
        for m, target in zip(t.models, (1.8, 1.8, .8)):
            self.assertEqual(m.updates, [(.4, target)])
        self.assertEqual([len(m.calls) for m in t.models], [2, 2, 4])
        with self.assertRaises(RuntimeError):
            t.finish(TIMES, TIMES)

    def test_unknown_reference_stays_unknown_at_commitment(self):
        emitted = []
        for eventual in (False, True):
            t = team_at(slots=(6, 0, 4), yes=(eventual, True, False))
            first = t.step(STEADY, 0)
            self.assertEqual(first['decision'], 'oner')
            self.assertFalse(first['veto'])
            self.assertIsNone(t.decisions[0])
            self.assertIsNone(t.decisions[2])
            emitted.append(first.copy())
            for j in range(1, 7):
                change = STEADY.copy()
                change[-j:] = (20 if eventual else -80)
                self.assertEqual(t.step(change, j)['state'], 'shadow')
            self.assertEqual(first, emitted[-1])
            self.assertEqual(len(t.models[1].calls), 1)
        self.assertEqual(emitted[0], emitted[1])

    def test_bad_expert_set_or_bad_call_sequence(self):
        with self.assertRaises(ValueError):
            Team([Expert(1, True)]*2)
        with self.assertRaises(ValueError):
            Team([Expert(1, True), Expert(1, True), Expert(1, True, cap=9)])
        t = team_at()
        with self.assertRaises(ValueError):
            t.step(STEADY, 1)
        with self.assertRaises(ValueError):
            t.step(STEADY[:-1], 0)
        t.step(STEADY, 0)
        with self.assertRaises(RuntimeError):
            t.step(STEADY, 0)
        with self.assertRaises(ValueError):
            t.step(STEADY, 2)
        with self.assertRaises(RuntimeError):
            t.finish(TIMES, TIMES)
        for j in (1, 2, 3):
            t.step(STEADY, j)
        with self.assertRaises(ValueError):
            t.step(STEADY, 4)
        with self.assertRaises(ValueError):
            t.finish([1., np.nan, 2.], TIMES)
        self.assertFalse(any(m.updates for m in t.models))
        self.assertEqual(len(t.router.history), 12)

    def test_expert_fault_does_not_emit_approval(self):
        for fault in (dict(fallback=True), dict(slot=2), dict(state='invalid'),
                      dict(estimate=np.inf), dict(upper=np.nan)):
            t = team_at(slots=(0, 0, 0))
            t.models[2].fault = fault
            with self.subTest(fault=fault), self.assertRaises(RuntimeError):
                t.step(STEADY, 0)
            t.reset()
            self.assertFalse(t.active)
            self.assertFalse(t.router.history)
            self.assertFalse(any(t.decisions))

    def test_reset_on_join_discards_pending_epoch(self):
        t = team_at(slots=(5, 0, 3))
        self.assertEqual(t.step(STEADY, 0)['model'], 'v16')
        t.reset()
        with self.assertRaises(RuntimeError):
            t.finish(TIMES, TIMES)
        self.assertIsNone(t.router.pending)
        self.assertFalse(any(m.calls for m in t.models))
        self.assertEqual(t.step(ROUGH, 0)['state'], 'wait')
        self.assertEqual(t.route['past'], 0)
        self.assertEqual(t.route['model'], 0)
        for j in range(1, 6):
            row = t.step(ROUGH, j)
        self.assertEqual((row['model'], row['decision']), ('v17', 'temkinli'))

    def test_actual_network_output_is_suffix_invariant_and_matches_expert(self):
        # All three real planners see the same completed blocks. Altering a
        # suffix may affect shadow results, never an already emitted row.
        rng = np.random.default_rng(517)
        data = rng.normal(size=(32, 3)).astype('f')
        data[:20] = STEADY
        t = Team()
        def run(g):
            t.reset()
            teach(t.router)
            steps = []
            for j in range(9):
                steps.append(t.step(g[j:j+20], j))
                if all(t.decisions):
                    break
            rows = [r for r in steps if r['state'] == 'selected']
            self.assertEqual(len(rows), 1)
            selected = rows[0]
            self.assertEqual(selected['model'], 'v16')
            self.assertEqual(selected['slot'], t.decisions[1]['slot'])
            targets = [r['slot']+21 for r in t.decisions]
            values = [float(np.linalg.norm(g[ix])) for ix in targets]
            t.finish(values, [(ix-21)*.1 for ix in targets])
            self.assertEqual(len(t.router.history), 13)
            return selected
        expected = run(data)
        changed = data.copy()
        changed[20+expected['slot']:] *= -50.
        self.assertEqual(run(changed), expected)

    def test_real_stream_starts_new_epochs_for_new_source_or_missing_request(self):
        # Real runtime with synthetic histories. Labels are visible at finish.
        n = 5
        h = np.broadcast_to(STEADY[0], (n, 29, 3)).copy()
        y = np.full((n, 10), .5)
        t = np.broadcast_to(np.arange(10)*.1, y.shape)
        ix = np.array([19, 69, 119, 219, 269])
        t1 = Team()
        first = series(t1, 'synthetic-A', ix, h, y, t)['v18']
        np.testing.assert_array_equal(first[:, 11], [0, 1, 2, 0, 1])
        second = series(t1, 'synthetic-B', ix, h, y*10., t)['v18']
        np.testing.assert_array_equal(second[:, 11], [0, 1, 2, 0, 1])
        # Replacing all labels must not affect the two cold-start decisions.
        np.testing.assert_allclose(first[[0, 3], :5], second[[0, 3], :5])

    def test_confidence_penalty_can_reject_an_unstable_gain(self):
        # Reward one alternative by 0.16 and penalise it by 0.12 on alternating
        # requests. No offers, so there is no excess-harm confound.
        for confidence, expected in ((0., 1), (3., 0)):
            r = Router(Policy(confidence=confidence, change_cost=0.))
            for i in range(24):
                r.begin(STEADY)
                difference = .16 if i%2 else -.12
                r.observe([1., 2.*math.exp(-difference)-1., 2.], [0.]*3, NONE)
            self.assertEqual(r.begin(STEADY)['model'], expected)

    def test_published_control_rows_only_remove_same_target_approvals(self):
        with (OUT/'trace.csv').open(encoding='utf-8') as f:
            trace = list(csv.DictReader(f))
        self.assertEqual(len(trace), 960)
        for arm in ('carry', 'reset'):
            for r in trace:
                raw = int(r[arm+'_raw_yes'])
                veto = (r[arm+'_model'] != 'v17' and raw == 1 and
                        r[arm+'_slot'] == r['v17_slot'] and r['v17_yes'] == '0')
                self.assertEqual(int(r[arm+'_veto']), int(veto))
                self.assertEqual(int(r[arm+'_yes']), raw-int(veto))


if __name__ == '__main__':
    unittest.main()
