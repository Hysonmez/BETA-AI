"""STABIL V1.7 contracts. Synthetic gyro only, with the four frozen ONNX files.

Use deterministic clocks for scheduling tests. No access to test voyages, an IMU
or a network is necessary. No tests modify the registered model files.
"""
from dataclasses import replace
import hashlib
import json
import math
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src import wave17 as wave
from src.input17 import encode

MS = 1_000_000
BLOCK = 100 * MS
ZERO = (0., 0., 0.)


def history():
    return np.random.default_rng(701).normal(size=(6, 20, 3)).astype('f')


def score(mu=.5, upper=.75, gain=-1.):
    z = np.zeros(31, dtype=np.float64)
    z[:10] = mu
    z[20] = .95
    z[21] = upper
    z[22:] = gain
    return z


class Clock:
    now = 0

    def __call__(self):
        return self.now


class Provider:
    """Expose each actual model input, and optionally simulate inference time."""
    seeds = wave.SEEDS

    def __init__(self, clock, wait=0):
        self.clock = clock
        self.wait = wait
        self.inputs = []
        self.extra = 0
        self.output = None

    def infer(self, g):
        self.inputs.append(g.copy())
        self.clock.now += self.extra
        if isinstance(self.output, Exception):
            raise self.output
        if self.output is not None:
            return self.output
        return score(gain=1. if len(self.inputs) <= self.wait else -1.)[None]


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = wave.Settings.load()
        cls.model = wave.Network(cls.cfg.seeds)

    def test_frozen_choice_and_registry(self):
        self.assertEqual(self.cfg, wave.Settings((1711, 1712, 1713), 1.05, -.025, 1., True, 8))
        self.assertEqual(self.model.seeds, (1711, 1712, 1713))
        lock = {path: digest for digest, path in
                (line.split('  ', 1) for line in (wave.DOC/'locked.sha256').read_text().splitlines())}
        for seed in (1700, 1711, 1712, 1713):
            with self.subTest(seed=seed):
                name = f'model/v17/wave-{seed}.onnx'
                buf = (wave.ROOT/name).read_bytes()
                metadata = json.loads((wave.DOC/f'fit-{seed}.json').read_text())['onnx']
                self.assertEqual(len(buf), metadata['bytes'])
                self.assertEqual(hashlib.sha256(buf).hexdigest(), metadata['sha256'])
                self.assertEqual(metadata['sha256'], lock[name])
        control = wave.Network((1700,))
        self.assertEqual(control.infer(history()).shape, (6, 31))
        with self.assertRaises(ValueError):
            wave.Planner(self.cfg, control)
        for change in (dict(seeds=()), dict(seeds=(9999,)), dict(q=np.nan),
                       dict(q=.249), dict(bias=.101), dict(weight=-1.), dict(cap=9)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(self.cfg, **change)

    def test_mismatched_hash_stops_before_provider_creation(self):
        with patch.object(wave.hashlib, 'sha256') as hasher, patch.object(wave, 'session') as start:
            hasher.return_value.hexdigest.return_value = 'broken'
            with self.assertRaisesRegex(ValueError, 'corrupt weights'):
                wave.Network((1711,))
            start.assert_not_called()

    def test_real_graph_contract_logit_and_tail_decoding(self):
        g = history()
        x, scale = encode(g)
        self.assertEqual((x.shape, scale.shape), ((6, 20, 24), (6, 1)))
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(x.flags.c_contiguous)
        self.assertLessEqual(abs(x).max(), 7.)
        raw = []
        for engine in self.model.models:
            inp, = engine.get_inputs()
            out, = engine.get_outputs()
            self.assertEqual((inp.name, inp.shape[1:], inp.type), ('x', [20, 24], 'tensor(float)'))
            self.assertEqual((out.name, out.shape[1:]), ('z', [42]))
            result, = engine.run(['z'], {'x': x})
            self.assertEqual(result.shape, (6, 42))
            self.assertTrue(np.isfinite(result).all())
            self.assertTrue((np.diff(result[:, [0, 39, 40, 41]], axis=1) >= 0).all())
            raw.append(result.astype('d'))
        means = np.mean(raw, axis=0)
        decoded = self.model.infer(g)
        self.assertEqual(decoded.shape, (6, 31))
        np.testing.assert_allclose(decoded[:, :10], scale*np.expm1(means[:, :10].clip(0., 6.)))
        np.testing.assert_allclose(decoded[:, 10:20], means[:, 20:30])
        p = 1./(1.+np.exp(-means[:, 10].clip(-24., 24.)))
        np.testing.assert_allclose(decoded[:, 20], p)
        tails = scale*np.expm1(means[:, 39:42].clip(0., 6.))
        np.testing.assert_allclose(decoded[:, 21], tails @ np.array([.125, .75, .125]))
        np.testing.assert_allclose(decoded[:, 22:], means[:, 30:39])

    def test_batch_order_and_neighbours_do_not_change_a_forecast(self):
        g = history()
        before = g.copy()
        batch = self.model.infer(g)
        separately = np.vstack([self.model.infer(x[None]) for x in g])
        np.testing.assert_allclose(batch, separately, rtol=2.e-4, atol=3.e-5)
        np.testing.assert_array_equal(before, g)
        g[1:] *= -23.
        np.testing.assert_allclose(self.model.infer(g[::-1])[-1], batch[0], rtol=2.e-4, atol=3.e-5)

    def test_nontrivial_sensor_rotation(self):
        g = history()
        q, _ = np.linalg.qr(np.random.default_rng(371).normal(size=(3, 3)))
        q[:, 2] *= np.linalg.det(q)
        rotated = g @ q
        for a, b in zip(encode(g), encode(rotated)):
            np.testing.assert_allclose(a, b, rtol=5.e-5, atol=4.e-6)
        np.testing.assert_allclose(self.model.infer(g), self.model.infer(rotated),
                                   rtol=2.e-4, atol=5.e-5)

    def test_input_rejects_unexpected_length_nonfinite_or_out_of_range(self):
        for g in (np.empty((0, 20, 3)), np.zeros((1, 21, 3)), np.zeros((19, 3)),
                  np.zeros((1, 20, 4)), np.full((1, 20, 3), np.nan),
                  np.full((1, 20, 3), 1001.)):
            with self.subTest(shape=g.shape):
                with self.assertRaises(ValueError):
                    self.model.infer(g)
                planner = wave.Planner(self.cfg, self.model)
                row = planner.evaluate(g[0] if len(g) else g, 0)
                self.assertEqual((row['fallback'], row['decision']), (True, 'temkinli'))
                self.assertIsNone(planner.cal.pending)

    def test_bad_raw_shape_or_nan_is_refused_before_decoding(self):
        for value in (np.zeros((1, 41)), np.zeros((2, 42)), np.full((1, 42), np.nan)):
            fake = Mock()
            fake.run.return_value = [value]
            with self.subTest(shape=value.shape), patch.object(self.model, 'models', [fake]):
                with self.assertRaises(ValueError):
                    self.model.infer(history()[:1])

    def test_advantage_uses_remaining_slots_only(self):
        z = score()[None]
        z[0, 10:20] = [2., 1., 5., 100., 0., 0., 0., 0., 0., 0.]
        z[0, 23] = .9
        np.testing.assert_allclose(wave.advantage(z, 2, .5), [.5*(.12*3+.9)])
        np.testing.assert_array_equal(wave.advantage(z, 0, .5), [0.])
        obj = wave.Planner(self.cfg, self.model)
        for j in range(8):
            r = obj.decide(score(gain=.25), j)
            self.assertEqual((r['state'], r['decision']), ('wait', 'bekle'))
            self.assertIsNone(obj.cal.pending)
        forced = obj.decide(score(mu=2., upper=3., gain=.25), 8)
        self.assertEqual((forced['reason'], forced['decision']), ('reserve', 'temkinli'))
        self.assertEqual(len(forced['forecast']), 1)
        for bad in (-1, 9):
            with self.assertRaises(ValueError):
                obj.decide(score(), bad)

    def test_frozen_real_policy_cannot_read_future_or_update_early(self):
        # Perturb the suffix immediately after *every* possible decision.
        base = np.random.default_rng(314).normal(size=(32, 3)).astype('f')
        def prefix_trace(g):
            app = wave.Planner(self.cfg, self.model)
            out = []
            for i, x in enumerate(g):
                row = app.push(i*.1, x, float(np.linalg.norm(x)))
                if i >= 19:
                    out.append(row)
                    if row['state'] == 'selected':
                        self.assertFalse(app.cal.res)
                        self.assertEqual(app.pending[0], i+2)
                        break
            self.assertEqual(out[-1]['state'], 'selected')
            return out
        ref = prefix_trace(base)
        for i in range(len(ref)):
            altered = base.copy()
            altered[20+i:] *= -100.
            self.assertEqual(prefix_trace(altered)[:i+1], ref[:i+1])


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = wave.Settings.load()
        self.cal = wave.Calibration(self.cfg)

    def test_unmatched_nonfinite_and_duplicate_feedback_do_not_mutate(self):
        with self.assertRaises(ValueError):
            self.cal.observe(.5, 1.)
        self.cal.commit(.5, .25, True)
        with self.assertRaises(ValueError):
            self.cal.commit(.7, .1, False)
        for mu, y in ((.51, .8), (.5, -1.), (.5, np.nan), (.5, np.inf)):
            with self.subTest(mu=mu, y=y), self.assertRaises(ValueError):
                self.cal.observe(mu, y)
            self.assertEqual(self.cal.pending, (.5, .25, True))
            self.assertEqual((len(self.cal.res), self.cal.debt), (0, 0.))
        self.cal.observe(.5, 2.)
        with self.assertRaises(ValueError):
            self.cal.observe(.5, 2.)
        self.assertEqual(tuple(self.cal.res), (6.,))
        self.assertAlmostEqual(self.cal.debt, .97)

    def test_empirical_tail_requires_ten_targets_and_expires_after_forty(self):
        for i in range(10):
            self.assertEqual(self.cal.margin_factor(), self.cfg.q)
            self.cal.commit(.5, .25, False)
            self.cal.observe(.5, 50. if i == 0 else .5)
        self.assertAlmostEqual(self.cal.margin_factor(), self.cfg.q*(24+10*2.5)/34)
        for _ in range(40):
            self.cal.commit(.5, .25, False)
            self.cal.observe(.5, 0.)
        self.assertEqual(tuple(self.cal.res), (-2.,)*40)
        self.assertAlmostEqual(self.cal.margin_factor(), self.cfg.q*(24+40*.4)/64)
        self.assertEqual(self.cal.debt, 0.)

    def test_tie_decay_and_bounded_online_debt(self):
        self.cal.commit(.5, .25, True)
        self.cal.observe(.5, 1.5)
        self.assertAlmostEqual(self.cal.debt, -.03)
        self.cal.commit(.5, .25, False)
        self.cal.observe(.5, 2.)
        self.assertAlmostEqual(self.cal.debt, -.03*.98)
        for _ in range(8):
            self.cal.commit(.5, .25, True)
            self.cal.observe(.5, 1.500001)
        self.assertEqual(self.cal.debt, 2.)
        for _ in range(160):
            self.cal.commit(.5, .25, True)
            self.cal.observe(.5, .5)
        self.assertEqual(self.cal.debt, -1.)
        self.assertAlmostEqual(self.cal.margin_factor(), .8*self.cfg.q*(24+40*.4)/64)

    def test_static_control_records_labels_without_changing_q(self):
        cal = wave.Calibration(replace(self.cfg, adaptive=False))
        for _ in range(55):
            cal.commit(.5, .1, True)
            cal.observe(.5, 4.)
        self.assertEqual((len(cal.res), cal.debt), (40, 2.))
        self.assertEqual(cal.margin_factor(), self.cfg.q)


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.net = Provider(self.clock)
        self.app = wave.GuardedPlanner(clock_ns=self.clock, net=self.net)

    def push(self, seq, request=False, g=ZERO, rms=.5, end=None, delay=0):
        stamp = seq*BLOCK if end is None else end
        self.clock.now = stamp+delay
        return self.app.push(seq, stamp, g, rms, request)

    def warm(self):
        for i in range(19):
            self.assertEqual(self.push(i, True)['state'], 'warming')
        self.assertFalse(self.net.inputs)

    def test_debt_tracks_issued_recommendations_even_without_a_consumer(self):
        # The current contract records model recommendations. Missing take()
        # does not make the recommendation an observed physical action.
        self.warm()
        row = self.push(19, True)
        self.assertEqual(row['decision'], 'oner')
        self.push(20)
        self.push(21, rms=2.)
        self.assertFalse(self.app.take(row))
        self.assertAlmostEqual(self.app._core.cal.debt, .97)

    def test_recent_window_busy_and_delayed_debt(self):
        self.net.wait = 2
        g = np.arange(22*3).reshape(22, 3)/1000.
        for i in range(19):
            self.push(i, g=g[i])
        for i in range(19, 22):
            row = self.push(i, True, g=g[i])
            self.assertEqual(row['incoming'], 'accepted' if i == 19 else 'busy')
            self.assertEqual(row['request_seq'], 19)
            self.assertEqual(row['slot'], i-19)
            np.testing.assert_array_equal(self.net.inputs[-1], g[None, i-19:i+1].astype('f'))
            self.assertEqual(row['state'], 'selected' if i == 21 else 'wait')
        self.assertTrue(self.app.take(row))
        self.assertEqual(self.app.due, 23)
        self.assertEqual(self.push(22, True, rms=300.)['incoming'], 'busy')
        self.assertEqual((self.app.residuals, self.app._core.cal.debt), ((), 0.))
        next_row = self.push(23, True, rms=2.)
        self.assertEqual(next_row['observed_seq'], 23)
        self.assertEqual(next_row['incoming'], 'accepted')
        self.assertEqual(next_row['past'], 1)
        self.assertEqual(self.app.residuals, (6.,))
        self.assertAlmostEqual(next_row['debt'], .97)
        self.assertAlmostEqual(next_row['q'], 1.05*(1+.3*.97))

    def test_expiry_preserves_previous_feedback_and_cancels_only_latest(self):
        self.warm()
        first = self.push(19, True)
        self.assertTrue(self.app.take(first))
        self.push(20)
        row = self.push(21, True, rms=2.)
        old = self.app.residuals, self.app._core.cal.debt
        self.assertEqual(row['release_by_ns'], 21*BLOCK+20*MS)
        self.clock.now = row['release_by_ns']+1
        self.assertFalse(self.app.take(row))
        self.assertIsNone(self.app.due)
        self.assertIsNone(self.app._core.cal.pending)
        self.push(22)
        self.assertNotIn('observed_seq', self.push(23, rms=3.))
        self.assertEqual((self.app.residuals, self.app._core.cal.debt), old)

    def test_preparation_and_deadline_inclusive_to_one_ns(self):
        self.warm()
        self.net.extra = 20*MS
        row = self.push(19, True)
        self.assertEqual(row['preparation_floor_ns'], 20*MS)
        self.assertFalse(self.app.take(row.copy()))
        self.assertTrue(self.app.take(row))
        self.assertFalse(self.app.take(row))
        self.push(20)
        self.net.extra += 1
        bad = self.push(21, True)
        self.assertEqual((bad['state'], bad['reason']), ('aborted', 'preparation'))
        self.assertIsNone(self.app.due)
        self.assertFalse(self.app.take(bad))
        self.assertIsNone(self.app._core.cal.pending)

    def test_ninth_slot_cannot_bypass_total_budget(self):
        for over in (0, 1):
            with self.subTest(over=over):
                self.app.reset()
                self.net.wait = 99
                self.warm_without_fresh_provider()
                for j in range(8):
                    row = self.push(19+j, j == 0, end=19*BLOCK+j*110*MS)
                    self.assertEqual(row['state'], 'wait')
                self.net.extra = 20*MS+over
                row = self.push(27, end=19*BLOCK+880*MS)
                self.net.extra = 0
                self.assertEqual(row['elapsed_ns'], 900*MS+over)
                if over:
                    self.assertEqual(row['reason'], 'deadline')
                    self.assertFalse(self.app.take(row))
                    self.assertIsNone(self.app._core.cal.pending)
                else:
                    self.assertEqual((row['slot'], row['target_seq']), (8, 29))
                    self.assertTrue(self.app.take(row))

    def warm_without_fresh_provider(self):
        self.net.inputs.clear()
        self.warm()

    def test_deadline_rejection_before_inference(self):
        self.warm()
        row = self.push(19, True, delay=900*MS+1)
        self.assertEqual((row['state'], row['reason']), ('aborted', 'deadline'))
        self.assertFalse(self.net.inputs)

    def test_refused_measurement_cannot_be_delivered_or_increase_debt(self):
        self.warm()
        self.net.output = score(mu=2., upper=2.5)[None]
        row = self.push(19, True)
        self.assertEqual(row['decision'], 'temkinli')
        row['decision'] = 'oner'
        self.assertFalse(self.app.take(row))
        self.push(20)
        self.push(21, rms=3.)
        self.assertEqual(self.app.residuals, (2.,))
        self.assertEqual(self.app._core.cal.debt, 0.)

    def test_faults_abort_uncommitted_requests_and_allow_recovery(self):
        self.warm()
        invalid = [np.zeros((1, 30)), np.ones((1, 31), dtype=int),
                   np.full((1, 31), np.nan), np.zeros((2, 31)),
                   RuntimeError('provider unavailable')]
        for index, value in ((0, -.001), (21, -.25), (20, 1.01), (20, -.01)):
            z = score()
            z[index] = value
            invalid.append(z[None])
        for i, bad in enumerate(invalid):
            self.net.output = bad
            row = self.push(19+i, True)
            self.assertEqual(row['state'], 'aborted')
            self.assertEqual(row['reason'], 'inference_fault' if isinstance(bad, Exception) else 'invalid_output')
            self.assertFalse(self.app.take(row))
            self.assertEqual((self.app.residuals, self.app.due), ((), None))
        self.net.output = None
        self.assertTrue(self.app.take(self.push(19+len(invalid), True)))

    def test_gap_drops_history_and_prior_vessel_calibration(self):
        self.warm()
        self.assertTrue(self.app.take(self.push(19, True)))
        self.push(20)
        row = self.push(21, True, rms=3.)
        self.assertGreater(self.app._core.cal.debt, 0.)
        self.assertEqual(self.push(23)['reason'], 'discontinuity')
        self.assertFalse(self.app.take(row))
        self.assertIsNone(self.app.due)
        self.assertEqual(self.app.residuals, ())
        self.assertEqual(self.app._core.cal.debt, 0.)
        for i in range(24, 43):
            self.assertEqual(self.push(i, True)['state'], 'warming')
        self.assertEqual(self.push(43, True)['past'], 0)

    def test_invalid_target_never_updates_calibration(self):
        for g, rms in [(ZERO, -1.), (ZERO, np.nan), (ZERO, True), ((1., 0., 0.), .5),
                       ((np.inf, 0., 0.), 1.), ((0., 1.), 1.)]:
            with self.subTest(gyro=g, rms=rms):
                self.app.reset()
                self.warm_without_fresh_provider()
                self.assertTrue(self.app.take(self.push(19, True)))
                self.push(20)
                self.assertEqual(self.push(21, g=g, rms=rms)['reason'], 'sample')
                self.assertEqual((self.app.residuals, self.app.due), ((), None))
                self.assertEqual(self.app._core.cal.debt, 0.)

    def test_clock_reversal_at_handoff_cancels_feedback(self):
        self.warm()
        row = self.push(19, True)
        self.clock.now -= 1
        self.assertFalse(self.app.take(row))
        self.assertIsNone(self.app.due)
        self.assertEqual(self.push(20, True)['state'], 'warming')

    def test_real_network_and_stream_equal_through_delayed_feedback(self):
        clock = Clock()
        net = wave.Network()
        plain, guarded = wave.Planner(net=net), wave.GuardedPlanner(clock_ns=clock, net=net)
        rng = np.random.default_rng(549)
        selected = 0
        for k in range(230):
            clock.now = k*BLOCK
            x = rng.normal(size=3)*(.03 if (k//50)%2 else 1.)
            rms = float(math.hypot(*x)+.02)
            a = plain.push(k/10., x, rms)
            b = guarded.push(k, clock.now, x, rms)
            self.assertEqual(a['state'], b['state'])
            if a['state'] == 'selected':
                selected += 1
                self.assertEqual(guarded.take(b), a['decision'] == 'oner')
                self.assertEqual(b['target_seq'], k+2)
                for field in ('decision', 'slot', 'past', 'q', 'debt', 'upper'):
                    self.assertEqual(a[field], b[field])
            self.assertEqual(tuple(plain.cal.res), guarded.residuals)
            self.assertEqual(plain.cal.debt, guarded._core.cal.debt)
        self.assertEqual(selected, 5)
        self.assertEqual(len(guarded.residuals), 5)


if __name__ == '__main__':
    unittest.main()
