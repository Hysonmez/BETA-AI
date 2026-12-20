"""Causality and delivery checks for ordinary V1.9 with synthetic gyroscope data."""
import unittest
from unittest.mock import patch

import numpy as np

from src import fusion19, hf19
from src.team19 import Team, Delivery, rule
from training.replay19 import COLS, series


def samples(seed=0, scale=.01):
    return np.random.default_rng(seed).normal(0, scale, (31, 10, 3))


def play(team, raw):
    """Supply exactly the last 20 block means and the corresponding 80 raw readings."""
    rows = []
    for j in range(9):
        x = raw[j:j+20]
        rows.append(team.step(x.mean(1).astype('f'), j, x[-8:].reshape(80, 3)))
        if all(team.decisions):
            break
    return rows


class Rules19(unittest.TestCase):
    @staticmethod
    def decide(**options):
        args = dict(base=False, mu=1., risk=.2, scale=.5, q=1., limit=.2,
                    wave=1.5, raw=None, sparse=False)
        return rule(**dict(args, **options))

    def test_block_only_inclusive_bounds_and_veto(self):
        self.assertEqual(self.decide(), (True, 6))
        self.assertEqual(self.decide(base=True), (True, 1))
        self.assertEqual(self.decide(risk=np.nextafter(.2, 1.)), (False, 3))
        self.assertEqual(self.decide(mu=1.51), (False, 4))
        self.assertEqual(self.decide(q=1.001), (False, 5))

    def test_hf_needs_same_target_support_even_at_high_confidence(self):
        h = dict(prob=.9, mu=1., upper=1.5, offer=False)
        self.assertEqual(self.decide(raw=h, risk=.99), (True, 2))
        self.assertFalse(self.decide(raw=dict(h, prob=.899999))[0])
        self.assertFalse(self.decide(wave=1.50001, raw=dict(h, prob=1., offer=True))[0])
        self.assertEqual(self.decide(base=True, wave=1.51, raw=h), (False, 3))

    def test_sparse_condition_and_alternative_mixed_confirmation(self):
        h = dict(prob=.93, mu=1., upper=1.5, offer=False)
        self.assertEqual(self.decide(raw=h, sparse=True, risk=.99), (False, 3))
        self.assertEqual(self.decide(raw=h, sparse=True, risk=.99, base=True), (True, 2))
        self.assertEqual(self.decide(raw=dict(h, offer=True), sparse=True, risk=.99), (True, 2))
        self.assertEqual(self.decide(raw=h, sparse=True), (True, 6))
        high = dict(h, upper=1.5001)
        self.assertEqual(self.decide(raw=high, base=True), (True, 1))
        self.assertFalse(self.decide(raw=high, risk=.20001)[0])

    def test_quantile_warmup_bounding_and_eviction(self):
        q = fusion19.Uncertainty()
        for _ in range(7):
            q.observe(.5, .2, 2.)
            self.assertEqual(q.factor(), 1.)
        q.observe(.5, .2, 2.)
        self.assertAlmostEqual(q.factor(), (24+8*2.5)/32 * (1+.08*7))
        for _ in range(48):
            q.observe(.5, .2, .5)
        self.assertEqual(len(q.res), 48)
        self.assertAlmostEqual(q.factor(), (24+48*.4)/72)
        for bad in [(1., 0., 2.), (0., 1., -1.), (-1., 1., 0.), (np.nan, 1., 0.),
                    (0., np.inf, 1.), (0., 1., np.nan)]:
            with self.subTest(values=bad), self.assertRaises(ValueError):
                q.observe(*bad)
        self.assertEqual(list(q.res), [0.]*48)

    def test_rotation_preserves_scalar_physics_and_mixing(self):
        rng = np.random.default_rng(190)
        g = rng.normal(size=(4, 20, 3))
        z = rng.uniform(size=(4, 2, 31))
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        params = fusion19.load_weights()
        a = fusion19.forecast(params, g, z)
        b = fusion19.forecast(params, g@rotation, z)
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(a[:, 3:6].sum(1), 1.)
        self.assertTrue((a[:, 2] > 0).all())
        self.assertTrue(((a[:, 1] >= 0) & (a[:, 1] <= 1)).all())
        self.assertTrue((fusion19.forecast(params, g, z, physics=False)[:, 5] == 0).all())
        np.testing.assert_allclose(fusion19.forecast(params, g, z, mix=False)[:, 0], z[:, 0, 0])
        # Axis-specific HF input vectors rotate. Only their scalar summaries are invariant.
        raw = rng.normal(size=(2, 80, 3))
        x, scale = hf19.encode(raw)
        u, other = hf19.encode(raw@rotation)
        np.testing.assert_allclose(scale, other, rtol=1e-6)
        np.testing.assert_allclose(x[:, 105:], u[:, 105:], rtol=1e-5, atol=2e-5)
        self.assertFalse(np.allclose(x[:, :105], u[:, :105]))

    def test_corrupt_inputs_and_weight_checksum(self):
        g, z = np.zeros((1, 20, 3)), np.zeros((1, 2, 31))
        for history, prediction in [(g[:, :-1], z), (g, z[:, 0]), (g+1001, z),
                                     (g+np.nan, z), (g, z+np.inf), (g, z-1.)]:
            with self.assertRaises(ValueError):
                fusion19.inputs(history, prediction)
        with patch.object(type(fusion19.WEIGHTS), 'read_bytes', return_value=b'invalid'):
            with self.assertRaisesRegex(RuntimeError, 'damaged model'):
                fusion19.load_weights()


class Causality19(unittest.TestCase):
    def setUp(self):
        self.team = Team()

    def test_selected_once_no_early_override_and_metric_alignment(self):
        raw = samples(13, .5)
        g = raw.mean(1).astype('f')
        # Even a model promising near certainty must wait for the timing policy.
        result = dict(prob=.9999, mu=.1, upper=.2, offer=True)
        with patch.object(self.team.hf, 'infer', return_value=result) as sensor:
            rows = play(self.team, raw)
        self.assertEqual(sum(r['state']=='selected' for r in rows), 1)
        e = self.team.event
        slot = e['slot']
        self.assertGreater(slot, 0)
        self.assertLess(slot, len(rows)-1)
        self.assertTrue(all(r['state']=='wait' for r in rows[:slot]))
        self.assertTrue(all(r['state']=='shadow' for r in rows[slot+1:]))
        self.assertEqual(e['earlier'], 0)
        self.assertEqual(self.team.decisions[e['timing']]['slot'], slot)
        self.assertEqual(sensor.call_count, 1)
        np.testing.assert_array_equal(sensor.call_args.args[0], raw[slot+12:slot+20].reshape(80,3))
        # The mixture must use both networks on the selected slot, including an
        # expert whose own independent decision may already have completed.
        window = g[None, slot:slot+20]
        z = np.stack([tap.net.infer(window) for tap in self.team.taps], 1)
        m = fusion19.forecast(self.team.params, window, z)[0]
        np.testing.assert_allclose([e['mix'], e['risk'], e['scale'], *e['weights']], m[:6])

    def test_recompute_current_expert_after_its_own_earlier_selection(self):
        raw = samples(7, 1.)
        play(self.team, raw)
        slot = self.team.event['slot']
        self.assertLess(self.team.decisions[1]['slot'], slot)
        g = raw[None, slot:slot+20].mean(2).astype('f')
        expected = np.stack([tap.net.infer(g) for tap in self.team.taps], 1)
        forecast = fusion19.forecast(self.team.params, g, expected)[0]
        np.testing.assert_allclose(self.team.event['mix'], forecast[0], atol=1e-7)

    def test_future_gyro_truth_and_lead_are_not_decision_features(self):
        def run(raw):
            gyro = raw[:29].mean(1).astype('f')[None]
            truth = np.sqrt((raw[21:]**2).sum(-1).mean(1))[None]
            hf = raw[12:28].reshape(1,160,3)
            a = series(self.team, 'synthetic', np.array([19]), gyro, truth,
                       np.arange(10)[None]/10, (hf, np.full((1,9), 123.+truth[0,0])))
            return dict(zip(COLS, a[0]))
        raw = samples()
        first = run(raw)
        slot = int(first['slot'])
        raw[20+slot:] = samples(8, 22.)[20+slot:]
        second = run(raw)
        self.assertNotEqual(first['selected'], second['selected'])
        self.assertNotEqual(first['lead_ms'], second['lead_ms'])
        for key in ('slot','model','yes','mu','upper','reason','wave','mix','scale','risk','hf_prob','q'):
            self.assertEqual(first[key], second[key], key)

    def test_feedback_is_applied_once_and_only_after_commit(self):
        t = self.team
        rows = play(t, samples())
        selected = next(x for x in rows if x['state']=='selected')
        mu, scale = selected['mix'], selected['scale']
        selected.update(mix=-1., scale=0., slot=9)
        self.assertNotEqual(t.event['slot'], 9)
        with self.assertRaises(RuntimeError):
            t.step(samples()[:20].mean(1), 0)
        for values, delays in [([1.]*3, [0.]*3), ([np.inf]*4,[0.]*4), ([0.]*4,[-1.]*4)]:
            with self.assertRaises(ValueError):
                t.finish(values, delays)
            self.assertFalse(t.unc.res)
            self.assertFalse(t.timing.router.history)
        t.finish([.6]*4, [0.]*4)
        self.assertAlmostEqual(t.unc.res[-1], (.6-mu)/scale)
        self.assertEqual(len(t.timing.router.history), 1)
        with self.assertRaises(ValueError):
            t.finish([.6]*4, [0.]*4)
        t.reset()
        self.assertFalse(t.active or t.unc.res or t.recent or t.timing.router.history)
        self.assertIsNone(t.event)
        self.assertIsNone(t.raw)

    def test_bad_slot_incomplete_feedback_and_mid_request_mode_change(self):
        g = samples(13, .5)[:20].mean(1)
        t = self.team
        self.assertEqual(t.step(g,0)['state'], 'wait')
        with self.assertRaises(ValueError):
            t.finish([0.]*4,[0.]*4)
        with self.assertRaises(ValueError):
            t.step(g,2)
        with self.assertRaises(ValueError):
            t.step(g,1,np.zeros((80,3)))
        t.reset()
        self.assertIsNone(t.timing.router.pending)


class Streaming19(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.app = Delivery(clock_ns=lambda:self.now)
        self.raw = samples()

    def send(self, index, raw=None, lag=0, request=None):
        end = index*100_000_000
        self.now = end+lag
        return self.app.push_samples(index, end, self.raw[index] if raw is None else raw, request)

    def warm(self):
        for i in range(19):
            self.send(i)

    def test_reused_input_buffer_is_owned_and_recent_window_aligned(self):
        offered = np.empty((10,3))
        with patch.object(self.app.team.hf, 'infer', wraps=self.app.team.hf.infer) as predict:
            for i in range(20):
                offered[:] = self.raw[i]
                event = self.send(i, offered)
                offered.fill(np.nan)
        self.assertEqual(event['state'], 'selected')
        self.assertEqual(predict.call_count, 1)
        np.testing.assert_array_equal(predict.call_args.args[0], self.raw[12:20].reshape(80,3))
        np.testing.assert_allclose(np.stack(self.app._history), self.raw[:20].mean(1), atol=1e-7)
        self.assertEqual(self.app.due, 21)
        self.assertFalse(self.app.take(dict(event)))
        self.assertTrue(self.app.take(event))
        self.assertFalse(self.app.take(event))

    def test_settles_selected_target_only_after_final_shadow_target(self):
        self.raw = samples(13,.5)
        self.warm()
        records = {}
        for i in range(19,28):
            r = self.send(i, request=(i in (19,22)))
            records[i]=r
            if i==22:
                self.assertEqual(r['incoming'], 'busy')
            if r['state']=='selected':
                self.assertEqual(self.app.due, i+2)
        target = self.app.team.event['slot']+21
        slots = [entry['slot'] for entry in self.app.team.decisions]
        pending = max(slots)+21
        self.assertLess(target,pending)
        self.assertEqual(records[target]['observed_seq'],target)
        for i in range(28,pending):
            self.send(i)
        self.assertFalse(self.app.team.unc.res or self.app.team.recent)
        self.assertTrue(self.send(pending).get('settled'))
        e = self.app.team.event
        expected = np.sqrt((self.raw[target]**2).sum(1).mean())
        self.assertAlmostEqual(self.app.team.unc.res[-1], (expected-e['mix'])/e['scale'])
        self.assertEqual(list(self.app.team.recent),[e['base_upper']<=1.5])
        self.assertIsNone(self.app.due)

    def test_constant_sensor_and_corruption_are_rejected_and_reset(self):
        for i in range(8):
            r = self.send(i, np.ones((10,3)))
        self.assertEqual((r['state'],r['reason']), ('reset','frozen'))
        for invalid in [np.zeros((9,3)), np.zeros((10,2)), np.full((10,3),np.nan),
                        np.full((10,3),np.inf), np.full((10,3),1001.)]:
            self.send(0)
            self.assertEqual(self.send(1,invalid)['reason'], 'samples')
            self.assertFalse(self.app.sensor)
            self.assertIsNone(self.app.mode)
            self.assertIsNone(self.app.team.raw)

    def test_mixed_stream_modes_fail_in_both_directions(self):
        self.send(0)
        self.assertEqual(self.app.push(1,0,[0,0,0],0.)['reason'],'mixed')
        self.assertEqual(self.app.push(0,0,[0,0,0],0.)['state'],'idle')
        self.assertEqual(self.send(1)['reason'],'mixed')
        self.warm()
        event = self.send(19)
        self.assertEqual(self.send(21)['reason'],'discontinuity')
        self.assertFalse(self.app.take(event))
        self.assertIsNone(self.app.due)
        self.assertFalse(self.app.sensor or self.app.team.recent or self.app.team.unc.res)
        self.assertEqual(self.send(22,request=True)['state'],'warming')

    def test_20ms_cutoff_includes_producer_lag_and_final_handoff(self):
        self.warm()
        event = self.send(19,lag=20_000_000)
        self.assertEqual(event['decision'],'oner')
        self.now += 1
        self.assertFalse(self.app.take(event))
        self.app.reset()
        self.warm()
        late = self.send(19,lag=20_000_001)
        self.assertEqual((late['state'],late['reason']), ('aborted','preparation'))
        self.assertFalse(self.app.take(late))
        self.assertIsNone(self.app.due)

    def test_nonfinite_onnx_tensor_stops_stream(self):
        self.warm()
        with patch.object(self.app.team.hf.engines[0], 'run',
                          return_value=[np.full((1,15),np.nan)]):
            event = self.send(19)
        self.assertEqual((event['state'],event['reason']), ('reset','expert'))
        self.assertFalse(self.app.take(event))
        self.assertIsNone(self.app.team.timing.router.pending)
        self.assertIsNone(self.app.team.raw)


if __name__ == '__main__':
    unittest.main()
