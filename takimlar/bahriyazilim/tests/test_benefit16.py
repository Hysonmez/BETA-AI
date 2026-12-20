"""Tests of causal packet matching and branch separation. No raw requests required."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import numpy as np

from training.benefit16 import (check_lock, DOC, MAX_GAP, ZERO, TRIPS, at_packet, controls, first_after,
                                group, read_matrix, reference_error, replay)
from training.benefit16_report import derived, eligible, select_rows, shuffle_slots


class TriggerBenefit16(unittest.TestCase):
    def test_manifest_is_independent_and_pinned(self):
        with TemporaryDirectory() as temp, patch('training.benefit16.DOC', Path(temp)):
            (Path(temp)/'v14.sha256').write_text('')
            with self.assertRaisesRegex(ValueError, 'V1.4 lock manifest'):
                check_lock()

    def test_strict_future_no_reuse(self):
        t = np.asarray([1.00,1.10,1.32,1.57])
        np.testing.assert_array_equal(first_after(t, np.array([1.09,1.10,1.11,1.56,1.57,2.])),
                                      [1,2,2,3,-1,-1])

    def test_reference_rejects_gaps_and_extrapolation(self):
        gt = np.asarray([[1., 2., 0.], [2., 2., .1], [3., 3., .4]])
        q = np.array([-.01,.025,.1,.2,.45])
        observed = np.array([[1.,2.],[1.25,2.],[2.,3.],[9.,0.],[1.,1.]])
        np.testing.assert_allclose(reference_error(gt,q,observed), [-1.,0.,1.,-1.,-1.])

    def test_packet_motion_uses_only_preceding_ten(self):
        imu = np.zeros((20,7))
        imu[:,-1] = np.arange(20)*.01
        imu[:,3] = np.deg2rad(4.)
        imu[10:,3] *= 40
        np.testing.assert_allclose(at_packet(imu, np.array([.085,.095,1.])), [-1.,4.,-1.])

    def test_policy_sees_one_step_at_a_time(self):
        class Probe:
            def reset(self):
                self.calls = []
                self.cal = self

            def evaluate(self, batch, step):
                self.calls.append((step, len(batch), np.max(batch)))
                return dict(state='selected' if step == 2 else 'wait',
                            decision='oner', estimate=1.)

            def observe(self, estimate, value):
                self.calls.append(('feedback',estimate,value))

        probe = Probe()
        probe.profile = type('Profile',(),dict(cap=8))
        g = np.broadcast_to(np.arange(29)[None,:,None], (1,29,3))
        y = np.arange(10)[None,:]
        result = replay(probe, np.array([19]), g, y)
        self.assertEqual(probe.calls, [(0,20,19),(1,20,20),(2,20,21),('feedback',1.,2)])
        np.testing.assert_array_equal(result, [[19,2,1]])

    def test_frozen_scope_and_rms_rule(self):
        for i in (0,6,7,8,9,10,11,14):
            with self.assertRaises(ValueError):
                group(i)
        x = np.full((3,10),10.)
        x[0,2] = 1.5
        x[1,9] = .01
        x[2,0] = 1.
        np.testing.assert_array_equal(controls(x)['rms'], [2,8,0])


class PackagedEvidence16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read_matrix(DOC/'forward.npz')
        cls.cols = derived(cls.data)

    def test_offline_evidence_matches_both_frozen_cpu_replays(self):
        self.assertEqual(len(self.data['trip']),355)
        self.assertEqual(set(self.data['trip']),set(TRIPS))
        for method in ('first','gru','stop'):
            c = self.cols[method]
            self.assertTrue(np.all((c['received']>c['trigger']) & (c['trigger']>c['commitment'])))
            self.assertTrue(np.all(c['trigger'] < c['end']))

    def test_no_future_label_dependency(self):
        baseline = select_rows(self.data)
        changed = dict(self.data, error=None, packet=None, packet_rms=None, rms=None, ends=None)
        alternate = select_rows(changed)
        for name in baseline:
            np.testing.assert_array_equal(baseline[name],alternate[name])

    def test_invalid_packet_is_not_replaced(self):
        methods = ('first','gru','stop')
        common = eligible(self.cols, methods)
        self.assertEqual(sum(common),325)
        i = np.flatnonzero(common)[0]
        altered = dict(self.cols)
        altered['stop'] = dict(self.cols['stop'],error=self.cols['stop']['error'].copy())
        altered['stop']['error'][i,ZERO] = -1.
        self.assertFalse(eligible(altered,methods)[i])
        altered['stop'] = dict(self.cols['stop'],gap=self.cols['stop']['gap'].copy())
        altered['stop']['gap'][i] = MAX_GAP+1e-5
        self.assertFalse(eligible(altered,methods)[i])

    def test_same_horizon_permutation_is_reproducible(self):
        data = self.data
        rows = data['trip'] <= 5
        a = shuffle_slots(data,self.cols,rows,'stop')
        b = shuffle_slots(data,self.cols,rows,'stop')
        self.assertEqual(a,b)
        self.assertEqual(a['repetitions'],5000)


if __name__ == '__main__':
    unittest.main()
