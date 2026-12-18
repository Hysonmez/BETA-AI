import io
import json
import math
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from takip import Tracker
from telemetri import Feed


class Forecast(unittest.TestCase):
    def test_missed_cycle_expires(self):
        tr = Tracker(12)
        tr.forecast_cycles = True
        warnings = []
        for i in range(460):
            t = i/5
            level = 3 + min(8, t//10 + min(t%10,2)/2)
            r = tr.update(t, level)
            self.assertNotEqual(r['state'], 'limit')
            if r['state']=='near':
                self.assertTrue(tr.conditional)
                warnings.append(t)
        self.assertTrue(warnings)
        self.assertLess(max(warnings),82)
        self.assertIsNone(r['eta'])

    def test_opt_out_survives_reset(self):
        tr = Tracker(12)
        tr.forecast_cycles = False
        tr.update(0,3)
        for i in range(460):
            t = i/5
            tr.update(t+5,3+min(8,t//10+min(t%10,2)/2))
            self.assertFalse(tr.conditional)
            self.assertFalse(tr.forecast_cycles)

    def test_stop_after_two(self):
        tr = Tracker(12)
        for i in range(200):
            t = i/5
            r = tr.update(t, 8+min(2,t//8+min(t%8,2)/2))
            self.assertNotIn(r['state'], ('near','limit'))

    def test_swells_without_growth(self):
        for rate in (0, -.035):
            tr = Tracker(12)
            for i in range(290):
                t = i/5
                z = 10.6+rate*t+.47*math.sin(4*t)+.12*math.sin(2*t)
                self.assertNotIn(tr.update(t,z)['state'], ('near','limit'))

    def test_gap_clears_prediction(self):
        tr = Tracker(12)
        for i in range(100):
            t = i/5
            r = tr.update(t, 3+.3*t+.4*math.sin(t*5))
        self.assertEqual(r['state'], 'near')
        self.assertIsNone(tr.update(20,None)['eta'])
        self.assertEqual(tr.update(22,10)['state'], 'wait')

    def test_feed(self):
        tr = Tracker(12)
        out = io.StringIO()
        writer = Feed(out)
        for i, x in enumerate((12.2,11.9,11.8, None)):
            r = tr.update(i/5, x)
            r['ek_cm'] = 12.9
            writer.write(7,'file',12,r,False)
        packets = list(map(json.loads, out.getvalue().splitlines()))
        self.assertEqual([p['seq'] for p in packets], [1,2,3,4])
        self.assertTrue(packets[0]['above'])
        self.assertFalse(packets[2]['above'])
        self.assertEqual(packets[2]['state'], 'limit')
        self.assertFalse(packets[-1]['valid'])
        self.assertIsNone(packets[-1]['level_cm'])
        self.assertIsNone(packets[-1]['eta_s'])
        self.assertNotIn('ek_cm', packets[-1])
