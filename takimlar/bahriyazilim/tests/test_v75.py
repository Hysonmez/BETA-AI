import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'training')]
from ida import Climate, Climate75, Live, Scenario
from iklim7.sicak75 import Temperature
from iklim7.dongu import olaylar
from kanit75 import read, score


class Heating(unittest.TestCase):
    def test_prefix_independent_of_future(self):
        def run(end):
            state=Climate75()
            return [state.add((32+.01*min(i,40) if i<65 else end,50),'sim')
                    for i in range(80)]
        self.assertEqual(run(37)[:65],run(29)[:65])

    def test_isolated_spike(self):
        for j in [1,7,14,31,75]:
            m=Temperature()
            rows=[m.update(30+.4*(i==j),False) for i in range(130)]
            self.assertFalse(any(r[1] for r in rows))

    def test_steady_and_delay(self):
        m=Climate75()
        r=[m.add((35.,51.),'sim') for i in range(150)]
        self.assertFalse(any(a['warning'] or a['heating_event'] for a in r))
        self.assertIsNone(r[8]['pred75'])
        self.assertEqual(r[9]['pred75'][0],35.)
        self.assertIsNone(r[38]['mae75'])
        self.assertEqual(r[39]['mae75'][0],0.)
        self.assertEqual(r[-1]['n'],111)

    def test_increasing_and_reset(self):
        m=Climate75()
        r=[m.add((35+max(i-22,0)*.012,52.),'sim') for i in range(60)]
        events=olaylar([i for i,a in enumerate(r) if a['warning']],
                       [i for i,a in enumerate(r) if a['heating_event']],len(r))
        self.assertEqual(len(events['eslesme']),1)
        self.assertFalse(events['karsiliksiz'])
        self.assertFalse(r[-1]['rising'])
        i,j=events['eslesme'][0]
        self.assertLess(i,j)

    def test_live_gap_forgets_trend(self):
        live=Live(lambda:(38.,40.))
        for t in range(40):
            live.step(t)
        self.assertEqual(live.get(39)['n'],1)
        live.step(50)
        self.assertIsNone(live.get(50)['pred75'])
        self.assertIsNone(live.get(50)['mae75'])
        self.assertFalse(live.get(50)['warning'])

    def test_control_fan_and_targets_unchanged(self):
        m,n=Climate(),Climate75()
        for t in [35.]*20+[42.,41.,40.,39.]*15:
            a,b=m.add((t,60),'sim'),n.add((t,60),'sim')
            for key in ['pred72','fan','heating_event','n']:
                self.assertEqual(a[key],b[key])
            self.assertEqual(a['warning'],b['warning73'])
            if b['pred75']:
                self.assertEqual(a['pred72'][1],b['pred75'][1])
                self.assertLessEqual(abs(b['pred75'][0]-t),.2001)

    def test_dashboard(self):
        self.assertIsInstance(Scenario('baskin','archive').air,Climate75)
        self.assertIn('pred75',(ROOT/'web/ida.js').read_text())

    def test_delayed_error(self):
        m=Climate75()
        x=[30+.01*i for i in range(140)]
        out=[m.add((t,41),'sim') for t in x]
        errors=[abs(out[j-30]['pred75'][0]-x[j]) for j in range(39,len(x))]
        self.assertAlmostEqual(out[-1]['mae75'][0],sum(errors)/len(errors),places=5)

    def test_development_record(self):
        r=score(read(ROOT/'docs/v74/watch/air.jsonl'),False)
        self.assertEqual(len(r['events']['v73']['karsiliksiz']),7)
        self.assertEqual(len(r['events']['v75']['eslesme']),15)
        self.assertFalse(r['events']['v75']['karsiliksiz'])
        self.assertLess(r['mae']['v75'][0],r['mae']['v73'][0])

    def test_incomplete_window(self):
        self.assertEqual(olaylar([582],[],600)['tamamlanmadi'],[582])
        self.assertEqual(olaylar([569],[],600)['karsiliksiz'],[569])
        with self.assertRaises(ValueError):
            score([],True)


if __name__=='__main__':
    unittest.main()
