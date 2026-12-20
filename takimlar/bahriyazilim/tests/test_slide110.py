"""Causality, true clocks and duplicate accounting for the separate sliding experiment."""
import csv
from hashlib import sha256
import json
import unittest

import numpy as np

from src.slide110 import Score, Selection, FirstOffer, Models
from training.slide110 import (DOC, ROOT, TICK, grids, inspect, physical, regular, report)
from training.flow19 import continuous


YES = Score(.90, 1.50, 1.50, False)
NO = Score(.89, 1., None, False)


class Probe:
    def __init__(self, positions):
        self.seen = []
        self.positions = positions

    def __call__(self, history):
        self.seen.append(history.copy())
        return YES if len(self.seen)-1 in self.positions else NO


class Sliding(unittest.TestCase):
    def test_only_reached_observations_and_no_second_release(self):
        rng = np.random.default_rng(110)
        raw = rng.normal(size=(300,3)).astype('f')
        block = np.empty(3,dtype='f')
        model = Probe([3,4])
        app = FirstOffer(model)
        picks = []
        for j in range(len(raw)):
            block[:] = raw[j]
            event = app.push(j, j*TICK, block, request=j==199)
            block.fill(0)
            if event:
                picks.append(event)
        self.assertEqual(len(picks),1)
        self.assertEqual(picks[0].seq,202)
        self.assertEqual(picks[0].target,(213,222))
        self.assertEqual(len(model.seen),4)
        np.testing.assert_array_equal(model.seen[-1], raw[3:203])

    def test_earliest_of_threshold_and_second_confirmation(self):
        scores = {j:NO for j in range(199,280)}
        scores.update({201:Score(.99,1.2,2.,True),203:YES,204:YES,207:YES})
        rows = grids(199,np.arange(300)*TICK,scores)
        self.assertEqual(rows['raw'].offset,2)
        self.assertEqual(rows['joint'].offset,4)
        self.assertEqual(rows['persistent'].offset,5)
        self.assertEqual(rows['start_6'].offset,8)
        self.assertNotIn('strong_joint',rows)

    def test_preparation_invisible_and_tenth_target_not_moved(self):
        t = np.arange(300)*TICK
        x = np.zeros((300,3))
        event = Selection(279,80,int(t[279]),YES)
        x[280:290] = 100.  # exactly the ten unseen preparation readings
        x[290:,0] = 1.5
        rec = inspect('test',199,event,t,x)
        self.assertEqual(rec['actual'],1.5)
        self.assertEqual(rec['lead_ms'],110.)
        self.assertEqual(rec['delay_ms'],800.)
        self.assertIsNone(rec['physical100'])  # no extrapolating beyond the last reading
        self.assertEqual(report([rec],1)['correct'],1)

    def test_measured_target_end_deadline_one_nanosecond_and_no_reselection(self):
        t = np.arange(300)*TICK
        x = np.zeros((300,3))
        event = Selection(279,80,int(t[279]),YES)
        t[299] += 100_000_000
        row = inspect('test',199,event,t,x)
        self.assertEqual(row['late'],0)
        t[299] += 1
        row = inspect('test',199,event,t,x)
        self.assertEqual(row['late'],1)
        self.assertEqual(report([row],1)['correct'],0)

    def test_clock_polling_skips_stale_readings_and_preserves_target(self):
        t = np.arange(300)*TICK
        t[200:202] = t[199]+np.array([1_000_000,4_000_000])
        scores = {j:NO for j in range(199,280)}
        scores[200]=scores[201]=YES
        events = grids(199,t,scores)
        self.assertEqual(events['joint'].seq,200)
        self.assertEqual(events['timer'].seq,201)
        self.assertEqual(events['timer'].target,(212,221))
        self.assertEqual(events['timer'].stamp_ns,t[199]+TICK)
        self.assertLess(events['timer'].stamp_ns,t[202])

    def test_no_extrapolation_or_frozen_history(self):
        x = np.ones((200,3))
        with self.assertRaises(ValueError):
            regular(np.arange(200)*1_000_000, x)
        with self.assertRaises(ValueError):
            Models()(x)
        x[:,1]=np.arange(200)
        np.testing.assert_array_equal(regular(np.arange(200)*TICK,x),x[-80:])
        x[:,1] = 0.
        self.assertAlmostEqual(physical(np.arange(200)*TICK,x,0),np.sqrt(2.))

    def test_stream_gap_reset_and_warmup(self):
        app = FirstOffer(Probe([0]))
        app.push(0,0,np.zeros(3))
        with self.assertRaises(ValueError):
            app.push(2,2*TICK,np.zeros(3))
        self.assertFalse(app.history)
        with self.assertRaises(ValueError):
            app.push(0,0,np.zeros(3),request=True)
        self.assertIsNone(app.start)
        with self.assertRaises(ValueError):
            app.push(0,0,np.array([0.,0.,np.inf]))
        self.assertIsNone(app.last)

    def test_stored_counts_unique_targets_and_unmodified_first_target(self):
        data = json.loads((DOC/'summary.json').read_text())
        for key,digest in data['sha256'].items():
            self.assertEqual(sha256((ROOT/key).read_bytes()).hexdigest(),digest)
        self.assertEqual(data['n'],173)
        with (DOC/'requests.csv').open(encoding='utf8') as f:
            requests = list(csv.DictReader(f))
        with (DOC/'calls.csv').open(encoding='utf8') as f:
            calls = [r for r in csv.DictReader(f) if r['method']=='joint']
        for key,ix,t,x in continuous():
            selected = [r for r in requests if r['voyage']==key]
            self.assertEqual([int(r['origin_sample']) for r in selected],list(ix*10+9))
            for row in (r for r in calls if r['voyage']==key):
                start,origin,offset=(int(row[k]) for k in ('target_start','origin_sample','offset'))
                self.assertEqual(start,origin+offset+11)
                self.assertAlmostEqual(float(row['delay_ms']),(t[start+9]-t[origin+20])/1.e6)
                self.assertAlmostEqual(float(row['lead_ms']),(t[start]-t[start-11])/1.e6)
                self.assertAlmostEqual(float(row['actual']),np.linalg.norm(x[start:start+10].astype('d'))/np.sqrt(10))
        for tag,file in [('repeated_starts','targets.csv'),('regular_starts','regular-targets.csv')]:
            record=data[tag]
            with (DOC/file).open(encoding='utf8') as f:
                values=list(csv.DictReader(f))
            self.assertEqual(len(values),record['distinct_targets'])
            self.assertEqual(sum(int(r['uses']) for r in values),record['total']['yes'])
            self.assertEqual(sum(int(r['uses'])*int(r['wrong']) for r in values),record['total']['wrong'])
            self.assertEqual(sum(int(r['wrong']) for r in values),record['wrong_distinct'])


if __name__=='__main__':
    unittest.main()
