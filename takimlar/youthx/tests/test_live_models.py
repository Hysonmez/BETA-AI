import time
import unittest
from threading import Event
from unittest.mock import Mock

import numpy as np

from youthx.operator import Station, FULL_VIEW
from youthx.review import Reviewer, caption, decode


class LiveModels(unittest.TestCase):
    def setUp(self):
        self.edge = Mock(roi=FULL_VIEW)
        self.edge.margin.return_value = -0.5
        self.refs = Mock()
        self.refs.target.return_value = 'fabric'
        self.review = Mock()
        self.review.snapshot.return_value = None
        self.station = Station(self.refs, edge=self.edge, reviewer=self.review)
        self.rgb = np.zeros((180,320,3),np.uint8)

    def feed(self, n):
        self.station.receive(self.rgb, time.monotonic(), n)

    def test_edge_latches_without_making_up_boxes(self):
        for i in range(3):
            self.feed(i)
        self.station.command('start')
        self.edge.margin.return_value = 0.25
        self.feed(3)
        self.feed(4)
        state = self.station.snapshot()
        self.assertEqual(state['status'], 'stop')
        self.assertEqual(state['evidence'].number, 3)
        self.assertFalse(state['evidence'].defects)
        self.review.submit.assert_called_once_with(state['evidence'])
        self.refs.inspect.assert_not_called()
        self.edge.margin.return_value = -.1
        for i in range(5,8):
            self.feed(i)
        self.assertEqual(self.station.snapshot()['status'],'stop')
        self.station.command('reset')
        self.assertEqual(self.station.snapshot()['status'],'ready')
        self.assertEqual(self.review.clear.call_count,2)

    def test_empty_fixture_skips_models(self):
        self.refs.target.return_value='foreign'
        self.feed(1)
        self.edge.margin.assert_not_called()
        with self.assertRaises(ValueError):
            self.station.command('review')
        self.review.submit.assert_not_called()

    def test_manual_review_does_not_arm(self):
        self.feed(1)
        self.station.command('review')
        self.review.submit.assert_called_once_with(self.station.latest)
        self.assertFalse(self.station.armed)

    def test_alignment_and_suppression(self):
        output=np.zeros((1,8,4),np.float32)
        output[0,:4,:3]=np.array([[288,288,144,72]]*3).T
        output[0,4,0]=.9
        output[0,4,1]=.8
        output[0,6,2]=.7
        hits=decode(output,576,(40,10,160,160))
        self.assertEqual([x.kind for x in hits],['oil','hole'])
        self.assertEqual([caption(x) for x in hits],['Yağ  %90','Delik  %70'])
        r=hits[0].region
        self.assertEqual((r.left,r.top,r.right,r.bottom),(100,80,140,100))

    def test_sigmoid_rounding_does_not_discard_another_class(self):
        output = np.zeros((1,8,1),np.float32)
        output[0,:4,0] = (112,112,60,40)
        output[0,4:,0] = (-6e-8,.1,.675,.2)
        hit, = decode(output,224,(58,8,160,164))
        self.assertEqual(caption(hit),'Delik  %68')
        for invalid in (-.2,1.3,np.nan):
            output[0,4,0] = invalid
            with self.assertRaises(ValueError):
                decode(output,224,(58,8,160,164))

    def test_cancelled_inference_does_not_reappear(self):
        entered, release=Event(), Event()
        def analyze(frame, progress):
            entered.set()
            release.wait(2)
            return 'finished',[]
        reviewer=Reviewer(Mock(analyze=analyze))
        try:
            self.feed(1)
            reviewer.submit(self.station.latest)
            self.assertTrue(entered.wait(2))
            reviewer.clear()
        finally:
            release.set()
            reviewer.close()
        self.assertIsNone(reviewer.snapshot())
