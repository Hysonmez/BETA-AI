import unittest
from unittest.mock import Mock
import time

import numpy as np

from youthx.operator import Station
from youthx.pair import evidence,Decision,classify
from youthx.review import caption


class PairTests(unittest.TestCase):
    def test_colour_geometry_uses_roi_offset_without_changing_decisions(self):
        logits=np.full((14,14,4),-6.)
        logits[5:9,4:9,2]=4
        rgb=np.full((180,320,3),200,np.uint8)
        rgb[85:90,140:155]=[25,65,195]
        roi=(58,8,160,164)
        base=classify(None,logits,[.425,.5],roi)
        result=classify(Mock(pixels=rgb),logits,[.425,.5],roi)
        self.assertEqual(result.flags,base.flags)
        self.assertEqual(result.scores,base.scores)
        r=result.hits[0].region
        self.assertTrue(r.left<=140<155<=r.right and r.top<=85<90<=r.bottom)
        self.assertLess(r.right-r.left,base.hits[0].region.right-base.hits[0].region.left)

    def test_both_spray_and_coloured_marks_are_paint(self):
        for channel in (1,2):
            logits=np.full((14,14,4),-6.)
            logits[3:5,8,channel]=4
            d=classify(None,logits,[.425,.5],(58,8,160,164))
            self.assertEqual(d.flags,(False,True))
            self.assertEqual(caption(d.hits[0]),"Boya  %98")

    def test_occlusion_is_not_a_hole_or_a_clean_frame(self):
        logits=np.full((14,14,4),-6.)
        logits[1:4,2,0]=4
        logits[1:4,2,3]=5
        d=classify(None,logits,[.425,.5],(58,8,160,164))
        self.assertTrue(d.error)
        self.assertFalse(d.hits)
        self.assertFalse(d.scores)

    def test_same_region_is_ambiguous_but_distinct_marks_can_coexist(self):
        logits=np.full((14,14,4),-6.)
        logits[1:4,2,0]=3
        logits[1:4,2,1]=3
        self.assertTrue(classify(None,logits,[.425,.5],(58,8,160,164)).error)
        logits[1:4,2,0]=.1
        self.assertEqual(classify(None,logits,[.425,.5],(58,8,160,164)).flags,(False,True))
        logits[9:11,11,0]=4
        self.assertEqual(classify(None,logits,[.425,.5],(58,8,160,164)).flags,(True,True))
        logits[0,0,2]=np.nan
        with self.assertRaises(ValueError):
            classify(None,logits,[.425,.5],(58,8,160,164))

    def test_two_independent_presence_decisions(self):
        for hole,paint in [(True,False),(False,True),(False,False),(True,True)]:
            logits=np.full((14,14,2),-5.)
            if hole:
                logits[0,:2,0]=5
            if paint:
                logits[-1,-2:,1]=4
            result=Decision(None,*evidence(logits,[.425,.5],(58,8,160,164)))
            self.assertEqual(result.flags,(hole,paint))
            for hit in result.hits:
                self.assertIn("%",caption(hit))
                r=hit.region
                self.assertTrue(58<=r.left<r.right<=218 and 8<=r.top<r.bottom<=172)

    def test_invalid_results_are_not_clean(self):
        for logits in (np.full((14,14,2),np.nan),np.zeros((1,2))):
            with self.assertRaises(ValueError):
                evidence(logits,[.425,.5],(58,8,160,164))

    def test_preview_never_arms_or_runs_legacy_inspector(self):
        refs=Mock()
        refs.target.return_value="fabric"
        s=Station(refs,preview_only=True)
        for i in range(4):
            s.receive(np.zeros((180,320,3),np.uint8),time.monotonic(),i)
        self.assertFalse(s.snapshot()['ready'])
        self.assertRaises(ValueError,s.command,'start')
        refs.inspect.assert_not_called()
