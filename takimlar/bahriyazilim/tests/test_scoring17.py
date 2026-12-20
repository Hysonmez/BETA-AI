import unittest
import numpy as np
from training.replay16 import describe
from training.replay17 import OLD,NEW,cases
from training.eval14 import check

class Requests(unittest.TestCase):
    def test_data(self):
        counts={}
        for group in OLD+NEW:
            counts[group]=0
            for _,ix,x,y,t in cases(group):
                check(ix,x,y,t)
                counts[group]+=len(x)
        self.assertEqual(sum(counts.values()),11390)
        self.assertEqual([counts[k] for k in ('prior','holdout','canoe17','seafar')],[173,1032,561,2852])
    def test_abstentions_late_and_motion(self):
        a=np.array([[19,0,1,1.,1.5,2.,1.5,.9,1,5],
                    [69,1,0,2.,2.,1.,1.,.1,1,4],
                    [119,9,1,1.,1.,2.,1.,.91,0,3],
                    [169,5,1,1.,1.,2.,1.501,.5,1,3]])
        d=describe(a)
        self.assertEqual([d[k] for k in ('yes','wrong','late','correct')],[3,1,1,1])
