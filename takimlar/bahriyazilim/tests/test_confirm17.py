import csv
import json
import unittest
import numpy as np

from src.confirm17 import BUDGET_NS, DATA, DOC, Estimate, Predictor, inputs, release
from training.confirm17 import audit, choose, load

class Fake:
    def __init__(self, seq):
        self.seq=iter(seq)
        self.seen=[]
    def infer(self,x,gap):
        self.seen.append((int(x[0,0]),int(x[-1,0]),gap))
        return next(self.seq)

GOOD=Estimate(.9,1.5,.90)
SLOT=Estimate(1.3,1.8,.50)
NO=Estimate(1.8,2.1,.3)

class TestConfirm(unittest.TestCase):
    def setUp(self):
        self.x=np.arange(168)[:,None]*np.ones((1,6))
        self.t=np.arange(168,dtype='int64')*10_000_000
        self.begin=np.arange(90,190,10,dtype='int64')*10_000_000
        self.delay=.1*np.arange(10)
        self.y=np.ones(10)

    def test_control(self):
        model=Fake([SLOT,GOOD])
        j,p,z,e=choose(model,self.x,False)
        self.assertEqual(j,1)
        self.assertEqual(model.seen,[(0,79,10),(10,89,10)])

    def test_confirmation_is_later_but_pre_target(self):
        model=Fake([NO,SLOT,GOOD])
        result=choose(model,self.x,True)
        self.assertEqual(result[0],1)
        self.assertEqual(model.seen,[(0,79,10),(10,89,10),(18,97,2)])
        row=audit(result,True,self.t,self.begin,self.y,self.delay)
        self.assertEqual(row['lead_ms'],30)
        self.assertEqual(row['slot'],1)
        self.assertTrue(row['passed'])

    def test_abort_no_retry(self):
        model=Fake([SLOT,NO,GOOD,GOOD])
        result=choose(model,self.x,True)
        self.assertEqual(result[0],0)
        self.assertEqual(len(model.seen),2)
        row=audit(result,True,self.t,self.begin,self.y,self.delay)
        self.assertFalse(row['offered'] or row['passed'])

    def test_last_slot_preserves_gap(self):
        model=Fake([NO]*8+[SLOT,GOOD])
        j,p,z,e=choose(model,self.x,True)
        self.assertEqual(j,8)
        self.assertEqual(model.seen[-1],(88,167,2))
        self.assertEqual(170-model.seen[-1][1]-1,2)

    def test_no_target_access(self):
        model=Fake([NO]*9)
        selection=choose(model,self.x,True)
        self.assertEqual(selection[0],-1)
        self.assertEqual(len(model.seen),9)
        self.assertFalse(audit(selection,True,None,None,None,None)['passed'])

    def test_missing_deadline(self):
        self.assertEqual(release(GOOD,0,2000,None),'unscheduled')
        self.assertEqual(release(GOOD,100,99,BUDGET_NS+100),'invalid_clock')
        self.assertEqual(release(GOOD,0,50,BUDGET_NS-1),'insufficient_lead')
        self.assertEqual(release(GOOD,0,80,80),'expired')
        self.assertEqual(release(GOOD,0,BUDGET_NS,2*BUDGET_NS),'expired')
        self.assertEqual(release(GOOD,0,50,BUDGET_NS),'within_budget')

    def test_dropped_decision_still_scored(self):
        selection=(0,SLOT,GOOD,[1,100])
        self.begin[0]=self.t[87]+9000
        self.y[0]=2.
        row=audit(selection,True,self.t,self.begin,self.y,self.delay)
        self.assertEqual(row['state'],'insufficient_lead')
        self.assertEqual((row['offered'],row['error'],row['passed']),(1,1,0))

    def test_other_steps_can_expire(self):
        r=(1,SLOT,GOOD,[1,BUDGET_NS,1])
        self.assertEqual(audit(r,True,self.t,self.begin,self.y,self.delay)['state'],'proposal_expired')
        r=(1,SLOT,GOOD,[BUDGET_NS,1,1])
        self.assertEqual(audit(r,True,self.t,self.begin,self.y,self.delay)['state'],'opportunity_expired')
        self.delay[1]=.901
        self.assertEqual(audit(r,True,self.t,self.begin,self.y,self.delay)['state'],'late_target')

    def test_bad_shape_invalid_motion(self):
        for v in (np.zeros((1,80,3)),np.zeros((80,6)),np.full((1,80,6),np.inf),
                  np.full((1,80,6),np.nan),np.full((1,80,6),3000.)):
            with self.assertRaises(ValueError):inputs(v)

    def test_gravity_offset(self):
        h=np.random.default_rng(55).normal(size=(10,80,6))
        x,s=inputs(h)
        h[:,:,3:]+=np.array([0.,-.7,9.806])
        q,a=inputs(h)
        np.testing.assert_allclose(x,q,atol=1.e-6)
        np.testing.assert_array_equal(s,a)

    def test_replay_fixed_prefix(self):
        rec=json.loads((DATA/'manifest.json').read_text())
        app=Predictor()
        with (DOC/'local/decisions.csv').open() as f:
            expected={(r['key'],int(r['origin']),r['method']):r for r in csv.DictReader(f)}
        self.assertEqual(len(expected),(173+182+1032)*2)
        for item in rec:
            h,ns,start,y,dt,ix=load(item)
            for n in [0,len(ix)-1]:
                for method in ['early10','confirm2']:
                    selection=choose(app,h[n],method=='confirm2')
                    out=audit(selection,method=='confirm2',ns[n],start[n],y[n],dt[n])
                    r=expected[(item['key'],int(ix[n]),method)]
                    for k in ('slot','provisional','offered','error','correct'):
                        self.assertEqual(int(r[k]),out[k])
                    if out['slot']>=0:
                        end=80+10*out['slot']+(8 if method=='confirm2' else 0)
                        amended=h[n].copy()
                        amended[end:]=np.nan
                        changed=choose(app,amended,method=='confirm2')
                        self.assertEqual(selection[:3],changed[:3])

if __name__=='__main__':unittest.main()
