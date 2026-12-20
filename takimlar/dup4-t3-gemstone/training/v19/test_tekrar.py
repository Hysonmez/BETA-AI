from unittest import TestCase,main
from unittest.mock import patch
from aday import Pilot,cv
import numpy as np

def box(x,score=.8):
 return dict(name='bearing',bbox=x,confidence=score)
class Tekrar(TestCase):
 def assess(self,cw,cc,alt):
  p=Pilot.__new__(Pilot)
  p.a,p.b=object(),object()
  p.retry=True;p.new=True;p.edge=True
  with patch('aday.base',return_value=[]),patch('aday._single',side_effect=[[],[box([20,80,80,120],.29)],cw,cc,alt]):
   return p.run(np.zeros((200,100,3),np.uint8))
 def test_cw(self):
  d=self.assess([],[box([80,20,120,80])],[box([80,20,120,80])])
  self.assertEqual(d['accepted'][0]['method'],'rotation_retry')
  self.assertFalse(d['review'])
 def test_cc(self):
  d=self.assess([box([80,20,120,80])],[],[box([80,20,120,80])])
  self.assertEqual(d['accepted'][0]['bbox'],[20,80,80,120])
 def test_weak(self):
  d=self.assess([],[box([80,20,120,80],.65)],[box([80,20,120,80])])
  self.assertFalse(d['accepted']);self.assertTrue(d['review'])
 def test_mismatch(self):
  d=self.assess([],[box([80,20,120,80])],[box([10,10,40,30])])
  self.assertFalse(d['accepted']);self.assertTrue(d['review'])
 def test_no_support(self):
  d=self.assess([],[],[])
  self.assertFalse(d['accepted']);self.assertTrue(d['review'])
if __name__=='__main__':main()
