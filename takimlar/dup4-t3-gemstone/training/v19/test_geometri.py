import unittest,numpy as np
from unittest.mock import patch
from aday import edge_shafts,cv
class EdgeTests(unittest.TestCase):
 def run_pair(self,left,right):
  def box(coords):return dict(name='shaft',confidence=.9,bbox=coords)
  with patch('aday._single',side_effect=[[box(left)],[box(right)]]) as model:
   return edge_shafts(None,np.zeros((600,1000,3),np.uint8))
 def test_top(self):
  ds=self.run_pair([420,800,600,880],[190,100,360,180])
  self.assertEqual(ds[0]['bbox'],[800,0,900,360])
  self.assertEqual(ds[0]['center'],[850,180])
 def test_bottom(self):
  self.assertEqual(self.run_pair([0,200,160,280],[250,730,435,800])[0]['bbox'],[200,250,280,600])
 def test_disjoint(self):
  self.assertFalse(self.run_pair([420,800,600,880],[190,580,360,650]))
 def test_gap(self):
  self.assertFalse(self.run_pair([420,800,600,880],[360,100,550,180]))
 def test_short(self):
  self.assertFalse(self.run_pair([460,800,600,880],[0,110,120,190]))
 def test_not_edge(self):
  self.assertFalse(self.run_pair([320,800,490,880],[290,100,480,180]))
if __name__=='__main__':unittest.main()
