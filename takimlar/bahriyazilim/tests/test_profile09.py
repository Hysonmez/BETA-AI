import unittest
from src.profile09 import monitor,Candidate,np,PROFILES
from src.demo09 import Replay
from src.evaluate09 import segment,ROOT,UNSEEN,measure

class Profiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.m=Candidate()
    def test_durations(self):
        for key,p in PROFILES.items():
            stream=[dict(t=i*.1,rms=i/100,g=np.zeros(3)) for i in range(50)]
            rows=list(monitor(stream,self.m,key))
            result=rows[-1]
            slot=rows[-2]['slot']
            self.assertEqual(result['state'],'outcome')
            self.assertAlmostEqual(result['t'],(20+slot+p.blocks)*.1)
            self.assertAlmostEqual(result['actual'],np.sqrt(np.mean((np.arange(21+slot,21+slot+p.blocks)/100)**2)))
            self.assertEqual(result['limit'],p.budget)
    def test_custom_budget(self):
        stream=[dict(t=i*.1,rms=.45,g=np.zeros(3)) for i in range(50)]
        a,b=[list(monitor(stream,self.m,'water',z))[-1] for z in (.1,1.)]
        self.assertTrue(a['above'])
        self.assertFalse(b['above'])
        self.assertEqual(a['actual'],b['actual'])
    def test_interrupt(self):
        stream=[dict(t=i*.1,rms=.1,g=np.zeros(3)) for i in range(40)]
        stream[20]=dict(t=2,fault='bad_time')
        self.assertEqual([r['state'] for r in monitor(stream,self.m)],['selected','reset'])
    def test_demo_causality(self):
        feed=Replay(self.m)
        expected=measure(self.m,'test',segment(ROOT/'test-seti',UNSEEN[0]))
        for i in range(760):
            r=feed.step()
            self.assertEqual(len(r['values']),min(10,max(0,r['step']-20)))
            if r['choice']:
                self.assertEqual(r['choice']['slot'],expected[r['index']]['slot'])
                self.assertAlmostEqual(r['choice']['upper'],expected[r['index']]['upper'])
            if r['step']==30:self.assertAlmostEqual(r['avg1'],np.mean([x['measured'] for x in expected[:r['done']]]))
    def test_long_task_accounting(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from src.live09 import run
        for key,p in PROFILES.items():
            data=[dict(t=i*.1,rms=10. if i>=22 else 0.,g=np.zeros(3)) for i in range(45)]
            with TemporaryDirectory() as folder,patch('src.live09.blocks',lambda x:x),patch('src.live09.rss',return_value=0),patch('src.live09.thermal',return_value={}):
                out=run(data,self.m,Path(folder)/'out',key)
                self.assertEqual(out['labels'],1)
                self.assertEqual(out['above_limit'],int(p.blocks>1))
