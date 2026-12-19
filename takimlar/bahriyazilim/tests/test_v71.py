"""V7.1 karşı testleri. Hepsi V7.0 kodunda başarısız, V7.1'de geçer."""
from pathlib import Path
import sys
import unittest
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'training')]
import ida
from ida import Climate, Live, Scenario, assess, climate_input
from aqua import Detector
from iklim7.uyarlama import Secici


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Detector('cpu')

    def test_fan_hysteresis_survives_sensor_error(self):
        vals=iter([43.,43.,41.,'hata',41.,41.])
        def read():
            v=next(vals)
            if v=='hata':
                raise OSError('okuma')
            return (v,30.)
        m=Live(read)
        fans=[]
        for k in range(6):
            m.step(10.+k)
            v=m.get(10.+k)
            fans.append(None if v is None else v['fan'])
        self.assertEqual(fans,[True,True,True,None,True,True])

    def test_frozen_camera_is_not_normal(self):
        orig=ida.pixels
        cache={}
        def frozen(case,t):
            if 10<=t<20:
                return cache.setdefault('f',orig(case,10.))
            return orig(case,t)
        ida.pixels=frozen
        try:
            s=Scenario('baskin','sim')
            rows=[s.tick(self.model) for _ in range(100)]
        finally:
            ida.pixels=orig
        late=[r for r in rows if 12.2<=r['t']<20]
        self.assertTrue(late)
        for r in late:
            self.assertIsNone(r['water']['cm'])
            self.assertNotEqual(r['risk']['title'],'Olağan seyir')

    def test_no_false_warming_in_flat_simulation(self):
        a=Climate()
        flags=[a.add(climate_input('seyir',s),'sim')['rising'] for s in range(180)]
        self.assertEqual(sum(flags),0)

    def test_real_heating_is_flagged(self):
        a=Climate()
        flags=[a.add(climate_input('sicak',s),'sim')['rising'] for s in range(30)]
        first=flags.index(True)
        self.assertLessEqual(first,10)

    def test_o1_adaptive_beats_v7_temperature(self):
        from iklim_tekrar import board
        m=Climate()
        rows=[m.add(x,'archive') for x in board()]
        self.assertLess(rows[-1]['mae_adaptive'][0],rows[-1]['mae'][0]*.9)

    def test_separate_sources_are_not_one_event(self):
        w={'cm':13.,'state':'limit'}
        air={'temp':43.,'rh':30.,'rising':False,'damp':False}
        self.assertEqual(assess(w,air,('yapay','canli'))['title'],'Ayrı kaynaklarda risk')
        self.assertEqual(assess(w,air,('canli','canli'))['title'],'Çoklu risk')
        self.assertEqual(assess(w,air,('yapay','canli'))['severity'],2)

    def test_pump_holds_then_suspends(self):
        from pompa_deney import HoldPump
        p=HoldPump()
        p.update(dict(t=0.,cm=12.5,state='limit'),12)
        states=[p.update(dict(t=.2*k,cm=None,state='unseen'),12)['durum'] for k in range(1,60)]
        self.assertEqual(states[0],'çalışıyor')
        self.assertEqual(states[int(10/.2)-1],'çalışıyor')
        self.assertEqual(states[-1],'askıda')


    def test_deadline_no_lookahead(self):
        choose=Secici(('a','b'),'a')
        for i in range(39):
            choose.ekle((1.,0.), {'a':(0.,0.),'b':(1.,1.)})
            self.assertEqual(choose.secim,['a','a'])
        self.assertEqual(choose.ekle((1.,0.), {'a':(0.,0.),'b':(1.,1.)}), (1.,0.))

    def test_no_second_alarm_from_old_slope(self):
        m=Climate()
        rows=[m.add(climate_input('sicak',i),'sim') for i in range(300)]
        self.assertEqual(sum(r['warning'] for r in rows),1)
        self.assertTrue(rows[7]['warning'])

    def test_missing_and_critical(self):
        r=assess({'cm':None},{'temp':43.,'rh':85.,'damp':True,'rising':False},('yapay','canli'))
        self.assertEqual(r['missing'],['Su okunamıyor'])
        self.assertEqual(r['severity'],2)
        self.assertNotEqual(r['title'],'Ayrı kaynaklarda risk')

    def test_freeze_exact_and_recover(self):
        scene=Scenario('donma','sim')
        rows=[scene.tick(self.model) for _ in range(105)]
        self.assertTrue(rows[59]['input'])
        for row in rows[60:100]:
            self.assertFalse(row['input'])
            self.assertEqual(row['water']['state'],'unseen')
            self.assertEqual(row['pump']['durum'],'askıda')
        self.assertIsNotNone(rows[-1]['water']['cm'])

    def test_stale_fan_expires(self):
        seq=iter([(43.,35.),(41.,35.)])
        live=Live(lambda:next(seq))
        live.step(2)
        live.step(22)
        self.assertFalse(live.get(22)['fan'])
        self.assertIsNone(live.get(22)['pred_adaptive'])


if __name__=='__main__':
    unittest.main()
