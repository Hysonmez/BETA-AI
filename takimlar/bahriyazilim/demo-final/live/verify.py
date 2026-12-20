"""Mock protocol tests only. No receiver, live hardware or recording."""
import unittest
from bridge import project


class SchemaTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(event='block', t=2.14, i=32, epoch=1, mild=1, rough=2,
                        status='selected', rms=.2, mu=.12, upper=.26, slot=1,
                        approved=True, delivered=True, total_ms=100., last_sample_ms=2.)

    def test_filter(self):
        r = project(dict(self.row, private='remove'))
        self.assertEqual((r['i'],r['mild'],r['mu']), (32,1,.12))
        self.assertNotIn('private', r)
        self.assertIsNone(project(dict(event='other')))

    def test_invalid(self):
        for key,value in [('mild',49),('upper',.1),('approved',0),('slot',9),
                          ('upper',1.51),('rms',-1),('t',float('nan')),('i',False)]:
            with self.assertRaises(ValueError):
                project(dict(self.row, **{key:value}))

    def test_evidence(self):
        row = dict(self.row, status='idle', i=34, t=2.34)
        row['evidence'] = dict(request=31,approved=True,passed=True,observed=.2,target_delay_ms=100.)
        self.assertTrue(project(row)['evidence']['passed'])
        for key,value in [('observed',.3), ('target_delay_ms',901.), ('passed',False)]:
            with self.assertRaises(ValueError):
                project(dict(row,evidence=dict(row['evidence'],**{key:value})))

    def test_pulse(self):
        pulse = dict(source='O1-21',cpu=20.,t=7.,rss=23.,temp=None)
        self.assertIsNone(project(pulse)['temp'])
        with self.assertRaises(ValueError):
            project(dict(pulse, cpu=101.))


if __name__ == '__main__':
    unittest.main()
