"""Stand-alone deterministic checks, no hardware or network."""
import csv
import json
import unittest
from pathlib import Path

from bridge import project

D = Path(__file__).resolve().parent


class ViewerTests(unittest.TestCase):
    def test_reference(self):
        source = D.parent / 'docs/final21/known/requests.csv'
        with source.open() as f:
            records = {(row['key'], int(row['ix'])):row for row in csv.DictReader(f)}
        count = 0
        for item in json.loads((D/'trace.json').read_text())['tracks']:
            prior = item['key'].startswith('DMIAN-')
            if not prior:
                name, begin = item['key'].rsplit('-', 1)
            for req in item['requests']:
                count += 1
                start = req['start']
                key = (item['key'], start) if prior else (name, int(begin) + (start-19)*10)
                result = records[key]
                for method, pick, ok in (('threshold',req['base'],req['baseOK']),
                                         ('cautious',req['pick'] if req['yes'] else None,req['aiOK'])):
                    self.assertEqual(int(result[method+'_slot']), -1 if pick is None else pick-start)
                    self.assertEqual(int(result[method+'_result']), 0 if pick is None else (1 if ok else -1))
            for n,row in enumerate(item['rows']):
                if n:
                    self.assertGreater(row[0],item['rows'][n-1][0])
                self.assertGreaterEqual(row[4], 0)
                self.assertEqual(row[7] is None,n<19)
        self.assertEqual(count,193)

    def test_bridge_projection(self):
        item = dict(source='O1-21',t=0.,cpu=0.,rss=1.,temp=None)
        self.assertEqual(project(dict(item,private='ignore')),item)
        for key,value in [('cpu',101),('temp',float('nan')),('t',-1),('rss',True)]:
            with self.assertRaises(ValueError):
                project(dict(item,**{key:value}))
        self.assertIsNone(project({'source':'unknown'}))
        self.assertIsNone(project({'event':'reset'}))
        record = project({'event':'block','status':'selected','rms':0.,'t':1,'x':'private'})
        self.assertEqual(record,dict(source='ICM-20948',rms=0.,t=1))

    def test_source_observer(self):
        html = (D/'STABIL-FINAL.html').read_text()
        self.assertIn('<html lang="tr">', html)
        self.assertNotIn('<script src=', html)
        self.assertNotIn('@@SCRIPT@@', html)
        self.assertIn('Kayıtlı IMU', html)
        self.assertIn('3B simülasyon',html)


if __name__ == '__main__':
    unittest.main()
