import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from dogrula import compare


class Comparison(unittest.TestCase):
    def test_missing(self):
        rows=[dict(zaman_sn=i,kaynak='file',seviye_cm=v) for i,v in enumerate([3,'',7])]
        refs=[dict(zaman_sn=i,cetvel_cm=v) for i,v in enumerate([3,5,6,8])]
        self.assertEqual(compare(rows,refs),dict(referans=4,eslesen=2,eksik=2,mae_cm=.5,en_buyuk_hata_cm=1.0))

    def test_excludes_sample(self):
        with self.assertRaises(ValueError):
            compare([dict(zaman_sn=0,kaynak='sample',seviye_cm=2)],[])
