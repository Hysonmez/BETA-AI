"""Verify raw gyro alignment locally, without access to original source archives."""
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from training import raw19
from training.replay18 import cases


def synthetic():
    gyro = np.random.default_rng(2019).normal(size=(310,3))
    blocks = gyro.reshape(31,10,3)
    g = blocks[:29].mean(1)[None]
    y = np.sqrt((blocks[21:]**2).sum(-1).mean(-1))[None]
    clock = np.arange(310,dtype='d')/100
    clock[240:] += .002
    # The earlier legacy benchmark starts the timer at index 199.
    delay = clock[None,199:290:10]-clock[199]
    return clock,gyro,'legacy','sample',np.array([19]),g,y,delay


class ClipRules(unittest.TestCase):
    def test_absolute_time_removed_and_lead_preserved(self):
        args = synthetic()
        clock,gyro = args[:2]
        (x,ns,start,ix),_,audit = raw19._clip(*args)
        np.testing.assert_array_equal(ix,[19])
        np.testing.assert_array_equal(x[0],gyro[120:280].astype('f'))
        self.assertEqual(ns[0,0],0)
        for j in range(9):
            # A full decision sees 80 preceding readings. Preparation is 10.
            target = 210+10*j
            np.testing.assert_array_equal(x[0,j*10:j*10+80],
                                          gyro[target-90:target-10].astype('f'))
            self.assertEqual(start[0,j],round(1e9*(clock[target]-clock[120])))
            self.assertEqual(audit[0,j],round(1e9*(clock[target+9]-clock[219])))
        self.assertNotEqual(audit[0,3],round(args[-1][0,3]*1e9))
        shifted = (clock+1_000,)+args[1:]
        values,_,new_audit = raw19._clip(*shifted)
        for a,b in zip((x,ns,start,ix,audit),(*values,new_audit)):
            np.testing.assert_array_equal(a,b)

    def test_misalignment_is_rejected_before_export(self):
        for field in (0,1,4,5,6,7):
            args = synthetic()
            if field==0:
                args[0][174] = args[0][173]
            elif field==4:
                args[4][0] -= 1
            else:
                args[field].flat[-1] += .1
            with self.subTest(field=field),self.assertRaises((ValueError,AssertionError)):
                raw19._clip(*args)

    def test_malformed_history_and_target_clock(self):
        for field in range(4):
            values,_,_ = raw19._clip(*synthetic())
            if field==0:
                values[0][0,0,0] = np.inf
            elif field==1:
                values[1][0,31] = values[1][0,30]
            elif field==2:
                values[2][0,0] += 1
            else:
                values[3][0] = -1
            with self.subTest(field=field),self.assertRaises(ValueError):
                raw19._validate(values,1)

    def test_checksum_failure_and_unknown_source(self):
        self.assertIsNone(raw19.load('unknown','04'))
        self.assertIsNone(raw19.load('fresh','04'))
        with patch.object(Path,'read_bytes',return_value=b'corrupt'):
            with self.assertRaisesRegex(ValueError,'checksum'):
                raw19.load('legacy','04')


class ArchivedClips(unittest.TestCase):
    def test_all_replay_keys_and_accessible_overlap(self):
        expected = {'legacy':3286,'fresh':859,'canoe17':561}
        manifest = json.loads((raw19.DATA/'manifest.json').read_text())
        keys = set()
        for group,n in expected.items():
            total = 0
            for key,ix,g,y,_ in cases(group):
                with self.subTest(group=group,key=key):
                    x,ns,start,labels = raw19.load(group,key)
                    np.testing.assert_array_equal(labels,ix)
                    self.assertEqual(x.shape,(len(ix),160,3))
                    self.assertEqual(x.dtype,np.float32)
                    self.assertEqual(ns.dtype,np.int64)
                    self.assertEqual(start.shape,(len(ix),9))
                    self.assertTrue((start>ns[:,79::10]).all())
                    blocks = x.astype('d').reshape(-1,16,10,3)
                    np.testing.assert_allclose(blocks.mean(2),g[:,12:28],rtol=1e-6,atol=2e-6)
                    rms = np.sqrt((blocks[:,9:]**2).sum(-1).mean(-1))
                    np.testing.assert_allclose(rms,y[:,:7],rtol=1e-6,atol=2e-6)
                    total += len(ix)
                    keys.add((group,key))
            self.assertEqual(total,n)
        self.assertEqual(keys,{(m['group'],m['key']) for m in manifest})
        self.assertEqual(len(keys),len(manifest))
        for row in manifest:
            self.assertLessEqual(row['max_g_error'],2e-6)
            self.assertLessEqual(row['max_y_error'],2e-6)
            self.assertLessEqual(row['max_dt_error_s'],2e-9)
            expected_license = 'CC BY-NC 4.0' if row['key'] in raw19.POHANG else 'CC BY 4.0'
            self.assertEqual(row['license'],expected_license)

    def test_separate_end_delay_audit(self):
        path = raw19.DOC/'target-end.npz'
        info = json.loads((raw19.DOC/'audit.json').read_text())
        manifest = raw19.DATA/'manifest.json'
        self.assertEqual(sha256(path.read_bytes()).hexdigest(),info['target_end_sha256'])
        self.assertEqual(sha256(manifest.read_bytes()).hexdigest(),info['manifest_sha256'])
        with np.load(path,allow_pickle=False) as z:
            self.assertEqual(set(z.files),{r['label'] for r in info['entries']})
            self.assertEqual(len(z.files),20)
            for row in info['entries']:
                a = z[row['label']]
                self.assertEqual(a.shape,(row['n'],9))
                self.assertEqual(a.dtype,np.int64)
                self.assertTrue((a[:,0]==0).all())
                self.assertTrue((np.diff(a)>0).all())
                self.assertLessEqual(a.max(),900_000_000)
                if not row['label'].startswith('legacy.'):
                    self.assertEqual(row['max_abs_change_ns'],0)


if __name__=='__main__':
    unittest.main()
