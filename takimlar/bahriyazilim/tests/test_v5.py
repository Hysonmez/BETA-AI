"""V5 invariants. No downloaded recordings required."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'training'))
from algila import CNN
from referans import ReferenceError
from saha_v5 import load_stream, replay
from yuzey import Surface, DryView, SurfaceTracker


def frame(row=None):
    img=np.full((192,160,3),150,np.uint8)
    img[15:20]=85
    if row is not None:
        img[row:row+4]=204
    return img


def calibrated():
    ref=Surface()
    for i in range(10):
        ref.add(frame(),i/5)
    return ref


class V5(unittest.TestCase):
    def setUp(self):
        self.model=CNN('cpu')

    def test_restart_window(self):
        ref=Surface()
        ref.add(frame()*0,0.)
        for i in range(1,11):
            ref.add(frame(),i/5)
        self.assertTrue(ref.ready)
        with self.assertRaises(ReferenceError):
            ref.add(frame(),2.2)

    def test_exposure_timeout(self):
        ref=Surface()
        for i in range(25):
            ref.add(frame()*0,i/5)
        with self.assertRaises(ReferenceError):
            ref.add(frame(),5.)

    def test_time_gap(self):
        with self.assertRaises(ReferenceError):
            calibrated().measure(self.model,frame(),15,5)
        self.assertEqual(self.model.calls,0)

    def test_align_dry_landmarks(self):
        img=frame()
        img[38:]=np.random.default_rng(123).integers(60,210,(154,160,1),dtype=np.uint8)
        view=DryView(img)
        out,_=view.align(np.roll(img,(-2,2),axis=(0,1)))
        self.assertEqual((view.dx,view.dy),(2,-2))
        np.testing.assert_array_equal(out[3:-3,3:-3],img[3:-3,3:-3])

    def test_brightness_and_single_flash(self):
        ref=calibrated()
        for i in range(25):
            rgb=frame(130 if i==12 else None)+np.uint8(i%13)
            v,*_=ref.measure(self.model,rgb,15,2+i/5)
            self.assertIsNone(v)
        self.assertEqual(self.model.calls,25)

    def test_high_line_cannot_start(self):
        ref=calibrated()
        for i in range(8):
            self.assertIsNone(ref.measure(self.model,frame(36),15,2+i/5)[0])

    def test_lost_track(self):
        tr=SurfaceTracker(12)
        self.assertEqual(tr.update(0,13)['state'],'limit')
        self.assertEqual(tr.update(1.,None)['state'],'unseen')
        self.assertEqual(tr.update(1.8,3)['state'],'wait')
        self.assertFalse(tr.latch)

    def test_no_future_oracle(self):
        # A rising artificial optical edge is a tracking test, not evidence of water.
        seq=[frame()]*10+[frame(160-i//2) for i in range(270)]
        def trace(n):
            rows,_=replay(self.model,(seq[:n],np.arange(n)/5,15,12))
            return [(r['cm'],r['state'],r['eta']) for r in rows]
        prefix,full=trace(190),trace(len(seq))
        self.assertEqual(prefix,full[:len(prefix)])
        self.assertIn('near',[x[1] for x in full])
        self.assertEqual(full[-1][1],'limit')

    def test_invalid_clock(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'clip.npz'
            np.savez(p,t=np.zeros(12),rgb=np.stack([frame()]*12),span=15,limit=12)
            with self.assertRaises(ValueError):
                load_stream(p)
