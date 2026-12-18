import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from saha import CNN, load, predict, metrics
from serit import refine_band
from referans import ReferenceError


class Field(unittest.TestCase):
    def test_stationary_rim_and_local_shadow(self):
        ref = np.full((192, 10), 130.)
        ref[70:83] = 190.
        self.assertEqual(refine_band(ref, ref, 82.), 82.)
        current = ref.copy()
        current[77:83, :5] -= 24
        self.assertEqual(refine_band(ref, current, 82.), 82.)
        current[77:83] = 166
        self.assertEqual(refine_band(ref, current, 82.), 77.)
        self.assertEqual(refine_band(ref, current, 8.), 8.)

    def test_missing_and_bad_labels(self):
        rows = [dict(t=t, cm=v, durum='unseen', duzeltme_px=0.)
                for t, v in ((1, 4.), (2, None), (6, 5.))]
        labels = dict(cm=[[1, 4.], [2, 3.]], esik_araligi_sn=[4, 5],
                      duraklama_sn=[1, 2], kuru_son_sn=.5)
        out = metrics(rows, labels, 15)
        self.assertEqual((out['isabet_05cm'], out['etiket']), (1, 2))
        self.assertIsNone(out['on_uyari_avansi_sn'])
        for bad in ([[1, 3], [1, 4]], [[3, 4]], [[1, 32]]):
            with self.assertRaises(ValueError):
                metrics(rows, dict(labels, cm=bad), 15)

    def test_public_clip(self):
        folder = ROOT/'test-seti'/'gercek'
        clip = load(folder/'a3k.npz')
        images, t, span, limit = clip
        self.assertEqual(len(images), 359)
        np.testing.assert_equal(t[:10], np.arange(10)/10)
        np.testing.assert_equal(t[10:], np.arange(5,354)/5)
        model = CNN('cpu')
        rows = predict(clip, model, 'v57')
        self.assertEqual((len(rows), model.calls), (349, 349))
        labels = json.loads((folder/'cetvel.json').read_text())
        out = metrics(rows, labels, span)
        self.assertEqual(out['duraklamada_uyari'], 0)
        self.assertGreaterEqual(out['isabet_05cm'], 40)
        self.assertLess(out['ilk_on_uyari_sn'], labels['esik_araligi_sn'][0])
        # Prefix invariance. The future cannot change predictions.
        self.assertEqual(predict((images[:80], t[:80], span, limit), model, 'v57'), rows[:70])
        keep = np.r_[0:10:2,10:len(t)]
        with self.assertRaises(ReferenceError):
            predict((images[keep], t[keep], span, limit), model, 'v57')
