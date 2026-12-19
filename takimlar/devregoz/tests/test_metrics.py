import unittest

import numpy as np

from devregoz import metrics

NC = 6


def det(x1, y1, x2, y2, s, c):
    return [x1, y1, x2, y2, s, c]


class ApTest(unittest.TestCase):
    def case_9_of_10(self):
        gts = [np.array([[0, 20 * i, 0, 20 * i + 10, 10]], float) for i in range(10)]
        preds = [np.array([det(20 * i, 0, 20 * i + 10, 10, 0.9 - 0.01 * i, 0)]) for i in range(9)]
        preds.append(np.zeros((0, 6)))
        return preds, gts

    def test_float64_fixes_recall_point(self):
        """9 of 10 found must give 0.900990099 (pycocotools), not 0.891089."""
        preds, gts = self.case_9_of_10()
        ap = metrics.per_class_ap(preds, gts, NC)
        self.assertAlmostEqual(ap[0], 91 / 101, places=9)
        self.assertIsNone(ap[1])

    def test_one_of_25(self):
        gts = [np.array([[0, 20 * i, 0, 20 * i + 10, 10]], float) for i in range(25)]
        preds = [np.array([det(0, 0, 10, 10, 0.9, 0)])] + [np.zeros((0, 6))] * 24
        self.assertAlmostEqual(metrics.per_class_ap(preds, gts, NC)[0], 5 / 101, places=9)

    def test_matching_rules(self):
        g = [np.array([[0, 0, 0, 10, 10]], float)]
        dup = [np.array([det(0, 0, 10, 10, 0.9, 0), det(0, 0, 10, 10, 0.8, 0)])]
        self.assertAlmostEqual(metrics.per_class_ap(dup, g, NC)[0], 1.0)
        wrong = [np.array([det(0, 0, 10, 10, 0.9, 1)])]
        self.assertEqual(metrics.per_class_ap(wrong, g, NC)[0], 0.0)
        half = [np.array([det(0, 0, 10, 5, 0.9, 0)])]  # IoU exactly 0.5
        self.assertAlmostEqual(metrics.per_class_ap(half, g, NC)[0], 1.0)

    def test_matches_pycocotools(self):
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError:
            self.skipTest("pycocotools not installed (required in check full)")
        rng = np.random.default_rng(1)
        preds, gts = [], []
        for _ in range(12):
            n = int(rng.integers(0, 5))
            g = np.column_stack([rng.integers(0, 3, n), rng.uniform(0, 300, (n, 2))]) if n else np.zeros((0, 3))
            g = np.column_stack([g, g[:, 1:3] + rng.uniform(20, 80, (n, 2))]) if n else np.zeros((0, 5))
            p = []
            for row in g:
                if rng.random() < 0.8:
                    jit = rng.uniform(-8, 8, 4)
                    p.append(list(row[1:5] + jit) + [round(float(rng.uniform(0.05, 1)), 3), row[0]])
            for _ in range(int(rng.integers(0, 3))):
                x, y = rng.uniform(0, 300, 2)
                p.append([x, y, x + 30, y + 30, round(float(rng.uniform(0.05, 1)), 3), int(rng.integers(0, 3))])
            preds.append(np.asarray(p, float).reshape(-1, 6))
            gts.append(g.astype(float))
        images = [{"id": i + 1, "width": 720, "height": 720} for i in range(len(gts))]
        anns, k = [], 1
        for i, g in enumerate(gts):
            for c, x1, y1, x2, y2 in g:
                anns.append({"id": k, "image_id": i + 1, "category_id": int(c) + 1, "iscrowd": 0,
                             "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1)})
                k += 1
        coco = COCO()
        coco.dataset = {"info": {}, "images": images, "annotations": anns,
                        "categories": [{"id": c + 1, "name": str(c)} for c in range(NC)]}
        coco.createIndex()
        res = [{"image_id": i + 1, "category_id": int(r[5]) + 1, "bbox": [r[0], r[1], r[2] - r[0], r[3] - r[1]],
                "score": float(r[4])} for i, p in enumerate(preds) for r in p]
        ev = COCOeval(coco, coco.loadRes(res), "bbox")
        ev.params.iouThrs = np.array([0.5])
        ev.params.maxDets = [200]
        ev.params.areaRng = [[0, 1e10]]
        ev.params.areaRngLbl = ["all"]
        ev.evaluate()
        ev.accumulate()
        ours = metrics.per_class_ap(preds, gts, NC)
        for c in range(NC):
            ref = ev.eval["precision"][0, :, c, 0, 0]
            if ours[c] is None:
                self.assertTrue((ref == -1).all())
            else:
                self.assertLess(abs(ours[c] - float(ref.mean())), 1e-3, f"class {c}")


class CountTest(unittest.TestCase):
    def test_counts_and_ratios(self):
        gts = [np.array([[0, 0, 0, 10, 10], [1, 20, 20, 30, 30]], float), np.zeros((0, 5))]
        preds = [np.array([det(0, 0, 10, 10, 0.9, 0), det(20, 20, 30, 30, 0.9, 1)]),
                 np.array([det(0, 0, 10, 10, 0.95, 2)])]
        m = metrics.count_metrics(preds, gts, NC, 0.4)
        self.assertEqual(m["sayim_tam_dogruluk"], 0.5)
        self.assertEqual(m["sayim_tam_dogruluk_kartli"], 1.0)
        self.assertEqual(m["negatif_fp_goruntu_basi"], 1.0)
        self.assertAlmostEqual(m["sayim_mae"], 1 / 12)

    def test_prf_and_empty(self):
        gts = [np.array([[0, 0, 0, 10, 10]], float)]
        preds = [np.array([det(0, 0, 10, 10, 0.9, 0), det(50, 50, 60, 60, 0.9, 0)])]
        r = metrics.prf(preds, gts, NC, 0.4)
        self.assertEqual((r["precision"], r["recall"]), (0.5, 1.0))
        self.assertAlmostEqual(r["f1"], 2 / 3)
        self.assertIsNone(metrics.prf([np.zeros((0, 6))], [np.zeros((0, 5))], NC, 0.4)["precision"])
        self.assertIsNone(metrics.percentile([], 95))


if __name__ == "__main__":
    unittest.main()
