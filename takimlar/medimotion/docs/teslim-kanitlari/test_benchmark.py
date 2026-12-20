import contextlib
import io
import unittest
from pycocotools.coco import COCO
from benchmark import evaluate


class EmptyAnnotationsTest(unittest.TestCase):
    def test_empty_categories_and_negative_frame(self):
        gt = COCO()
        gt.dataset = {'images': [{'id': 1, 'width': 100, 'height': 100},
                                  {'id': 2, 'width': 100, 'height': 100}],
                      'categories': [{'id': i, 'name': n} for i, n in enumerate(('cukur', 'kasis', 'arac'))],
                      'annotations': [{'id': 1, 'image_id': 1, 'category_id': 0,
                                       'bbox': [10, 10, 20, 20], 'area': 400, 'iscrowd': 0}]}
        with contextlib.redirect_stdout(io.StringIO()):
            gt.createIndex()
        rows = [{'image_id': 1, 'category_id': 0, 'bbox': [10, 10, 20, 20], 'score': .9},
                {'image_id': 2, 'category_id': 1, 'bbox': [10, 10, 20, 20], 'score': .8}]
        result = evaluate(gt, rows)
        self.assertAlmostEqual(result['classes']['cukur']['AP50'], 1.0)
        self.assertEqual(result['classes']['cukur']['recall_at_0_30'], 1)
        self.assertIsNone(result['classes']['kasis']['AP50'])
        self.assertEqual(result['classes']['kasis']['fp_at_0_30'], 1)
        self.assertIsNone(result['classes']['arac']['AP50'])
        self.assertIsNone(result['road_mAP50'])


if __name__ == '__main__':
    unittest.main()
