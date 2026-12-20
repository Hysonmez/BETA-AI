from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "training"))

from evaluate_inspection import evaluate
from inspection_demo import fixtures, scene
from youthx.inspection import box_iou, locate_defects
from youthx.references import Photo, ReferenceModel, load_photos, region_bounds, save_photo


class ReferenceTests(unittest.TestCase):
    def test_target_gate_abstains_until_both_surfaces_have_references(self):
        photos = list(fixtures(100, 3))
        fabric, _ = scene(1504)
        background, _ = scene(1505, fabric=False)
        with_only_fabric = ReferenceModel(photo for photo in photos if photo.label == "fabric")
        self.assertEqual(with_only_fabric.target(fabric), "setup")
        model = ReferenceModel(photos)
        self.assertEqual(model.target(fabric), "fabric")
        self.assertEqual(model.target(background), "foreign")
        self.assertEqual(model.target(np.full_like(fabric, (10, 30, 240))), "unknown")

    def test_oil_label_requires_references_and_matches_held_out_oil_fixture(self):
        pixels, _ = scene(1510, mark="oil")
        regions, _ = locate_defects(pixels)
        region = max(regions, key=lambda value: value.contrast)
        self.assertFalse(ReferenceModel().describe(pixels, region).matched)
        defect = ReferenceModel(fixtures(100, 4)).describe(pixels, region)
        self.assertEqual(defect.kind, "oil")
        self.assertTrue(defect.matched)

    def test_marked_fabric_extends_target_coverage_without_replacing_clean_examples(self):
        learning = list(fixtures(100, 3))
        fabric, _ = scene(1881)
        altered = np.clip(fabric + np.array([0, 75, 0]), 0, 255).astype(np.uint8)
        approved = Photo(altered, "oil", "different-light", (110, 63, 139, 92))
        model = ReferenceModel(learning)

        self.assertEqual(model.target(altered), "unknown")
        updated = model.learned(approved)
        self.assertEqual(updated.target(altered), "fabric")
        self.assertEqual(updated.count("fabric"), model.count("fabric"))

    def test_learned_oil_references_recover_a_faint_stain(self):
        yy, xx = np.indices((180, 320))
        photos = []
        for index, (x, y) in enumerate(((110, 80), (132, 91), (160, 95), (180, 83))):
            blur = np.exp(-((xx - x) / 26) ** 2 - ((yy - y) / 18) ** 2)
            pixels = np.stack([178 - strength * blur for strength in (15, 17, 19)], axis=2).astype(np.uint8)
            photos.append(Photo(pixels, "oil", f"piece-{index}", (x - 27, y - 19, x + 27, y + 19)))

        held_out = photos[-1]
        self.assertFalse(locate_defects(held_out.pixels)[0])
        detections, _ = ReferenceModel(photos[:-1]).inspect(held_out.pixels)
        self.assertTrue(any(mark.matched and mark.kind == "oil" and
                            box_iou(region_bounds(mark.region), held_out.box) > 0.50 for mark in detections))

    def test_capture_retains_label_box_and_source(self):
        sample = next(photo for photo in fixtures(100, 1) if photo.label == "hole")
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            save_photo(directory, sample, sequence=25)
            self.assertEqual(list(load_photos(directory)), [])
            saved, = load_photos(directory, source="synthetic")
            self.assertEqual((saved.label, saved.group, saved.box), (sample.label, sample.group, sample.box))
            np.testing.assert_array_equal(saved.pixels, sample.pixels)

    def test_evaluator_checks_group_leakage(self):
        references = list(fixtures(100, 3))
        first = references[0]
        with self.assertRaisesRegex(ValueError, "shared sample groups"):
            evaluate(references, [first])
        copied = Photo(first.pixels, first.label, "different-id", first.box, first.source)
        with self.assertRaisesRegex(ValueError, "Identical photos"):
            evaluate(references, [copied])
