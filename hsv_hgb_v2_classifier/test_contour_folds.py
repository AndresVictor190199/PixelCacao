"""Regression checks for the nested contour folds. No checkpoints or GPU needed."""
import unittest
from unittest.mock import patch

import numpy as np

import leaf_autolabel_sam as sam


class FoldTest(unittest.TestCase):
    def data(self):
        records, samples = {}, {}
        # Encode the tray as one bit so every prompt reveals its training set.
        for tray in (1, 2, 4, 8):
            for visit in range(2):
                key = f"{tray}-{visit}"
                samples[key] = tray
                mask = np.ones((3, 4), dtype=bool)
                records[key] = dict(item=dict(plant=tray, file=key), img=np.zeros((3, 4, 3)),
                                    small=tray, valid=mask, gt=mask, gt_small=mask)
        return records, samples

    @staticmethod
    def predict(fitted, target, valid):
        assert target not in fitted
        return np.full(valid.shape, sum(fitted) / 16, np.float32), None, None

    def test_prompts_and_thresholds_exclude_outer_tray(self):
        with (patch.object(sam.h, "fit_model", side_effect=set),
              patch.object(sam.h, "predict_prob", side_effect=self.predict),
              patch.object(sam.h, "grid", return_value=[(.85, .75), (.1, .05)]),
              patch.object(sam.h, "clean_topology", side_effect=lambda x: x),
              patch.object(sam, "v3_full_mask", side_effect=lambda p, g, v, hw, t: p >= t[0]),
              patch.object(sam, "calibrate", wraps=sam.calibrate) as select):
            for outer in (1, 2, 4, 8):
                records, samples = self.data()
                baseline = sam.nested_fold(sam.crossfit(records, samples), samples, outer)
                for key, r in records.items():
                    if r["item"]["plant"] == outer:
                        r["gt_small"] = r["gt"] = ~r["gt"]
                        samples[key] = 16
                train, test, thresholds = sam.nested_fold(sam.crossfit(records, samples), samples, outer)
                self.assertEqual((len(train), len(test)), (6, 2))
                self.assertEqual(thresholds, baseline[2])
                self.assertEqual(set(select.call_args.args[0]), {r["item"]["file"] for r in train})
                for r in train:
                    own = r["item"]["plant"]
                    self.assertNotEqual(own, outer)
                    np.testing.assert_array_equal(r["pr_full"], (15 - own - outer) / 16)
                for r, old in zip(test, baseline[1], strict=True):
                    self.assertEqual(r["item"]["plant"], outer)
                    np.testing.assert_array_equal(r["pr_full"], (15 - outer) / 16)
                    np.testing.assert_array_equal(r["v3"], old["v3"])

    def test_insufficient_trays_and_filename_collision(self):
        with self.assertRaisesRegex(ValueError, "three"):
            sam.v3_oof([dict(file="a", plant=1), dict(file="b", plant=2)], 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            sam.v3_oof([dict(file="a", plant=i) for i in (1, 2, 3)], 1)


if __name__ == "__main__":
    unittest.main()
