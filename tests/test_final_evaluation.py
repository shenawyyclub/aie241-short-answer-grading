"""Regression checks for the frozen test protocol and the published outputs."""
import unittest

import numpy as np
import pandas as pd

from src.final_evaluation import LOCK, ROOT, check_partitions, predict_all


class TestEvaluation(unittest.TestCase):
    def test_reject_labels_in_heldout_inputs(self):
        with self.assertRaises(ValueError):
            predict_all(None, pd.DataFrame(columns=["instructor_answer", "student_answer", "score_avg"]), None)

    def test_reject_duplicate_ids(self):
        duplicate = pd.DataFrame({"id": ["same", "same"]})
        with self.assertRaises(ValueError):
            check_partitions({}, duplicate)

    def test_fixed_test_results(self):
        predictions = pd.read_csv(ROOT / "reports/step8_predictions.csv").set_index("id")
        scores = pd.read_csv(ROOT / "reports/step8_metrics.csv", index_col=0)
        manifest = pd.read_csv(ROOT / "reports/splits.csv")
        expected = set(manifest.loc[manifest.split=="test", "id"])
        self.assertTrue(predictions.index.is_unique)
        self.assertEqual(expected, set(predictions.index))
        self.assertEqual(len(predictions), LOCK["n"]["test"])
        for method in LOCK["methods"]:
            diff = predictions[method] - predictions.human
            self.assertTrue(predictions[method].between(0,5).all())
            self.assertAlmostEqual(np.mean(abs(diff)), scores.loc[method,"MAE"])
            self.assertAlmostEqual(np.sqrt(np.mean(diff**2)), scores.loc[method,"RMSE"])
            self.assertEqual((abs(diff)<=1).sum(), scores.loc[method,"within_one"])

    def test_saved_hybrid_equation(self):
        rows = pd.read_csv(ROOT / "reports/step8_predictions.csv")
        model = LOCK["weights"]["hybrid"]
        raw = model["intercept"] + sum(w*rows[k] for k,w in model["weights"].items())
        expected = np.where(rows.nonresponse, 0, np.clip(raw,0,5))
        np.testing.assert_allclose(expected,rows.hybrid,atol=1e-8)
