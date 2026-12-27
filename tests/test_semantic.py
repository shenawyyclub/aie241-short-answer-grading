import unittest
import numpy as np
from src.encoder import SentenceEncoder, pool
from src.semantic import fit_grade_map, predict_grade, grade_pair


class SemanticTests(unittest.TestCase):
    def test_padding_has_no_weight(self):
        hidden = np.array([[[3., 0.], [0., 4.], [100., 200.]]])
        np.testing.assert_allclose(pool(hidden, np.array([[1, 1, 0]])), [[.6, .8]])

    def test_ridge_and_clipping(self):
        model = fit_grade_map([0, .5, 1], [0, 2.5, 5])
        self.assertGreater(model.coef_[0], 0)
        self.assertLess(model.coef_[0], 5)
        np.testing.assert_allclose(predict_grade(model, [-10, .5, 10]), [0, 2.5, 5])


class EncoderIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = SentenceEncoder()

    def test_reject_empty(self):
        with self.assertRaises(ValueError):
            self.encoder.batch(["<br>"])

    def test_consistent_with_padding(self):
        text = "Public<br>Private"
        short = self.encoder.batch([text])[0]
        both = self.encoder.batch([text, "A prototype simulates parts of a program."])[0]
        self.assertEqual(both.shape, (2, 384))
        np.testing.assert_allclose(np.linalg.norm(both, axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(short[0], both[0], atol=1e-5)

    def test_actual_trace(self):
        model = fit_grade_map([0, .5, 1], [0, 2.5, 5])
        x, y = grade_pair(self.encoder, model, "Private and public.", "Public<br>Private")
        self.assertAlmostEqual(x, .9084465, places=4)
        self.assertAlmostEqual(y, model.intercept_ + model.coef_[0]*x)
