import unittest

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.features import fit_tfidf, score_pairs, trace_pair
from src.evaluate import metrics


class LexicalTests(unittest.TestCase):
    def setUp(self):
        self.model = fit_tfidf(pd.DataFrame({
            "instructor_answer": ["public and private"] * 2,
            "student_answer": ["Public<br>Private", "private"],
        }))

    def test_endpoints_and_unknowns(self):
        scores = score_pairs(self.model, ["public"] * 3, ["Public", "private", "unseen"])
        self.assertEqual(scores.prediction.tolist(), [5, 0, 0])
        self.assertEqual(scores.empty_answer_vector.tolist(), [False, False, True])
        self.assertNotIn("unseen", self.model.vocabulary_)

    def test_manual_trace_and_library_agree(self):
        ref, ans = "public and private", "Public<br>Private"
        vectors = self.model.transform([ref, ans])
        expected = cosine_similarity(vectors)[0, 1]
        trace = trace_pair(self.model, ref, ans)
        self.assertAlmostEqual(trace["product"].sum(), expected)
        self.assertAlmostEqual(score_pairs(self.model, [ref], [ans]).prediction[0], 5 * expected)

    def test_pair_alignment(self):
        with self.assertRaises(ValueError):
            score_pairs(self.model, ["public"], ["public", "private"])

    def test_error_units_and_undefined_correlation(self):
        scores = metrics([4, 5], [4, 4])
        self.assertEqual(scores["MAE"], .5)
        self.assertIsNone(scores["Pearson_r"])
