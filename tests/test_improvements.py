import unittest

import numpy as np
import pandas as pd

from src.improvements import features, grade, missing_answer, predict


class ImprovementsTests(unittest.TestCase):
    def test_nonresponse_is_exact(self):
        for answer in ["NO ANSWER", " Not<br>answered. ", "", "No Response!"]:
            self.assertTrue(missing_answer(answer))
            self.assertEqual(grade(None, {}, "Some reference", answer)["grade"], 0)
        for text in ["No", "None", "No answer is returned by this function.", "not empty"]:
            self.assertFalse(missing_answer(text))

    def test_missing_reference(self):
        with self.assertRaises(ValueError):
            grade(None, {}, "<br>", "answer")

    def test_reference_coverage(self):
        row = features("Private and public.", "Public public", .5)
        self.assertEqual(row["coverage"], .5)
        self.assertAlmostEqual(row["length_ratio"], 2/3)
        self.assertEqual(features("the", "the", .3)["coverage"], 0)

    def test_lemma_coverage(self):
        row = features("By using constructors.", "The constructor is called.", .4)
        self.assertEqual(row["coverage"], 0)
        self.assertEqual(row["lemma_coverage"], .5)
        self.assertEqual(row["length_ratio"], 1)

    def test_negation(self):
        self.assertEqual(features("A stack", "It isn't a stack", .7)["negation_mismatch"], 1)
        self.assertEqual(features("not empty", "isn't empty", .9)["negation_mismatch"], 0)

    def test_bounded_prediction(self):
        x = pd.DataFrame({"cosine": [-1, 0, 1], "score_avg": [0, 5, 2]})
        params = {"intercept": 2, "weights": {"cosine": 4}}
        np.testing.assert_allclose(predict(x, params), [0, 2, 5])
