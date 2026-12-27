"""Rehearse the local demo without fitting a new grading model."""
import json
import unittest

import numpy as np
from streamlit.testing.v1 import AppTest

from src.encoder import ROOT, SentenceEncoder
from src.improvements import grade
from src.live import PARAMS, examples, explain
from src.panels import sections


class LiveTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = SentenceEncoder()

    def test_demo_matches_frozen_grader(self):
        for label, (_, ref, answer, _) in examples().items():
            if not ref:
                continue
            with self.subTest(case=label):
                trace = explain(self.encoder, None, ref, answer)
                expected = grade(self.encoder, PARAMS, ref, answer)
                self.assertAlmostEqual(trace["grade"], expected["grade"], places=5)
                self.assertEqual(json.loads(json.dumps(trace))["grade"], trace["grade"])
                if not trace["skipped"]:
                    self.assertEqual(len(trace["details"][0]["embedding"]), 384)
                    self.assertAlmostEqual(trace["grade"], np.clip(trace["before_clip"],0,5))
                    self.assertAlmostEqual(trace["details"][1]["norm"], 1, places=5)

    def test_guard_and_reference_validation(self):
        with self.assertRaises(ValueError):
            explain(self.encoder, None, " ", "an answer")
        trace = explain(self.encoder, None, "Reference", "NO ANSWER")
        self.assertTrue(trace["skipped"])
        self.assertEqual(trace["grade"], 0)
        self.assertNotIn("Ridge regression", sections(trace))

    def test_truncation_and_escaped_html(self):
        trace = explain(self.encoder, None, "text", "text " * 300 + "<script>test</script>")
        self.assertEqual(trace["shape"][1], 256)
        self.assertTrue(trace["warnings"])
        self.assertNotIn("<script>", sections(trace))

    def test_streamlit_inputs_and_history(self):
        app = AppTest.from_file(str(ROOT/"app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertAlmostEqual(app.session_state.result["grade"], 4.95627, places=4)
        app.selectbox[0].select("Negation challenge").run()
        self.assertEqual(app.session_state.result["features"]["negation_mismatch"], 1)
        app.button[2].click().run()
        self.assertIsNone(app.session_state.result)
        app.text_input[0].set_value("A new question").run()
        app.text_area[0].set_value("Private and public.").run()
        app.text_area[1].set_value("Public<br>Private").run()
        app.number_input[0].set_value(1.0).run()
        app.button[3].click().run()
        self.assertFalse(app.exception)
        result = app.session_state.result
        self.assertEqual(result["grade"], 5.0)
        self.assertEqual(result["expected"], 1.0)
        self.assertEqual(result["cleaned"][1], "Public Private")
        self.assertEqual(len(app.session_state.history), 1)
        app.text_area[1].set_value("No answer").run()
        self.assertIsNone(app.session_state.result)
        app.button[3].click().run()
        self.assertEqual(app.session_state.result["grade"], 0.0)
        self.assertEqual(len(app.session_state.history), 2)
