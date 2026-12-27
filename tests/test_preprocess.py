import unittest

from src.preprocess import clean_text, tokenize_tfidf


class PreprocessingTests(unittest.TestCase):
    def test_breaks_separate_words(self):
        self.assertEqual(clean_text(" Public<br><BR />\tPrivate\n"), "Public Private")

    def test_sentence_preserves_case_and_punctuation(self):
        self.assertEqual(clean_text("It’s  C++!"), "It's C++!")

    def test_negation(self):
        self.assertEqual(tokenize_tfidf("Doesn’t work, not true."), ["doesn't", "work", "not", "true"])

    def test_technical_terms(self):
        self.assertEqual(tokenize_tfidf("C++ has O(n) and O(log n)."),
                         ["c++", "has", "o(n)", "and", "o(logn)"])

    def test_comparisons(self):
        self.assertEqual(tokenize_tfidf("i &lt; 2.5 && x &gt;= y"),
                         ["i", "<", "2.5", "&&", "x", ">=", "y"])

    def test_no_fake_words(self):
        self.assertEqual(tokenize_tfidf(" <br> "), [])
        with self.assertRaises(TypeError):
            clean_text(None)
