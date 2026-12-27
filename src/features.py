"""Lexical baseline. Fit one vocabulary, then compare aligned answer pairs."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocess import tokenize_tfidf


def fit_tfidf(train):
    # Each response is a document. Count each reference once, not once per student.
    corpus = [*train["student_answer"], *train["instructor_answer"].unique()]
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize_tfidf, token_pattern=None, lowercase=False,
        norm="l2", smooth_idf=True, sublinear_tf=False,
    )
    return vectorizer.fit(corpus)


def score_pairs(vectorizer, references, answers):
    """Return one row per pair. A zero vector scores zero and is flagged."""
    ref = vectorizer.transform(references)
    ans = vectorizer.transform(answers)
    if ref.shape != ans.shape:
        raise ValueError("Provide one reference per student answer")
    # Unit-length rows make cosine a dot product. No all-pairs matrix needed.
    similarity = np.asarray(ref.multiply(ans).sum(axis=1)).ravel().clip(0, 1)
    return pd.DataFrame({
        "cosine": similarity,
        "prediction": 5.0 * similarity,
        "empty_reference_vector": np.diff(ref.indptr) == 0,
        "empty_answer_vector": np.diff(ans.indptr) == 0,
    })


def trace_pair(vectorizer, reference, answer):
    """Display only active terms and their contributions to the dot product."""
    matrix = vectorizer.transform([reference, answer])
    active = np.unique(matrix.indices)
    ref, ans = matrix[:, active].toarray()
    return pd.DataFrame({
        "token": vectorizer.get_feature_names_out()[active],
        "idf": vectorizer.idf_[active],
        "reference_weight": ref, "student_weight": ans,
        "product": ref * ans,
    })
