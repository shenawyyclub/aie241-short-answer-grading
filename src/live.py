"""Session-local traces using exactly the frozen Step 8 grading rule."""
import csv

import numpy as np
import pandas as pd

from .encoder import CONFIG, ROOT
from .features import score_pairs, trace_pair
from .final_evaluation import LOCK
from .improvements import STOP, features, lemma, missing_answer, predict
from .preprocess import clean_text, tokenize_tfidf

PARAMS = LOCK["weights"]["hybrid"]


def examples():
    with (ROOT / "data/sample_data.csv").open(encoding="utf-8-sig") as f:
        data = list(csv.DictReader(f))
    presets = {}
    for title, i in [("Prototype program", 0), ("C++ entry point", 3), ("Object-oriented design", 2)]:
        r = data[i]
        presets[title] = (r["question"], r["reference_answer"], r["student_answer"], float(r["score"]))
    presets.update({
        "Access specifiers": ("What are the access specifiers in this C++ example?",
                              "Private and public.", "Public<br>Private", 5.0),
        "Negation challenge": ("What is a leaf in a tree?", "A node that has no children.",
                               "A leaf has children.", 0.0),
        "No response": ("What is a queue?", "A queue follows the first-in, first-out rule.",
                        "NO ANSWER", 0.0),
        "Custom answer": ("", "", "", None),
    })
    return presets


def verify_model():
    for key in ("model", "revision", "max_length", "sha256"):
        if CONFIG[key] != LOCK[key]:
            raise ValueError(f"Encoder configuration differs from Step 8 ({key})")


def explain(encoder, vectorizer, reference, answer):
    """Predict only from the answer pair. Never use the expected grade or question."""
    verify_model()
    raw = [reference, answer]
    cleaned = list(map(clean_text, raw))
    if not cleaned[0] or missing_answer(reference):
        raise ValueError("Enter a reference answer before grading.")
    result = {"raw": raw, "cleaned": cleaned, "model": LOCK["model"],
              "revision": LOCK["revision"], "parameters": PARAMS}
    if missing_answer(answer):
        return dict(result, grade=0.0, skipped=True, warnings=["No response detected. The zero-score rule applied."])
    if not all(tokenize_tfidf(t) for t in raw):
        raise ValueError("Use words, numbers or code in both answers.")
    vectors, encoded, shape = encoder.batch(raw)
    cos = float(np.clip(vectors[0] @ vectors[1], -1, 1))
    x = features(reference, answer, cos)
    value = float(predict(pd.DataFrame([x]), PARAMS).iat[0])
    contributions = {k: x[k]*w for k, w in PARAMS["weights"].items()}
    full = encoder.tokenizer.encode_batch(cleaned, padding=None, truncation=None)
    warnings = []
    if any(len(t.ids) > CONFIG["max_length"] for t in full):
        warnings.append("MiniLM read only the first 256 positions including boundary tokens. Lexical features use the full text.")
    if x["negation_mismatch"]:
        warnings.append("Negation differs between the answers. Check whether the meaning is reversed.")
    if x["lemma_coverage"] == 0:
        warnings.append("No reference keywords matched. Check for paraphrases or an off-topic response.")
    if cos < 0.35:
        warnings.append("Low semantic overlap. Review the score for excess credit.")
    details = []
    for text, seq, original, vec in zip(raw, encoded, full, vectors):
        terms = tokenize_tfidf(text)
        keywords = sorted(set(terms)-STOP)
        details.append(dict(
            lexical=terms, keywords=keywords, lemmas=sorted(set(map(lemma, keywords))),
            tokens=[encoder.tokenizer.id_to_token(i) for i in seq.ids],
            ids=list(seq.ids), mask=list(seq.attention_mask), full_length=len(original.ids),
            embedding=vec.tolist(), norm=float(np.linalg.norm(vec))))
    result.update(skipped=False, grade=value, features=x, contributions=contributions,
                  before_clip=PARAMS["intercept"] + sum(contributions.values()),
                  details=details, shape=list(shape), warnings=warnings)
    if vectorizer is not None:
        base = score_pairs(vectorizer, [reference], [answer]).iloc[0]
        tf = LOCK["tfidf"]
        result["baseline"] = dict(cosine=float(base.cosine), direct=float(base.prediction),
            ridge=float(np.clip(tf["intercept"]+tf["slope"]*base.cosine, 0, 5)),
            dimension=len(vectorizer.vocabulary_),
            terms=trace_pair(vectorizer, reference, answer).sort_values("product",ascending=False).to_dict("records"))
    return result
