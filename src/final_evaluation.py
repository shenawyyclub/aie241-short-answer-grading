"""Reproduce Step 8 from the original split and frozen Step 6/7 parameters."""
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import pandas as pd

from .encoder import CONFIG, ROOT, SentenceEncoder
from .evaluate import metrics
from .features import fit_tfidf, score_pairs
from .improvements import bands, design, missing_answer, predict
from .preprocess import clean_text, tokenize_tfidf

LOCK = json.loads((ROOT / "frozen_step8.json").read_text())


def check_partitions(parts, manifest):
    if not manifest.id.is_unique or len(manifest) != sum(LOCK["n"].values()):
        raise ValueError("Unexpected split manifest")
    for name, expected in LOCK["n"].items():
        rows = parts[name]
        expected_ids = set(manifest.loc[manifest.split == name, "id"])
        if len(rows) != expected or not rows.id.is_unique or set(rows.id) != expected_ids:
            raise ValueError(f"Unexpected IDs in {name}")
    for col in ("question", "student_answer", "instructor_answer"):
        for key in (lambda s: clean_text(s).casefold(), lambda s: tuple(tokenize_tfidf(s))):
            keys = {name: set(rows[col].map(key)) for name, rows in parts.items()}
            for a, b in combinations(parts, 2):
                if keys[a] & keys[b]:
                    raise ValueError(f"Overlap in {col} between {a} and {b}")


def load_splits():
    manifest = ROOT / "reports/splits.csv"
    if sha256(manifest.read_text().encode()).hexdigest() != LOCK["splits_sha256"]:
        raise ValueError("Split manifest changed")
    for field in ("model", "revision", "max_length", "sha256"):
        if LOCK[field] != CONFIG[field]:
            raise ValueError(f"Encoder setting changed: {field}")
    parts = {name: pd.read_csv(ROOT / f"data/{name}.csv", keep_default_na=False)
             for name in LOCK["n"]}
    check_partitions(parts, pd.read_csv(manifest))
    return parts["train"], parts["test"]


def predict_all(train, pairs, encoder):
    """Only text columns are accepted from the held-out partition."""
    if list(pairs.columns) != ["instructor_answer", "student_answer"]:
        raise ValueError("Pass only reference and student text")
    lexical = score_pairs(fit_tfidf(train), pairs.instructor_answer, pairs.student_answer)
    semantic = design(pairs, encoder.similarities(pairs))
    out = semantic.copy()
    out["tfidf_cosine"] = lexical.cosine
    out["nonresponse"] = pairs.student_answer.map(missing_answer).to_numpy()
    out["train_mean"] = train.score_avg.astype(float).mean()
    out["tfidf_direct"] = lexical.prediction
    coeff = LOCK["tfidf"]
    out["tfidf_ridge"] = (coeff["intercept"] + coeff["slope"] * lexical.cosine).clip(0, 5)
    out["sbert_direct"] = (5 * semantic.cosine).clip(0, 5)
    out["sbert_ridge"] = predict(semantic, LOCK["weights"]["step6"])
    out["guard"] = out.sbert_ridge.mask(out.nonresponse, 0)
    for name in ("lemma", "hybrid"):
        out[name] = predict(semantic, LOCK["weights"][name]).mask(out.nonresponse, 0)
    return out


def summarize(out):
    scores = {}
    for name in LOCK["methods"]:
        p, y = out[name], out.human
        if not (p.between(0, 5).all() and y.between(0, 5).all()):
            raise ValueError("Missing or invalid score")
        diff = p - y
        scores[name] = dict(metrics(y, p), bias=diff.mean(),
                            within_one=int((diff.abs() <= 1).sum()),
                            question_MAE=diff.abs().groupby(out.prompt).mean().mean())
    return pd.DataFrame.from_dict(scores, orient="index")


def run():
    train, test = load_splits()
    out = predict_all(train, test[["instructor_answer", "student_answer"]], SentenceEncoder())
    out.insert(0, "id", test.id)
    out.insert(1, "human", test.score_avg)
    out["prompt"] = test.question.map(lambda q: clean_text(q).casefold())
    out["band"] = bands(out.human)
    out["error"] = out.hybrid - out.human
    out["abs_error"] = out.error.abs()
    out["step6_error"] = (out.sbert_ridge - out.human).abs()
    out["gain"] = out.step6_error - out.abs_error
    summary = summarize(out)
    reports = ROOT / "reports"
    summary.to_csv(reports / "step8_metrics.csv", index_label="method")
    for key, name in [("prompt", "questions"), ("band", "bands")]:
        group = out.groupby(key, observed=True).agg(
            n=("id","size"), human=("human","mean"), predicted=("hybrid","mean"),
            MAE=("abs_error","mean"), bias=("error","mean"), step6_MAE=("step6_error","mean"))
        group.to_csv(reports / f"step8_{name}.csv")
    out.drop(columns="prompt").sort_values("abs_error", ascending=False).to_csv(
        reports / "step8_predictions.csv", index=False)
    return summary, out


if __name__ == "__main__":
    scores, rows = run()
    print(scores.round(5).to_string())
    print(rows[["human","hybrid","error","abs_error"]].describe().round(4))
    print("Questions, non-responses:", rows.prompt.nunique(), rows.nonresponse.sum())
