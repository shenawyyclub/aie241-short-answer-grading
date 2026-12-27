"""Step 6. Compare representations and score mappings on validation only."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .encoder import CONFIG, ROOT, SentenceEncoder
from .evaluate import metrics
from .features import fit_tfidf, score_pairs


def fit_grade_map(similarities, labels):
    x = np.asarray(similarities, dtype=float).reshape(-1, 1)
    return Ridge(alpha=CONFIG["ridge_alpha"]).fit(x, np.asarray(labels, dtype=float))


def predict_grade(model, similarities):
    x = np.asarray(similarities, dtype=float).reshape(-1, 1)
    return model.predict(x).clip(0, 5)


def grade_pair(encoder, model, reference, answer):
    vectors, _, _ = encoder.batch([reference, answer])
    cosine = float(np.clip(vectors[0] @ vectors[1], -1, 1))
    return cosine, float(predict_grade(model, [cosine])[0])


def compare(encoder, train, valid, reports):
    if not set(train.id).isdisjoint(valid.id):
        raise ValueError("Training and validation rows overlap")
    tfidf = fit_tfidf(train)
    y = train.score_avg.to_numpy(dtype=float)
    results = valid[["id", "score_avg"]].reset_index(drop=True).copy()
    results["mean"] = y.mean()
    maps = {}
    methods = ["mean"]

    def lexical(frame):
        return score_pairs(tfidf, frame.instructor_answer, frame.student_answer).cosine.to_numpy()

    for name, similarity in [("tfidf", lexical), ("sbert", encoder.similarities)]:
        train_x = similarity(train)
        model = fit_grade_map(train_x, y)
        maps[name] = model
        valid_x = similarity(valid)
        results[name + "_cosine"] = valid_x
        results[name + "_direct"] = (valid_x * 5).clip(0, 5)
        results[name + "_ridge"] = predict_grade(model, valid_x)
        methods.extend([name + "_direct", name + "_ridge"])

    summary = pd.DataFrame.from_dict(
        {m: metrics(results.score_avg, results[m]) for m in methods}, orient="index")
    reports.mkdir(exist_ok=True, parents=True)
    results.to_csv(reports / "step6_validation.csv", index=False)
    summary.to_csv(reports / "step6_metrics.csv", index_label="method")
    coefficients = {key: {"intercept": float(m.intercept_), "slope": float(m.coef_[0])}
                    for key, m in maps.items()}
    (reports / "ridge.json").write_text(json.dumps(
        {"alpha": CONFIG["ridge_alpha"], "maps": coefficients}, indent=2) + "\n")
    return maps, results, summary


if __name__ == "__main__":
    train = pd.read_csv(ROOT / "data/train.csv", keep_default_na=False)
    valid = pd.read_csv(ROOT / "data/validation.csv", keep_default_na=False)
    encoder = SentenceEncoder()
    maps, results, scores = compare(encoder, train, valid, ROOT / "reports")
    print(scores.round(5))
    print((ROOT / "reports/ridge.json").read_text())
    example = train.set_index("id").loc["E11.Q02.A08"]
    print(grade_pair(encoder, maps["sbert"], example.instructor_answer, example.student_answer))
    print(results.set_index("id").loc["E11.Q03.A13"])
    print(results.groupby(pd.cut(results.score_avg, [-1,1,3,5]), observed=True).sbert_ridge.agg(["size","mean"]))
