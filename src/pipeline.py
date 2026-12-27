"""Run from the repository root with python -m src.pipeline."""
from pathlib import Path

import pandas as pd

from .evaluate import metrics
from .features import fit_tfidf, score_pairs, trace_pair


def validate(vectorizer, train, validation, reports):
    result = score_pairs(vectorizer, validation.instructor_answer, validation.student_answer)
    result.insert(0, "id", validation.id.to_numpy())
    result["human"] = validation.score_avg.to_numpy()
    result["abs_error"] = (result.human - result.prediction).abs()
    result["train_mean"] = float(train.score_avg.astype(float).mean())
    summary = pd.DataFrame.from_dict({
        "TF-IDF cosine x 5": metrics(result.human, result.prediction),
        "Training mean": metrics(result.human, result.train_mean),
    }, orient="index")
    reports.mkdir(exist_ok=True)
    result.to_csv(reports / "tfidf_validation.csv", index=False)
    summary.to_csv(reports / "tfidf_metrics.csv", index_label="method")
    return result, summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    train = pd.read_csv(root / "data/train.csv", keep_default_na=False)
    valid = pd.read_csv(root / "data/validation.csv", keep_default_na=False)
    model = fit_tfidf(train)
    print("Documents, terms:", len(train)+train.instructor_answer.nunique(), len(model.vocabulary_))
    example = train.set_index("id").loc["E11.Q02.A08"]
    trace = trace_pair(model, example.instructor_answer, example.student_answer)
    print(trace.to_string(index=False))
    print("Example grade:", 5 * trace["product"].sum())
    predictions, scores = validate(model, train, valid, root / "reports")
    print(scores.round(4))
    print(predictions.describe().round(4))
    print("Zero similarity:", predictions.cosine.eq(0).sum())
    print(predictions.filter(like="empty_").sum())
