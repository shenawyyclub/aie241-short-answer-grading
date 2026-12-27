"""Step 7. Controlled validation experiments and inference for short answers."""
import json
import re
from functools import lru_cache

import numpy as np
import pandas as pd
import simplemma
from sklearn.linear_model import Ridge

from .encoder import CONFIG, ROOT, SentenceEncoder
from .evaluate import metrics
from .preprocess import clean_text, tokenize_tfidf

# Exclude common function words from keyword recall only, retaining negation.
STOP = set("a an the to for on in of and or by is are was were be been being it its as at with from this that".split())
NEG = {"no", "not", "never", "without", "neither", "nor", "cannot"}
BASE = ["cosine"]
HYBRID = BASE + ["length_ratio", "lemma_coverage", "negation_mismatch"]
VARIANTS = {
    "step6": BASE,
    "guard": BASE,
    "length": BASE + ["length_ratio"],
    "coverage": BASE + ["coverage"],
    "lemma": BASE + ["lemma_coverage"],
    "negation": BASE + ["negation_mismatch"],
    "hybrid": HYBRID,
    "weighted": HYBRID,
}


def missing_answer(text):
    """Match explicit non-responses only, never substrings such as 'no'."""
    text = clean_text(text).casefold()
    return not text or bool(re.fullmatch(r"(?:no answer|not answered|no response|unanswered)[.!]*", text))


@lru_cache(maxsize=8192)
def lemma(token):
    if token.isalpha() and len(token) > 2:
        return simplemma.lemmatize(token, lang="en").casefold()
    return token


def recall(reference, student):
    return len(reference & student) / len(reference) if reference else 0.0


def negated(tokens):
    return any(t in NEG or t.endswith("n't") for t in tokens)


def features(reference, answer, cosine):
    r, a = tokenize_tfidf(reference), tokenize_tfidf(answer)
    kr, ka = set(r) - STOP, set(a) - STOP
    return {
        "cosine": float(cosine),
        "length_ratio": min(len(a) / max(1, len(r)), 1.0),
        "coverage": recall(kr, ka),
        "lemma_coverage": recall(set(map(lemma, kr)), set(map(lemma, ka))),
        "negation_mismatch": int(negated(r) != negated(a)),
    }


def design(frame, cosines):
    return pd.DataFrame([features(r, a, c) for r, a, c in zip(
        frame.instructor_answer, frame.student_answer, cosines, strict=True)])


def bands(y):
    return pd.cut(y, [-1, 1, 3, 5], labels=["0-1", "(1,3]", "(3,5]"])


def predict(x, params):
    weights = pd.Series(params["weights"])
    return (x[weights.index] @ weights + params["intercept"]).clip(0, 5)


def grade(encoder, params, reference, answer):
    """Return the unrounded grade, reason and inputs to the linear model."""
    if not clean_text(reference):
        raise ValueError("Reference answer is required")
    if missing_answer(answer):
        return {"grade": 0.0, "reason": "explicit non-response", "features": {}}
    vectors, _, _ = encoder.batch([reference, answer])
    row = features(reference, answer, np.clip(vectors[0] @ vectors[1], -1, 1))
    score = predict(pd.DataFrame([row]), params).iat[0]
    return {"grade": float(score), "reason": "ridge", "features": row}


def experiment(train, valid, train_cos, valid_cos, reports):
    if not set(train.id).isdisjoint(valid.id):
        raise ValueError("Overlapping train and validation IDs")
    train, valid = train.reset_index(drop=True), valid.reset_index(drop=True)
    x, z = design(train, train_cos), design(valid, valid_cos)
    y = train.score_avg.astype(float)
    # Increase the influence of underrepresented grade bands in one variant only.
    counts = bands(y).value_counts()
    w = np.sqrt(len(y) / bands(y).map(counts.to_dict()).astype(float))
    w = w / w.mean()
    skip = valid.student_answer.map(missing_answer)
    out = valid[["id", "score_avg"]].copy()
    out["nonresponse"] = skip
    stats, models = {}, {}
    for name, columns in VARIANTS.items():
        model = Ridge(alpha=CONFIG["ridge_alpha"])
        model.fit(x[columns], y, sample_weight=w if name == "weighted" else None)
        params = {"intercept": float(model.intercept_),
                  "weights": dict(zip(columns, model.coef_.tolist()))}
        models[name] = params
        out[name] = predict(z, params)
        if name != "step6":
            out.loc[skip, name] = 0.0
        error = (out[name] - out.score_avg).abs()
        stats[name] = metrics(out.score_avg, out[name])
        stats[name]["MAE_answered"] = error[~skip].mean()
        stats[name]["MAE_low_answered"] = error[~skip & (out.score_avg <= 1)].mean()
        stats[name]["MAE_per_question"] = error.groupby(valid.question).mean().mean()
    table = pd.DataFrame.from_dict(stats, orient="index")
    # All deployable candidates share the guard. Select by validation MAE.
    choice = table.drop(index="step6").MAE.idxmin()
    best = models[choice]
    out["selected"] = out[choice]
    out["error"] = out.selected - out.score_avg
    out["abs_error"] = out.error.abs()
    out["gain"] = (out.step6 - out.score_avg).abs() - out.abs_error
    out["band"] = bands(out.score_avg)
    out["qid"] = out.id.str.rsplit(".", n=1).str[0]
    out = pd.concat([out, z.rename(columns={"coverage": "raw_coverage"})], axis=1, verify_integrity=True)
    reports.mkdir(exist_ok=True, parents=True)
    table.to_csv(reports / "step7_metrics.csv", index_label="method")
    out.sort_values("abs_error", ascending=False).to_csv(reports / "step7_errors.csv", index=False)
    (reports / "step7_model.json").write_text(json.dumps({
        "selected": choice, "alpha": CONFIG["ridge_alpha"], "params": best,
        "models": models, "selection": "Lowest validation MAE among guarded variants"
    }, indent=2) + "\n")
    grouped = out.assign(baseline_error=(out.step6 - out.score_avg).abs()).groupby(
        "band", observed=True).agg(n=("id","size"), human=("score_avg","mean"),
        predicted=("selected","mean"), baseline_MAE=("baseline_error","mean"),
        MAE=("abs_error","mean"), bias=("error","mean"))
    grouped.to_csv(reports / "step7_bands.csv")
    by_question = out.assign(question=valid.question, before=(out.step6-out.score_avg).abs()).groupby(
        "question").agg(n=("id","size"), prior_MAE=("before","mean"),
                        selected_MAE=("abs_error","mean"), gain=("gain","mean"))
    by_question.to_csv(reports / "step7_questions.csv")
    return table, out, grouped, choice, best


if __name__ == "__main__":
    train = pd.read_csv(ROOT / "data/train.csv", keep_default_na=False)
    valid = pd.read_csv(ROOT / "data/validation.csv", keep_default_na=False)
    encoder = SentenceEncoder()
    table, out, grouped, choice, params = experiment(
        train, valid, encoder.similarities(train), encoder.similarities(valid), ROOT / "reports")
    print(table.round(5).to_string(), "\n", grouped.round(4).to_string())
    print(choice, params)
    print(grade(encoder, params, "Private and public.", "Public<br>Private"))
