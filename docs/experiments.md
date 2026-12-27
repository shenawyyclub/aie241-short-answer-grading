# Experiments and error analysis

[Back to GradeLens](../README.md) · [Executed notebook](../notebooks/main_experiments.ipynb)

Run commands from the repository root with the project environment active. Prepare the splits with `python -m src.prepare_data` first.

## Dataset audit

2,273 rows, 81 question IDs and 79 distinct prompts. Of all responses, 1,121 received full marks and only 37 scored at most one. Report error by score band alongside overall MAE. Average absolute disagreement between graders was 0.748 points after scaling both to five.

![Score frequencies and response lengths](../reports/mohler.png)

Exclude 13 literal non-responses from the semantic scoring task. The [split manifest](../reports/splits.csv) contains 1,596 training rows, 311 validation rows and 353 test rows. No normalized prompts, student answers or reference answers cross partitions within each field. This check does not detect all paraphrases. Use validation for model selection and reserve test for final comparison. Never use human scores as features.

## Step 4 | Text preprocessing

Run section 5 of the notebook after the split. The [preprocessing module](../src/preprocess.py) processes both reference and student answers. Use clean_text(raw) for the sentence encoder and tokenize_tfidf(raw) for the lexical baseline. Both start from raw strings. The split keys are for auditing only.

For example, E11.Q02.A08 contains Public followed by an HTML break and Private. The cleaned answer is "Public Private" and the lexical tokens are ["public", "private"]. The human target is 5/5.

Run `python -m unittest discover -s tests -v` in the project environment to check formatting, negation, technical terms and invalid inputs. The notebook also verifies split isolation after processing.

## Step 5 | TF-IDF baseline

After running the notebook, run `python -m src.pipeline` from the repository root in the activated environment. This loads train and validation only. See [the term weights](../src/features.py) and Section 6 of the notebook.

The vocabulary has 2,161 tokens from 1,596 responses and 56 distinct references in training. Raw counts use smoothed IDF and L2 normalization. Cosine is the row-wise dot product. The exploratory rule multiplies cosine by five without rounding. A zero vector is flagged for review and scored as zero in this experiment.

Training walkthrough E11.Q02.A08 gives 0.962510 cosine and 4.8125/5 versus a human 5. On 311 validation responses the mean prediction was 1.556 versus 4.268 for humans.

| Method | MAE | RMSE | Pearson r |
| --- | ---: | ---: | ---: |
| Five times TF-IDF cosine | 2.7149 | 2.9267 | 0.4726 |
| Constant training mean (4.1767) | 0.8835 | 1.0698 | Undefined |

[Metrics](../reports/tfidf_metrics.csv) and [row-level results](../reports/tfidf_validation.csv) refer to validation only. All vectors contained known terms, but 33 pairs had no shared vocabulary. In E11.Q03.A13 the correct response used 'constructor' while the reference used 'constructors'. With no identical terms, the model returned zero despite a human five. Direct scaling systematically underestimates grades on this split. Step 6 compares both representations using the same calibration procedure.

## Step 6 | Frozen SBERT and Ridge

Run Section 7 of the notebook or `python -m src.semantic` after creating the CSV splits. The first run downloads the [official MiniLM ONNX weights and tokenizer](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) to models/ (about 91 MB). The encoder checks the pinned hashes in [config.yaml](../config.yaml) and runs locally on CPU. Later inference needs no network. Integration tests use these same files.

The [encoder](../src/encoder.py) independently encodes cleaned reference and student answers with the same weights, limiting each to 256 tokens including boundaries. It averages non-padding vectors and L2 normalizes the result. The [comparison](../src/semantic.py) fits a separate Ridge model per representation on 1,596 training pairs, using only cosine as input, with alpha fixed at 1. Clip all predictions to 0–5. Step 6 does not fine-tune the encoder or grade test answers.

Training example E11.Q02.A08 yields SBERT cosine 0.90845 and a Ridge prediction of 4.9638. See the [coefficients](../reports/ridge.json), [validation metrics](../reports/step6_metrics.csv) and [311 predictions](../reports/step6_validation.csv).

| Method | MAE | RMSE | Pearson r |
| --- | ---: | ---: | ---: |
| TF-IDF direct | 2.7149 | 2.9267 | 0.4726 |
| SBERT direct | 1.4305 | 1.6724 | 0.5199 |
| TF-IDF with Ridge | 0.7317 | 0.9409 | 0.4904 |
| SBERT with Ridge | 0.7329 | 0.9203 | 0.5223 |

Calibration accounts for much of the improvement. Neither representation wins across every metric. For the five validation responses graded at most one, SBERT with Ridge predicts 3.29 on average versus a human mean of 0.80. A cosine of zero still gets 2.74 points. The original split filter excluded “not answered” but missed “NO ANSWER” (E01.Q07.A25, predicted 2.84 vs human 0). Retain this case in all reported comparisons. Before deployment, evaluate an explicit non-response check separately and route uncertain cases to a human.

## Step 7 | Hybrid grading and validation error analysis

Run `python -m src.improvements` after the notebook has created the splits. This command uses train and validation only. Section 8 also generates the figure and the diagnostic examples. Use [the implementation](../src/improvements.py) and [saved coefficients](../reports/step7_model.json) to reproduce a single grade from the repository root.

```python
import json
from src.encoder import ROOT, SentenceEncoder
from src.improvements import grade

params = json.loads((ROOT / "reports/step7_model.json").read_text())["params"]
encoder = SentenceEncoder()
print(grade(encoder, params, "Private and public.", "Public<br>Private"))
```

Expected grade 5.0 after clipping, cosine about 0.9084, length ratio 2/3, full lemma coverage and no negation mismatch. Explicit non-responses get zero before inference. The rule was designed after seeing a validation failure. Report its effect separately.

![Step 7 validation comparisons](../reports/step7_comparison.png)

We selected the lowest overall validation MAE among seven guarded variants. The hybrid adds capped length ratio, keyword recall after English lemmatization with [simplemma](https://pypi.org/project/simplemma/) and a binary negation mismatch to SBERT cosine. Only keyword recall removes function words. The encoder still receives complete cleaned answers. All regressions use alpha 1. The 311 examples include one explicit non-response. MAE dropped from 0.73285 to 0.71087. Excluding the placeholder, it fell from 0.72605 to 0.71316. Six of ten questions improved. The simpler lemma variant has better RMSE and Pearson correlation.

[Method metrics](../reports/step7_metrics.csv) | [Errors by ID](../reports/step7_errors.csv) | [Grade bands](../reports/step7_bands.csv) | [Questions](../reports/step7_questions.csv)

In the errors file, error is predicted minus human grade. Positive gain means lower absolute error than Step 6. The four substantive low-grade answers all concern the same question. Weighting lowered their MAE to 1.62 but increased overall MAE to 0.83. The hybrid overgrades contradictions such as E10.Q03.A07 (4.46 vs 2). Its mismatch coefficient is slightly positive and it cannot localize the scope of negation. Use human review. The validation results inform selection and are not a final estimate of generalization.

## Step 8 | Final evaluation on unseen questions

Run `python -m src.final_evaluation` after creating the original splits, or run notebook Section 9 to include the diagnostic, worked example and figure. The [evaluation code](../src/final_evaluation.py) checks the [frozen specification](../frozen_step8.json), split checksum and disjoint IDs, normalized texts and token sequences. TF-IDF vocabulary and the mean use training only. The comparison reuses the learned weights from training without fitting on validation or test. The 353 held-out answers cover 13 question texts. These checks do not exclude semantic paraphrases.

| Method | MAE | RMSE | Pearson r |
| --- | ---: | ---: | ---: |
| Training mean | 0.8384 | 1.0104 | Undefined |
| TF-IDF cosine times five | 3.0225 | 3.2590 | 0.3996 |
| TF-IDF + Ridge | 0.7607 | 0.9405 | 0.4117 |
| SBERT cosine times five | 1.8125 | 2.1055 | 0.4544 |
| SBERT + Ridge | 0.7836 | 0.9564 | 0.4548 |
| SBERT + Ridge and non-response rule | 0.7836 | 0.9564 | 0.4548 |
| SBERT + lemma coverage + Ridge | 0.7581 | 0.9298 | 0.4914 |
| Selected hybrid | 0.7533 | 0.9286 | 0.4872 |

No non-response marker triggered the rule. The hybrid's MAE fell 3.86% relative to SBERT + Ridge. The hybrid had a lower MAE on 6 of 13 prompts. Of 353 predictions, 255 were within one grade point inclusive. The hybrid overestimated all 58 answers graded at most 3. A high intercept can award substantial credit to an off-topic answer (E07.Q05.A00, 0.5 vs 3.29). Concise mathematical responses can receive too little credit (E12.Q10.A11, 5 vs 3.16). A grader should review these cases.

**Post-hoc check.** A constant training median of 4.5 achieved MAE 0.7110 and RMSE 1.0238. It beats the hybrid on MAE but cannot distinguish students. There were 179 perfect grades. This comparison was added after seeing the test results and did not change the selected model. No further model selection should use this test split.

![Test metrics and grade calibration](../reports/step8_final.png)

[Locked comparison](../reports/step8_metrics.csv) | [Predictions by ID](../reports/step8_predictions.csv) | [Grade bands](../reports/step8_bands.csv) | [Questions](../reports/step8_questions.csv) | [Later median check](../reports/step8_post_hoc.csv)
