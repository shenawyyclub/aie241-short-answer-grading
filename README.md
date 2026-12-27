![GradeLens · Automated short answer grading](docs/gradelens.svg)

[Quick start](#quick-start) · [Live demo](docs/live-demo.md) · [Executed notebook](notebooks/main_experiments.ipynb) · [Experiments](docs/experiments.md) · [Test results](#test-results)

# GradeLens

**Can a model estimate a student's score on a question it has never seen?** GradeLens compares an English short answer with an instructor reference and estimates a grade from 0 to 5. The Streamlit app shows how each feature contributes to the prediction. The experiments use computer science questions from Mohler ASAG.

**AIE241 · Natural Language Processing**
Ahmed Elsayed (team lead) · Helmy Nasr · Moataz Ahmed Salama

## Quick start

Use Python 3.14 and Git. The following commands run in Windows PowerShell. The first run needs internet access for dependencies and verified MiniLM files (about 91 MB). Inference runs locally on CPU.

```powershell
git clone https://github.com/shenawyyclub/aie241-short-answer-grading.git
cd aie241-short-answer-grading
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m src.demo
```

The example compares the reference **Private and public.** with the student response `Public<br>Private`. The expected output, allowing for small floating-point differences, is

```text
Cleaned response: Public Private
cosine: 0.9084
length_ratio: 0.6667
lemma_coverage: 1.0000
negation_mismatch: 0.0000
Predicted grade: 5.00 / 5
```

Try a custom pair with `--reference "A node with no children." --answer "A leaf has children."` after `-m src.demo`. This example exposes a known weakness with negation.

### Run the interactive demo

```powershell
.\.venv\Scripts\python -m src.prepare_data
.\.venv\Scripts\python -m streamlit run app.py
```

Open [127.0.0.1:8501](http://127.0.0.1:8501/). Select **New answer**, enter a question, a reference and a student response, then click **Grade answer**. Expand **NLP pipeline** to inspect the intermediate values. The question and optional expected score provide context for the reviewer. Only the answer pair goes into the model.

On subsequent runs, double-click [Start-Demo.cmd](Start-Demo.cmd) on Windows. Stop the server with Ctrl+C in its terminal. The main prediction works without the dataset. Preparing the data enables the training-based TF-IDF comparison. See the [live walkthrough](docs/live-demo.md) for rehearsal cases and trace exports.

## How scoring works

| Stage | Operation | Code |
| --- | --- | --- |
| 1 · Clean | Decode HTML and normalize spacing. Explicit non-responses get zero. | [Preprocessing](src/preprocess.py) |
| 2 · Encode | Use the same frozen MiniLM encoder on both texts. Pool non-padding tokens and normalize two 384-dimensional vectors. | [SBERT on ONNX](src/encoder.py) |
| 3 · Compare | Compute cosine similarity, capped length ratio, reference lemma coverage and a negation mismatch flag. | [Features](src/improvements.py) |
| 4 · Predict | Add the Ridge intercept and weighted features, then clip the score to 0–5. | [Frozen weights](frozen_step8.json) |
| 5 · Review | Display contributions and warnings alongside a separate lexical baseline. | [Trace](src/live.py) · [TF-IDF](src/features.py) |

For the quick-start example the four features produce a raw score around **5.27**. Clipping gives **5.00**. Contrast this with direct TF-IDF scaling, where cosine 0.9625 gives **4.81**. The final prediction uses a learned mapping from features to grades.

## Test results

We selected the hybrid by validation MAE and froze the comparison before testing on **353 responses across 13 unseen prompts**. MAE and RMSE are measured in grade points. Lower values indicate smaller errors. Pearson *r* measures linear association.

| Method | MAE ↓ | RMSE ↓ | Pearson *r* ↑ |
| --- | ---: | ---: | ---: |
| Training mean | 0.8384 | 1.0104 | Undefined |
| TF-IDF cosine × 5 | 3.0225 | 3.2590 | 0.3996 |
| TF-IDF + Ridge | 0.7607 | 0.9405 | 0.4117 |
| SBERT + Ridge | 0.7836 | 0.9564 | 0.4548 |
| SBERT + lemma coverage + Ridge | 0.7581 | 0.9298 | **0.4914** |
| **Selected hybrid** | **0.7533** | **0.9286** | 0.4872 |

**Where it fails.** The hybrid was within one point on 255 of 353 answers, yet overestimated all 58 responses with human scores at or below 3. Answers that reverse the meaning of the reference can still receive high scores. Human review is essential.

**Additional check after evaluation.** A [constant training median](reports/step8_post_hoc.csv) of 4.5 achieved a lower MAE of 0.7110 and a higher RMSE of 1.0238. It gives everyone the same grade. The test set contains 179 perfect scores, so aggregate MAE alone can hide poor discrimination.

![Held-out comparison and calibration by grade](reports/step8_final.png)

[All eight methods](reports/step8_metrics.csv) · [Predictions](reports/step8_predictions.csv) · [Grade bands](reports/step8_bands.csv) · [Per-question errors](reports/step8_questions.csv)

## Data and reproducibility

The [data preparation command](src/prepare_data.py) fetches the [pinned Mohler ASAG Parquet file](https://huggingface.co/datasets/nkazi/MohlerASAG/resolve/dac06732b42d01a5169f543f6d272f1476cced3e/data/raw-oe-00001.parquet), verifies SHA-256 and reconstructs the [split manifest](reports/splits.csv) locally. The target is `score_avg`. The [notebook](notebooks/main_experiments.ipynb) shows how the split was created from 2,273 rows after excluding 13 literal non-responses.

| Partition | Responses | Distinct prompts | Purpose |
| --- | ---: | ---: | --- |
| Train | 1,596 | 56 | Fit vocabulary and regressions |
| Validation | 311 | 10 | Compare features and select the model |
| Test | 353 | 13 | Evaluate the frozen model |

The split checks isolate normalized prompts, reference answers and student answers across partitions within each field. They cannot rule out every paraphrase. [config.yaml](config.yaml) pins the encoder revision, hashes, token limit, batch size and Ridge penalty. [requirements.txt](requirements.txt) pins the direct dependencies.

Run the following from the repository root after setup. The final command re-executes the full notebook, regenerates data and reports, and saves a separate local `notebooks/main_experiments_rerun.ipynb`. Run it in a clean clone to preserve any local report edits.

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m src.final_evaluation
.\.venv\Scripts\python reproduce.py
```

The [test suite](tests/) covers preprocessing, model comparisons, split integrity, frozen predictions and Streamlit interactions. To inspect each stage separately, follow the [experiment guide](docs/experiments.md). You can also select the project environment in VS Code and run all notebook cells.

## Credits and disclosure

- Michael Mohler, Razvan Bunescu and Rada Mihalcea (2011). [Learning to Grade Short Answer Questions using Semantic Similarity Measures and Dependency Graph Alignments](https://aclanthology.org/P11-1076/).
- [MohlerASAG conversion by nkazi](https://huggingface.co/datasets/nkazi/MohlerASAG), listed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [sample](data/sample_data.csv) selects ten training responses and renames the reference and score columns. The split assignments are project-specific.
- [Sentence Transformers · all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) provides the pretrained encoder and tokenizer. The project uses frozen weights.
- **AI assistance** — ChatGPT assisted with repository setup, the data audit and split, preprocessing, TF-IDF and SBERT implementations, Ridge experiments, error analysis, evaluation, the Streamlit app, testing and documentation.
