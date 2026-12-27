# Live demonstration

[Setup instructions](../README.md#quick-start) · [Grading code](../src/live.py)

After installing the requirements in the README, double-click [Start-Demo.cmd](../Start-Demo.cmd) on Windows. Alternatively run this command from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python -m streamlit run app.py
```

Open [GradeLens](http://127.0.0.1:8501/) on the same computer. On a fresh machine the first run needs network access to cache the two verified MiniLM files. The optional TF-IDF comparison uses data/train.csv, so run `python -m src.prepare_data` before presenting to enable all eight panels. Run locally once before the discussion. The app uses CPU inference. Closing the browser ends that session. Use Ctrl+C in the launching terminal to stop a foreground server.

1. Rehearse **Access specifiers**. The cleaned student answer is “Public Private”. Inspect WordPiece IDs and masks, the 2 × 6 × 384 encoder output and two unit vectors. Cosine is about 0.9084. The four Ridge features yield 5.00 after clipping.
2. For the first live case, select **New answer**. Ask for a new English question, reference and student response. Predict a score aloud, enter it in **Expected grade** and select **Grade answer**. The question is for the reviewer. The expected grade is only used to show the difference. Predictions use the reference and student answers.
3. For a second case, ask the TA to change the meaning while preserving vocabulary. Compare the expected and predicted grades. In the synthetic **Negation challenge**, the opposite answer scores about 4.24 despite a review warning. The detector checks negation cues and cannot resolve their scope. Explain the high intercept and shared terms. The warning does not change the frozen score.
4. Expand **NLP pipeline** rows to inspect both texts, tokenization, pooling, embeddings, cosine, lexical features, Ridge contributions and a separate TF-IDF baseline. The diagrams show the actual pooled vectors. Per-head attention matrices are not exposed. Blank answers and explicit non-responses skip the model and receive 0.
5. **History** retains up to ten manual runs in the current session. **Export trace** saves a JSON file with the entered text and intermediate values. Avoid entering names or IDs, and keep private examples out of Git. **Test results** shows the held-out comparison.

The examples are rehearsal aids. Use two previously unseen cases during the discussion. The model was evaluated on English computer science answers and requires a human reviewer.
