"""GradeLens • run from the repo root with python -m streamlit run app.py"""
import json
import base64
import re
from html import escape

import pandas as pd
import streamlit as st

from src.encoder import ROOT, SentenceEncoder
from src.features import fit_tfidf
from src.live import examples, explain
from src.panels import BRAND, result_panel, sections, table, title
from src.preprocess import clean_text


st.set_page_config(page_title="GradeLens · Short answer grader", layout="wide", page_icon=":material/layers:")
st.html(ROOT / "src/studio.css")
def render(markup):
    """Convert our generated SVG diagrams into images supported by st.html."""
    def image(match):
        svg = match.group().replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
        svg = svg.replace("currentColor", "#315ce5")
        target = "gl-vector" if "gl-vector" in svg else "gl-wave" if "gl-wave" in svg else "gl-symbol"
        data = base64.b64encode(svg.encode()).decode("ascii")
        return f'<img class="{target}" alt="" src="data:image/svg+xml;base64,{data}">'
    return re.sub(r"<svg .*?</svg>", image, markup, flags=re.S)


presets = examples()
state = st.session_state
fields = ("question", "reference", "student", "expected")


@st.cache_resource(show_spinner=False)
def load_encoder():
    return SentenceEncoder()


@st.cache_resource(show_spinner=False)
def load_baseline():
    path = ROOT / "data/train.csv"
    if path.is_file():
        return fit_tfidf(pd.read_csv(path, keep_default_na=False))
    return None


def load_case(name=None):
    name = name or state.case
    if state.get("case") != name:
        state.case = name
    state.record = presets[name]
    for k, v in zip(fields, state.record):
        state[k] = v
    state.result = None
    state.autorun = name != "Custom answer"


def changed():
    state.result = None
    state.autorun = False
    if state.case != "Custom answer":
        state.case = "Custom answer"


if "record" not in state:
    state.history = []
    load_case("Prototype program")
else:
    # Widgets inside a dialog or a refreshed page may need restoring.
    for key, value in zip(fields, state.record):
        if key not in state:
            state[key] = value


@st.dialog("Test results", width="large")
def report():
    st.caption("Mohler ASAG 2011  /  353 held-out responses  /  13 unseen question texts")
    metrics = pd.read_csv(ROOT / "reports/step8_metrics.csv", index_col=0)
    labels = ["Training mean","TF-IDF × 5","TF-IDF + Ridge","SBERT × 5","SBERT + Ridge",
              "SBERT + response rule","SBERT + lemma coverage","Hybrid Ridge"]
    rows = []
    for label, (_, row) in zip(labels, metrics.iterrows()):
        rows.append([label, f"{row.MAE:.4f}", f"{row.RMSE:.4f}",
                     "—" if pd.isna(row.Pearson_r) else f"{row.Pearson_r:.4f}"])
    st.html(table(["Method","MAE ↓","RMSE ↓","Pearson ↑"], rows, "Hybrid Ridge"))
    st.write("The hybrid was within one point of the human grade for 255 of 353 responses. It overestimated all 58 responses graded 3 or below.")
    st.caption("A later diagnostic using a constant score of 4.5 achieved MAE 0.7110. This beats the hybrid on MAE but cannot rank answers.")
    st.image(str(ROOT / "reports/step8_final.png"))
    st.download_button("Download test metrics", (ROOT / "reports/step8_metrics.csv").read_bytes(),
                       "test_metrics.csv", "text/csv", on_click="ignore")


@st.dialog("Session history", width="large")
def history():
    st.caption("Last 10 manual grading runs in this tab. Preset previews are excluded.")
    if not state.history:
        st.info("Select Grade answer to record a prediction here.")
        return
    for i, item in enumerate(state.history[::-1]):
        target = item["expected"]
        caption = "No expected grade" if target is None else f"Expected {target:.2f}  ·  Difference {item['grade']-target:+.2f}"
        st.html(f'<div class="gl-top"><b>{escape(item["question"] or "Untitled question")}</b><b>{item["grade"]:.2f} / 5</b></div><div class="gl-muted">{escape(item["raw"][1]) or "(Blank)"}<br>{caption}</div>')
        if st.button("Restore run", key=f"restore_{i}", icon=":material/history:"):
            state.restore = item
            st.rerun()
        st.divider()
    if st.button("Clear session history", icon=":material/delete_outline:"):
        state.history = []
        st.rerun()


if "restore" in state:
    run = state.pop("restore")
    state.record = (run["question"], *run["raw"], run["expected"])
    state.case = "Custom answer"
    for k, v in zip(fields, state.record):
        state[k] = v
    state.result = run
    state.autorun = False

with st.container(key="mast"):
    brand, status, test_button, history_button = st.columns([5, 1.65, 1.65, 1.35], vertical_alignment="center", gap="small")
    brand.html(render(BRAND))
    status.html('<div class="gl-status"><i></i>Local inference</div>')
    if test_button.button("Test results", icon=":material/bar_chart:", width="stretch"):
        report()
    if history_button.button("History", icon=":material/history:", width="stretch"):
        history()

with st.container(key="head"):
    intro, options, new = st.columns([5,2.35,1.55], vertical_alignment="center",gap="small")
    intro.html('<div class="gl-title" role="heading" aria-level="1">Short answer grader</div><div class="gl-muted">Compare a student answer with a reference and inspect each scoring step.</div>')
    options.selectbox("Load example", list(presets), key="case", on_change=load_case,
                      label_visibility="collapsed", filter_mode=None)
    new.button("New answer", icon=":material/add:", on_click=load_case, args=("Custom answer",),width="stretch")

left, right = st.columns([1.14, 1], gap="medium")
with left, st.container(key="inputs",gap="small"):
    source = "Live input" if state.case == "Custom answer" else ("Demo case" if state.case in ["Negation challenge","No response"] else "Mohler sample")
    st.html(render(f'<div class="gl-top">{title("edit","Answer inputs")}<span class="gl-pill">{source}</span></div>'))
    question = st.text_input("Question", key="question", placeholder="Enter the question for context", on_change=changed,
                             help="The question is shown to the reviewer. Only the two answers enter the model.")
    reference = st.text_area("Reference answer", key="reference", height=91,
                             placeholder="What should a correct answer include?",on_change=changed)
    student = st.text_area("Student answer", key="student",height=104,
                           placeholder="Paste a response or leave blank for a non-response.",on_change=changed)
    estimate, action = st.columns([1,1.35],vertical_alignment="bottom",gap="medium")
    expected = estimate.number_input("Expected grade (optional)", min_value=0.0, max_value=5.0,
                                     step=0.5, value=None, format="%.2f", key="expected",
                                     placeholder="0 – 5", on_change=changed,
                                     help="Used for comparison only. Enter your estimate before grading.")
    submit = action.button("Grade answer",icon=":material/arrow_forward:",icon_position="right",
                           type="primary",width="stretch")
    state.record = (question, reference, student, expected)

with right, st.container(key="result",gap=None):
    if submit or state.autorun:
        state.autorun = False
        state.result = None
        try:
            if not clean_text(reference):
                raise ValueError("Enter a reference answer first.")
            with st.spinner("Preparing the local model and scoring the answer…"):
                result = explain(load_encoder(), load_baseline(), reference, student)
            state.result = dict(result, question=question, expected=expected)
            if submit:
                state.history = (state.history + [state.result])[-10:]
        except ValueError as exc:
            st.error(str(exc))
        except Exception:
            st.error("Could not load or run the local model. Check the model files and environment, then retry.")
    st.html(render(result_panel(state.result)))

if state.result is not None:
    with st.container(key="trace",gap="small"):
        heading, export = st.columns([3,1],vertical_alignment="center")
        heading.html(render(title("flow","NLP pipeline")))
        export.download_button("Export trace", json.dumps(state.result, indent=2, ensure_ascii=False),
                               "gradelens_trace.json", "application/json", icon=":material/download:",
                               width="stretch",on_click="ignore")
        st.html(render(sections(state.result)))
        if "baseline" not in state.result and not state.result["skipped"]:
            st.caption("TF-IDF comparison requires the training CSV. Run the notebook’s data split and restart the app.")
st.html('<div class="gl-bottom"><span>GradeLens  ·  AIE241 Natural Language Processing</span><span>English  /  all-MiniLM-L6-v2  /  CPU</span></div>')
