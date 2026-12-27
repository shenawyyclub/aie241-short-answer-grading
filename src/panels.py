"""HTML views for the local demo. Escape all user-provided strings."""
from html import escape
import math

LABELS = ("Reference", "Student")
ICONS = {
    "edit": '<path d="M12 5H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-7M17 3l4 4m-12 8 4-1L22 5l-4-4-9 9z"/>',
    "flow": '<rect x="3" y="3" width="7" height="6" rx="1"/><rect x="14" y="15" width="7" height="6" rx="1"/><path d="M6.5 9v7q0 2 2 2H14M11 15l3 3-3 3"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.2"/>',
    "bars": '<path d="M4 19v-5m5 5V8m6 11V4m5 15V9"/>',
}
BRAND = """<div class="gl-brand"><svg width="36" height="36" viewBox="0 0 40 40">
<rect width="40" height="40" rx="12" fill="#2e59e0"/>
<path fill="#91e9e3" d="M7 24L20 17L33 24L20 32Z"/>
<path fill="#fff" stroke="#2e59e0" stroke-width="2" d="M5 16L20 7L35 16L20 25Z"/>
<path d="M15 15.5l3.4 3.4 6-6" stroke="#2e59e0" fill="none" stroke-width="2.4" stroke-linecap="round"/>
</svg>GradeLens<small>AIE241</small></div>"""


def icon(name):
    return f'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>'


def title(name, label):
    return f'<div class="gl-name"><span class="gl-icon">{icon(name)}</span>{label}</div>'


def wave():
    curves = []
    for i in range(32):
        shade = "#61ebeb" if i < 13 else "#719fff"
        curves.append(f'<path d="M-18 {137+i} C68 {109+2*i} 57 {25+i} 135 {46+2*i} S212 {148-4*i} 291 {40+i*3}" stroke="{shade}" opacity="{.28+.4*math.sin(i/10)**2:.2f}"/>')
    return '<svg class="gl-wave" viewBox="0 0 290 170" preserveAspectRatio="none" fill="none" stroke-width=".85" aria-hidden="true">' + "".join(curves) + "</svg>"


def result_panel(run):
    if run is None:
        return f'<div class="gl-empty"><span class="gl-icon">{icon("bars")}</span><div class="gl-name">Ready to grade</div><div class="gl-muted">Enter both answers, then select Grade answer to see the prediction and pipeline.</div></div>'
    grade, expected = run["grade"], run["expected"]
    compare = '<span>No expected grade entered</span>'
    if expected is not None:
        compare = f'<span>Expected <b>{expected:.2f}</b></span><span>Difference <b>{grade-expected:+.2f}</b></span>'
    panel = f'<div class="gl-hero">{wave()}<div class="gl-eye">Predicted grade</div><div class="gl-score">{grade:.2f} <small>/ 5</small></div><div class="gl-kpis">{compare}</div></div>'
    panel += '<div class="gl-signals"><div class="gl-top"><div class="gl-name">Scoring signals</div><span class="gl-pill">Hybrid Ridge</span></div>'
    if run["skipped"]:
        panel += '<div class="gl-muted">The response rule returned zero before encoding. No embeddings or regression features were computed.</div>'
    else:
        f = run["features"]
        for k,label in [("cosine","Semantic similarity"),("lemma_coverage","Keyword coverage"),("length_ratio","Length ratio")]:
            number = f[k]
            panel += f'<div class="gl-signal"><span>{label}</span><div class="gl-bar"><div class="gl-fill" style="width:{max(0,number)*100:.2f}%"></div></div><span class="gl-val">{number:.1%}</span></div>'
        badge = '<span class="gl-warn">Mismatch</span>' if f["negation_mismatch"] else '<span class="gl-ok">No mismatch</span>'
        panel += f'<div class="gl-flag">Negation check {badge}</div>'
    note = " ".join(run["warnings"]) or "Review before assigning a grade. The model can overestimate weak answers."
    css = "gl-alert" if run["warnings"] else ""
    return panel + f'</div><div class="gl-note {css}">{icon("info")}<span>{escape(note)}</span></div>'


def table(headers, rows, chosen=""):
    def line(row, tag):
        cls = ' class="chosen"' if row[0] == chosen else ""
        return f'<tr{cls}>' + "".join(f'<{tag}>{escape(str(v))}</{tag}>' for v in row) + "</tr>"
    return '<div class="gl-scroll"><table><thead>' + line(headers, "th") + '</thead><tbody>' + "".join(line(r,"td") for r in rows) + "</tbody></table></div>"


def pair(parts):
    return '<div class="gl-pair">' + "".join(f'<div class="gl-sample"><span class="gl-eye">{label}</span>{part}</div>' for label,part in zip(LABELS,parts)) + '</div>'


def chips(values):
    return "".join(f'<span class="gl-tok">{escape(str(t))}</span>' for t in values) or "—"


def mono(text):
    return f'<div class="gl-mono">{escape(str(text))}</div>'


def vector(values):
    paths = []
    scale = 22 / max(max(map(abs, values)), 1e-8)
    for x,v in enumerate(values):
        color = "#245be2" if v>=0 else "#0a9786"
        paths.append(f'<path d="M{x} 24 v{-v*scale:.3f}" stroke="{color}" stroke-width=".8"/>')
    return '<svg class="gl-vector" viewBox="0 0 384 48">' + "".join(paths) + '</svg>'


def sections(run):
    panels = []
    def add(label, hint, content):
        idx = len(panels)+1
        panels.append(f'<details class="gl-detail"><summary><span class="gl-num">{idx:02d}</span><strong>{label}</strong><small>{hint}</small></summary><div class="gl-content">{content}</div></details>')
    add("Text cleaning", "Raw → normalized", "Replace HTML line breaks, decode entities, normalize quotes and collapse whitespace. Preserve sentence case." +
        pair([f"<b>Original</b>{mono(raw)}<b>Cleaned</b>{mono(clean)}" for raw,clean in zip(run["raw"],run["cleaned"])]))
    if run["skipped"]:
        add("Non-response check", "0.00 / 5", "The student response was blank or an explicit non-response. The remaining stages were skipped.")
        return "".join(panels)
    ds, x = run["details"], run["features"]
    lengths = [sum(d["mask"]) for d in ds]
    add("WordPiece tokenization", f'{lengths[0]} reference · {lengths[1]} student tokens',
        "The tokenizer adds [CLS] and [SEP]. The attention mask excludes [PAD] positions from pooling." +
        pair([chips(d["tokens"]) + "<br><b>Token IDs</b>" + mono(d["ids"]) + "<b>Attention mask</b>" + mono(d["mask"]) for d in ds]))
    shape = " × ".join(map(str,run["shape"]))
    add("Transformer encoder", "MiniLM · 6 layers",
        "Both answers use the same frozen encoder independently. In each of six layers, 12 attention heads use query–key similarity to weight values within the answer. The encoder returns one contextual vector per token position." +
        mono(f'Input IDs: 2 × {run["shape"][1]}   →   Contextual vectors: {shape}') +
        "The question provides context for the reviewer. The model only sees the reference and student answers.")
    add("Mean pooling & normalization", "2 × 384",
        "Average vectors where the mask is 1, then divide by the L2 norm. Each plot shows 384 coordinates, scaled per answer. Blue is positive, teal is negative. The first eight values are listed below." +
        pair([vector(d["embedding"])+mono(", ".join(f"{v:.5f}" for v in d["embedding"][:8]))+f'Norm: {d["norm"]:.5f} · {sum(d["mask"])} active positions' for d in ds]))
    add("Cosine similarity", f'{x["cosine"]:.4f}',
        "For normalized vectors, add the 384 products of matching coordinates. This measures semantic similarity, not confidence or factual correctness." +
        mono("cosine = " + " + ".join(f"({a*b:.6f})" for a,b in list(zip(ds[0]["embedding"],ds[1]["embedding"]))[:3]) + f' + … = {x["cosine"]:.6f}'))
    r,a = [set(d["lemmas"]) for d in ds]
    add("Lexical features", "Length · coverage · negation",
        "The lexical branch tokenizes the cleaned answers separately. Only keyword coverage removes common function words and reduces word forms to lemmas." +
        pair([f'<b>{len(d["lexical"])} lexical tokens</b><br>'+chips(d["lexical"])+"<br><b>Keyword lemmas</b><br>"+chips(d["lemmas"]) for d in ds])+
        "<br><b>Shared lemmas</b> "+chips(sorted(r&a))+"<br><b>Unmatched reference lemmas</b> "+chips(sorted(r-a))+
        mono(f'Coverage = {len(r&a)} of {len(r)} → {x["lemma_coverage"]:.4f}   |   Length = min({len(ds[1]["lexical"])}/{len(ds[0]["lexical"])}, 1) = {x["length_ratio"]:.4f}')+
        f'Negation mismatch = {x["negation_mismatch"]}. This flag tests whether only one answer contains a negation cue. It cannot determine its scope.')
    terms = [["Intercept","—","—", f'{run["parameters"]["intercept"]:.5f}']]
    names = {"cosine":"Semantic similarity","length_ratio":"Length ratio","lemma_coverage":"Lemma coverage","negation_mismatch":"Negation mismatch"}
    for k,w in run["parameters"]["weights"].items():
        terms.append([names[k], f"{x[k]:.5f}", f"{w:.5f}", f'{run["contributions"][k]:+.5f}'])
    add("Ridge regression", f'{run["grade"]:.2f} / 5',
        "Multiply each feature by its learned weight and add the intercept. Clip the sum to the 0–5 scale. The expected grade never enters the calculation."+
        table(["Term","Value","Weight","Contribution"], terms) +
        mono(f'clip({run["before_clip"]:.6f}, 0, 5) = {run["grade"]:.6f} → {run["grade"]:.2f} / 5') +
        "A positive intercept can award excess credit. Negation mismatch is a small positive term in this fit and does not reliably penalize a contradiction.")
    if "baseline" in run:
        b = run["baseline"]
        terms = [[t["token"], *[f'{t[k]:.5f}' for k in ("idf","reference_weight","student_weight","product")]] for t in b["terms"][:20]]
        add("Compare with TF-IDF", f'Baseline · {b["direct"]:.2f} / 5',
            f'This independent baseline uses {b["dimension"]:,} terms learned on training text. The table shows up to 20 active terms, sorted by contribution. The baseline does not feed the hybrid.' +
            table(["Term","IDF","Reference","Student","Product"],terms) +
            mono(f'Cosine = {b["cosine"]:.5f}   |   × 5 = {b["direct"]:.3f}   |   TF-IDF + Ridge = {b["ridge"]:.3f}'))
    return "".join(panels)
