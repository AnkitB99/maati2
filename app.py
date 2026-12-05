"""
app.py - Streamlit dashboard (Input + Presentation layers).

Run:  streamlit run app.py
"""

import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import soil_core as sc
import train_model as tm
from predictor import load_model, predict

# Vercel's Python entrypoint detector requires a top-level callable named
# ``app``, ``application`` or ``handler``. Streamlit remains the UI runtime;
# this WSGI callable gives deployments that inspect app.py a valid entrypoint
# and explains how to run the dashboard if invoked as a regular HTTP function.
def app(environ, start_response):
    body = ("This project is a Streamlit application. Start it with "
            "`streamlit run app.py`.").encode("utf-8")
    start_response("200 OK", [("Content-Type", "text/plain; charset=utf-8"),
                               ("Content-Length", str(len(body)))])
    return [body]

HISTORY_PATH = Path(__file__).resolve().parent / "data" / "report_history.csv"
CAT_COLOR = {"Poor": "#c0392b", "Moderate": "#e0a100", "Good": "#2e8b3d"}

st.set_page_config(page_title="AI Soil Health Monitoring System", page_icon="🌱", layout="wide")


@st.cache_resource(show_spinner="Loading model (trains on first run)...")
def get_bundle():
    return load_model()


def load_metrics():
    if tm.METRICS_PATH.exists():
        return json.loads(tm.METRICS_PATH.read_text())
    return None


def save_history(rec, category):
    row = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **rec, "category": category}
    HISTORY_PATH.parent.mkdir(exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(HISTORY_PATH, mode="a", header=not HISTORY_PATH.exists(), index=False)


def gauge_chart(rec):
    """Bar chart of per-parameter suitability (0-100%)."""
    scores = sc.sub_scores(rec)
    labels = ["pH", "Moisture", "N", "P", "K"]
    vals = [scores[k] * 100 for k in sc.FEATURES]
    colors = ["#2e8b3d" if v >= 75 else "#e0a100" if v >= 45 else "#c0392b" for v in vals]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.bar(labels, vals, color=colors)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Suitability (%)")
    ax.set_title("Parameter suitability")
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.0f}", ha="center", fontsize=9)
    fig.tight_layout()
    return fig


def prob_chart(probs):
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.barh(list(probs), [p * 100 for p in probs.values()],
            color=[CAT_COLOR[c] for c in probs])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Model confidence (%)")
    ax.set_title("Class probabilities")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
st.title("🌱 AI Soil Health Monitoring System")
st.caption("Zeal College of Engineering & Research · Dept. of AIML · Mini Project (PBL) · Group 1")
st.info(sc.DISCLAIMER)

tab_analyse, tab_perf, tab_hist, tab_about = st.tabs(
    ["🔍 Analyse soil", "📊 Model performance", "🗂 Report history", "ℹ️ About"])

# ------------------------------- Analyse ----------------------------------- #
with tab_analyse:
    left, right = st.columns([1, 2], gap="large")

    with left:
        st.subheader("Soil values")
        choice = st.selectbox("Load a sample record (optional)",
                              ["— enter manually —"] + list(sc.SAMPLE_RECORDS))
        base = sc.SAMPLE_RECORDS.get(choice, {f: sc.FEATURE_INFO[f][4] for f in sc.FEATURES})

        with st.form("soil_form"):
            vals = {}
            for f in sc.FEATURES:
                label, unit, lo, hi, _ = sc.FEATURE_INFO[f]
                step = 0.1 if f == "pH" else 1.0
                vals[f] = st.number_input(
                    f"{label}{' (' + unit + ')' if unit else ''}",
                    min_value=float(lo), max_value=float(hi),
                    value=float(base[f]), step=step,
                    key=f"{f}_{choice}")      # key changes with sample -> widget resets
            submitted = st.form_submit_button("Analyse soil", type="primary")

    with right:
        if not submitted:
            st.write("Enter values (or pick a sample) and press **Analyse soil**.")
        else:
            clean, errors, warnings = sc.validate_input(vals)
            if errors:
                for e in errors:
                    st.error(e)
            else:
                for w in warnings:
                    st.warning(w)
                category, probs = predict(get_bundle(), clean)
                save_history(clean, category)

                st.markdown(
                    f"<div style='padding:14px 18px;border-radius:10px;background:{CAT_COLOR[category]}22;"
                    f"border-left:8px solid {CAT_COLOR[category]}'>"
                    f"<span style='font-size:15px'>Predicted soil-health category</span><br>"
                    f"<span style='font-size:32px;font-weight:700;color:{CAT_COLOR[category]}'>{category}</span>"
                    f" <span style='font-size:14px'>(confidence {probs[category]*100:.0f}%)</span></div>",
                    unsafe_allow_html=True)

                st.markdown("#### Input summary")
                status = sc.parameter_status(clean)
                table = pd.DataFrame([{
                    "Parameter": sc.FEATURE_INFO[f][0],
                    "Value": f"{clean[f]:g} {sc.FEATURE_INFO[f][1]}".strip(),
                    "Status": status[f][0],
                    "Reference": status[f][1],
                } for f in sc.FEATURES])
                st.dataframe(table, hide_index=True)

                c1, c2 = st.columns(2)
                with c1:
                    st.pyplot(gauge_chart(clean))
                with c2:
                    st.pyplot(prob_chart(probs))

                st.markdown("#### Guidance")
                for t in sc.recommendations(clean, category):
                    st.markdown(f"- {t}")

                cs = sc.crop_suggestions(clean)
                st.markdown("#### Crops whose usual pH range fits (indicative)")
                st.write("**Suitable:** " + (", ".join(cs["suitable"]) or "none of the listed crops"))
                if cs["marginal"]:
                    st.write("**Marginal:** " + ", ".join(cs["marginal"]))

                report = sc.build_report(clean, category, probs)
                st.download_button("⬇️ Download report (.txt)", report,
                                   file_name="soil_report.txt", mime="text/plain")

# ------------------------------- Performance ------------------------------- #
with tab_perf:
    get_bundle()                       # make sure the model/metrics exist
    m = load_metrics()
    if not m:
        st.warning("No metrics found. Run `python train_model.py`.")
    else:
        st.subheader("Model evaluation (held-out test set)")
        st.caption(f"Dataset: **{m['dataset']}** · train rows {m['train_rows']} · test rows {m['test_rows']} · "
                   f"selected model: **{m['selected_model']}**")
        if m["dataset"] == "soil_data.csv":
            st.warning("The bundled dataset is SYNTHETIC (labels come from agronomic rules + noise). "
                       "These scores show the pipeline works; they are not real-world field accuracy.")
        comp = pd.DataFrame(m["comparison"]).rename(columns={
            "model": "Model", "accuracy": "Accuracy", "precision_macro": "Precision (macro)",
            "recall_macro": "Recall (macro)", "f1_macro": "F1 (macro)",
            "cv_f1_macro_5fold": "5-fold CV F1"})
        st.dataframe(comp.style.format({c: "{:.3f}" for c in comp.columns if c != "Model"}),
                     hide_index=True)

        pc = pd.DataFrame(m["per_class"]).T[["precision", "recall", "f1-score", "support"]]
        st.markdown("**Per-class metrics**")
        st.dataframe(pc.style.format({"precision": "{:.3f}", "recall": "{:.3f}",
                                      "f1-score": "{:.3f}", "support": "{:.0f}"}))
        a, b = st.columns(2)
        with a:
            if tm.CM_PATH.exists():
                st.image(str(tm.CM_PATH))
        with b:
            if tm.FI_PATH.exists():
                st.image(str(tm.FI_PATH))

# ------------------------------- History ----------------------------------- #
with tab_hist:
    st.subheader("Report history")
    if HISTORY_PATH.exists():
        h = pd.read_csv(HISTORY_PATH)
        st.dataframe(h.iloc[::-1], hide_index=True)
        st.download_button("⬇️ Download history (.csv)", h.to_csv(index=False),
                           file_name="report_history.csv", mime="text/csv")
        if st.button("Clear history"):
            HISTORY_PATH.unlink()
            st.rerun()
    else:
        st.write("No analyses yet.")

# ------------------------------- About ------------------------------------- #
with tab_about:
    st.subheader("How it works")
    st.markdown("""
1. **Input layer** – pH, moisture, N, P, K entered manually or loaded from a sample.
2. **Validation layer** – checks that values are present, numeric and within accepted ranges.
3. **Processing layer** – same imputation pipeline that was used during training.
4. **Prediction layer** – Random Forest (compared against a Logistic Regression baseline) predicts *Poor / Moderate / Good*.
5. **Recommendation layer** – cautious, rule-based guidance from measured values and standard rating classes
   (N: <280 / 280–560 / >560 kg/ha · P: <10 / 10–25 / >25 kg/ha · K: <120 / 120–280 / >280 kg/ha; pH optimum 6.0–7.5).
6. **Presentation layer** – this Streamlit dashboard with charts and a downloadable report.
""")
    st.markdown("**Team:** Sanskruti Mendhe (32) · Kunal Shewale (50) · Mohan Rathod (47) · "
                "Guide: Prof. Vyankatesh Shinde")
    st.warning(sc.DISCLAIMER)
