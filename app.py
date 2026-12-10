"""PIP-18: local demo of the frozen purchase-intent pipeline.

Launch from the repository root:  streamlit run app.py

All loading, validation and scoring lives in src/inference.py; this file only
lays out the page. Influence shown here is global (PIP-17), never per session.
"""

import altair as alt
import pandas as pd
import streamlit as st

from src.feature_sets import CODE_CATEGORICAL, PAGE_COUNTS
from src.inference import (
    OUTPUT_COLUMNS,
    ModelIntegrityError,
    PurchaseModel,
    model_specs,
    read_session_csv,
)
from src.split_data import ROOT

SAMPLE_PATH = ROOT / "data/sample/sample_sessions.csv"
INVALID_SAMPLE_PATH = ROOT / "data/sample/invalid_sessions.csv"

LABELS = {
    "Administrative": "Administrative pages viewed",
    "Administrative_Duration": "Time on administrative pages (s)",
    "Informational": "Informational pages viewed",
    "Informational_Duration": "Time on informational pages (s)",
    "ProductRelated": "Product pages viewed",
    "ProductRelated_Duration": "Time on product pages (s)",
    "BounceRates": "Bounce rate (0–1)",
    "ExitRates": "Exit rate (0–1)",
    "PageValues": "Page value",
    "SpecialDay": "Closeness to a special day (0–1)",
    "Month": "Month",
    "OperatingSystems": "Operating system code",
    "Browser": "Browser code",
    "Region": "Region code",
    "TrafficType": "Traffic type code",
    "VisitorType": "Visitor type",
    "Weekend": "Weekend session",
}


@st.cache_resource
def load_model(name: str) -> PurchaseModel:
    return PurchaseModel.load(name)


def show_report(report) -> None:
    for message in report.errors:
        st.error(message)
    for message in report.warnings:
        st.warning(message)
    for message in report.notes:
        st.info(message)


def session_form(model: PurchaseModel, start: dict) -> dict | None:
    """One widget per model input; PageValues appears only if the model uses it."""
    values = {}
    with st.form("session"):
        left, right = st.columns(2)
        for i, col in enumerate(model.inputs):
            box = left if i % 2 == 0 else right
            label, default = LABELS[col], start[col]
            if col in model.categories:
                options = model.categories[col]
                default = int(float(default)) if col in CODE_CATEGORICAL else str(default)
                values[col] = box.selectbox(label, options, index=options.index(default))
            elif col == "Weekend":
                values[col] = box.checkbox(label, value=str(default).lower() in ("true", "1"))
            elif col in PAGE_COUNTS:
                values[col] = box.number_input(label, min_value=0, step=1,
                                               value=int(float(default)))
            elif col in ("BounceRates", "ExitRates", "SpecialDay"):
                values[col] = box.number_input(label, min_value=0.0, max_value=1.0,
                                               value=float(default), format="%.6f")
            else:
                values[col] = box.number_input(label, min_value=0.0, value=float(default),
                                               format="%.4f")
        submitted = st.form_submit_button("Predict", type="primary")
    return values if submitted else None


def show_single_result(model: PurchaseModel, row: pd.Series) -> None:
    contract = model.contract
    probability = float(row["purchase_probability"])
    a, b, c = st.columns(3)
    a.metric(contract["probability"]["label"], f"{probability:.1%}")
    b.metric("Predicted class", row["predicted_class"].capitalize())
    c.metric("Decision threshold", f"{model.spec.threshold:.3f}")
    st.caption(
        f"{contract['probability']['caveat']} Predicted class is “purchase” when the "
        f"probability is at least the frozen threshold. Probabilities come straight "
        f"from the frozen model's predict_proba; PIP-16 kept no separate calibrator.")
    if "PageValues" in model.inputs and float(row["PageValues"]) == 0:
        st.info("PageValues is 0. On validation, the selected model found 0 of 53 "
                "purchases among the 1,453 sessions with PageValues = 0, so it rarely "
                "predicts a purchase here.")


def show_influence(model: PurchaseModel) -> None:
    influence = model.global_influence()
    rule = model.contract["influence"]
    st.subheader("Global influential inputs")
    st.markdown(f"**{rule['required_label']}**")
    chart = (
        alt.Chart(influence)
        .mark_bar()
        .encode(
            x=alt.X("ap_drop:Q", title="Drop in average precision when the input is shuffled"),
            y=alt.Y("input:N", sort="-x", title=None),
            tooltip=["input", alt.Tooltip("ap_drop:Q", format=".4f"),
                     alt.Tooltip("ap_drop_sd:Q", format=".4f", title="sd")],
        )
        .properties(height=24 * len(influence))
    )
    st.altair_chart(chart, width="stretch")
    st.caption(f"Method: {rule['method']}. Source: PIP-17 display contract, "
               f"model {model.spec.name}.")


def main() -> None:
    st.set_page_config(page_title="Purchase intent demo", layout="wide")
    st.title("Purchase intent prediction")
    st.write("Estimate whether an online shopping session ends in a purchase, using "
             "the frozen model evaluated in PIP-19.")

    specs = model_specs()
    selected = next(n for n, s in specs.items() if s.role == "selected")
    fallback = next(n for n, s in specs.items() if s.role != "selected")
    with st.sidebar:
        st.header("Model")
        has_pagevalues = st.radio(
            "Is PageValues available when you predict?", ("Yes", "No"),
            help="PageValues comes from past transaction history. If you cannot "
                 "supply it, the app switches to the model trained without it, "
                 "rather than filling in a placeholder.") == "Yes"
        try:
            model = load_model(selected if has_pagevalues else fallback)
        except ModelIntegrityError as exc:
            st.error(str(exc))
            st.stop()
        spec = model.spec
        st.markdown(
            f"**Model:** `{spec.name}` ({spec.role})  \n"
            f"**Feature set:** `{spec.feature_set}` ({len(spec.inputs)} inputs)  \n"
            f"**Threshold:** {spec.threshold:.4f}  \n"
            f"**SHA-256 verified:** `{spec.sha256[:12]}…`")
        if not has_pagevalues:
            st.warning("Without PageValues the model is much weaker: test average "
                       "precision 0.400, versus 0.766 for the selected model with "
                       "PageValues. See reports/final_test.md.")
        st.caption(model.contract["scope_statement"])

    sample = read_session_csv(SAMPLE_PATH)
    single, batch, influence = st.tabs(["Single session", "Batch CSV", "Global influence"])

    with single:
        start_id = st.selectbox("Start from a sample session", sample["session_id"],
                                help="Fills the form; change any value before predicting.")
        start = sample.set_index("session_id").loc[start_id].to_dict()
        values = session_form(model, start)
        if values is not None:
            result, report = model.predict(pd.DataFrame([values]))
            show_report(report)
            if result is not None:
                show_single_result(model, result.iloc[0])

    with batch:
        needed = ", ".join(model.inputs)
        st.write(f"Upload a CSV with one row per session and these columns: {needed}. "
                 "Revenue is never required; extra columns such as an ID are kept.")
        c1, c2 = st.columns(2)
        c1.download_button("Download sample input CSV", SAMPLE_PATH.read_bytes(),
                           "sample_sessions.csv", "text/csv")
        c2.download_button("Download sample with errors", INVALID_SAMPLE_PATH.read_bytes(),
                           "invalid_sessions.csv", "text/csv")
        upload = st.file_uploader("Session CSV", type="csv")
        if upload is not None:
            try:
                frame = read_session_csv(upload)
            except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
                st.error(f"Could not read the file as CSV: {exc}")
                frame = None
            if frame is not None:
                result, report = model.predict(frame)
                if report.error_count:
                    st.error(f"{report.error_count} problem(s) found; nothing was scored. "
                             "Fix them and upload again.")
                show_report(report)
                if result is not None:
                    purchases = int((result["predicted_class"] == "purchase").sum())
                    st.success(f"Scored {len(result)} session(s); {purchases} predicted "
                               "to purchase.")
                    shown = [c for c in report.passthrough_columns] + OUTPUT_COLUMNS[:2]
                    st.dataframe(result[shown], width="stretch")
                    st.caption("The download also includes every model input, the "
                               "threshold, the model and the feature set.")
                    st.download_button("Download predictions CSV",
                                       result.to_csv(index=False).encode("utf-8"),
                                       "predictions.csv", "text/csv", type="primary")

    with influence:
        show_influence(model)


main()
