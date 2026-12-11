import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from io import BytesIO
from datetime import datetime
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix)

st.set_page_config(page_title="Disease Prediction AI", page_icon="🩺", layout="wide")

# Prediction history and last prediction live in session_state (private to each visitor)
if "history" not in st.session_state:
    st.session_state.history = []
if "last" not in st.session_state:
    st.session_state.last = None

st.markdown("""
<style>
.stApp { background: linear-gradient(160deg, #f5f8fc 0%, #e9f0f8 100%); color: #1a2a3a; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1200px; }

/* Sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0b2239 0%, #14506b 100%); }
[data-testid="stSidebar"] * { color: #eaf3fa !important; }
[data-testid="stSidebar"] h1 { font-size: 1.4rem; border-bottom: 1px solid rgba(255,255,255,.25); padding-bottom: .6rem; }

/* Headings */
h1, h2, h3 { color: #0b2239 !important; font-weight: 700; }

/* Metric cards */
[data-testid="stMetric"] {
    background: #ffffff; border-radius: 12px; padding: 16px 20px;
    border-left: 5px solid #1aa6a6; box-shadow: 0 2px 10px rgba(11,34,57,.10);
}
[data-testid="stMetricValue"] { color: #0b2239; font-weight: 700; }
[data-testid="stMetricLabel"] { color: #5a6b7b; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #14506b, #1aa6a6); color: #fff; border: none;
    border-radius: 8px; padding: .6rem 1.6rem; font-weight: 600;
}
.stButton > button:hover, .stDownloadButton > button:hover { opacity: .9; color: #fff; }

/* Tables and alerts */
[data-testid="stDataFrame"] { background: #fff; border-radius: 10px; box-shadow: 0 2px 10px rgba(11,34,57,.08); }
[data-testid="stAlert"] { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


# ---- helpers start ----
def banner(title, subtitle):
    st.markdown(f"""
    <div style="background:linear-gradient(90deg,#0b2239,#14506b 60%,#1aa6a6);
                padding:28px 32px;border-radius:14px;margin-bottom:22px;">
      <h1 style="color:#fff !important;margin:0;">{title}</h1>
      <p style="color:#d6eaf5;margin:6px 0 0 0;">{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def gauge_svg(risk):
    """Semicircle risk gauge as inline SVG. risk is a number between 0 and 1."""
    risk = float(min(max(risk, 0.0), 1.0))
    color = "#2e9e5b" if risk < 0.30 else ("#e0a100" if risk < 0.60 else "#d64545")
    arc = 3.14159265 * 80  # length of the half circle
    return f"""
    <div style="background:#fff;border-radius:12px;padding:14px 10px 6px 10px;
                box-shadow:0 2px 10px rgba(11,34,57,.10);text-align:center;">
      <svg viewBox="0 0 200 120" width="100%" style="max-width:320px;">
        <path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="#e5e9ef" stroke-width="16" stroke-linecap="round"/>
        <path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="{color}" stroke-width="16"
              stroke-linecap="round" stroke-dasharray="{risk * arc:.2f} {arc:.2f}"/>
        <text x="100" y="88" text-anchor="middle" font-size="26" font-weight="700" fill="#0b2239">{risk:.1%}</text>
        <text x="100" y="108" text-anchor="middle" font-size="10" fill="#5a6b7b">Malignant risk</text>
      </svg>
    </div>
    """


def p_malignant(model, X):
    """Probability of Malignant (class 0) for every row of X."""
    return 1.0 - model.predict_proba(X)[:, 1]


def malignant_score(model, X):
    """Evidence for Malignant (higher = more malignant). Uses the model's decision function when
    it has one (Logistic Regression, SVM), so it never saturates at 0% or 100%. Other models
    (Random Forest, KNN) use the log-odds of the malignant probability, clipped to a safe range."""
    if hasattr(model, "decision_function"):
        return -np.asarray(model.decision_function(X), dtype=float)  # class 1 = Benign
    p = np.clip(p_malignant(model, X), 0.01, 0.99)
    return np.log(p / (1 - p))


def explain(model, x_row, background, features):
    """How much does each feature push this patient towards Malignant, compared with typical
    patients? For each feature we swap this patient's value with values from background
    patients and measure how much the malignant score drops on average. Works for every model
    (no extra libraries). For Logistic Regression this equals coefficient x standardized difference."""
    base = malignant_score(model, x_row)[0]
    impact = []
    for f in features:
        swapped = pd.concat([x_row] * len(background), ignore_index=True)
        swapped[f] = background[f].values
        impact.append(base - malignant_score(model, swapped).mean())
    out = pd.DataFrame({"Feature": features, "Impact": impact})
    out["abs"] = out["Impact"].abs()
    return out.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)


def threshold_stats(y_true, p_mal, thr):
    """Metrics with Malignant as the positive class."""
    actual_mal = (np.asarray(y_true) == 0)
    pred_mal = np.asarray(p_mal) >= thr
    tp = int((pred_mal & actual_mal).sum())
    fp = int((pred_mal & ~actual_mal).sum())
    fn = int((~pred_mal & actual_mal).sum())
    tn = int((~pred_mal & ~actual_mal).sum())
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": recall, "precision": precision, "fpr": fpr}


def make_report(rec):
    """Patient report as PDF bytes. Returns None if reportlab is not installed."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    except ImportError:
        return None

    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["Normal"], fontSize=10.5, leading=15)
    title = ParagraphStyle("t", parent=ss["Title"], textColor=colors.HexColor("#0b2239"))
    h2 = ParagraphStyle("h", parent=ss["Heading2"], textColor=colors.HexColor("#14506b"))
    navy = colors.HexColor("#0b2239")

    def table(rows, widths, header=True):
        t = Table(rows, colWidths=widths)
        style = [("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                 ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                 ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
        if header:
            style += [("BACKGROUND", (0, 0), (-1, 0), navy), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        t.setStyle(TableStyle(style))
        return t

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm, title="Disease Prediction Report")
    S = [Paragraph("Disease Prediction Report", title),
         Paragraph(f"Generated on {rec['time']}", body), Spacer(1, 12),
         Paragraph("Result", h2),
         table([["Prediction", rec["label"]],
                ["Confidence", f"{rec['conf']:.1%}"],
                ["Malignant risk", f"{rec['p_mal']:.1%}"],
                ["Alert threshold", f"{rec['thr']:.0%}"],
                ["Model", rec["model"]]], [5 * cm, 11 * cm], header=False),
         Spacer(1, 12), Paragraph("Input values (top features)", h2),
         table([["Feature", "Value"]] + [[k, f"{v:.3f}"] for k, v in rec["inputs"].items()],
               [9 * cm, 7 * cm]),
         Spacer(1, 12), Paragraph("Main factors behind this prediction", h2),
         (table([["Feature", "Effect on malignant score"]] +
                [[k, f"{v:+.2f}"] for k, v in rec["factors"]], [9 * cm, 7 * cm])
          if any(abs(v) > 1e-9 for _, v in rec["factors"])
          else Paragraph("The model is very confident, so no single feature changes the result.", body)),
         Spacer(1, 6),
         Paragraph("Positive effect means the value pushes the prediction towards malignant, "
                   "negative towards benign, compared with an average patient.", body),
         Spacer(1, 18),
         Paragraph("<b>Disclaimer:</b> This report comes from an educational machine learning "
                   "project (Breast Cancer Wisconsin dataset, 569 samples). It is not a medical "
                   "diagnosis. Please consult a qualified doctor.", body)]
    doc.build(S)
    return buf.getvalue()
# ---- helpers end ----


@st.cache_data
def load_data():
    d = load_breast_cancer(as_frame=True)
    return d.frame  # target: 0 = Malignant, 1 = Benign


@st.cache_resource
def train_models():
    df = load_data()
    X, y = df.drop(columns="target"), df["target"]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    }
    rows, fitted = [], {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        pred = m.predict(Xte)
        prob = m.predict_proba(Xte)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(yte, pred),
            "Precision": precision_score(yte, pred),
            "Recall": recall_score(yte, pred),
            "F1": f1_score(yte, pred),
            "ROC-AUC": roc_auc_score(yte, prob),
        })
        fitted[name] = m
    return fitted, pd.DataFrame(rows).set_index("Model"), Xte, yte


df = load_data()
features = [c for c in df.columns if c != "target"]
means = df[features].mean()
background = df[features].sample(60, random_state=0).reset_index(drop=True)
models, results, Xte, yte = train_models()
best = results["Accuracy"].idxmax()

st.sidebar.title("🩺 Disease Prediction AI")
page = st.sidebar.radio("Menu", ["Dashboard", "Disease Prediction", "Prediction History",
                                 "Model Performance", "Feature Importance"])
st.sidebar.caption("Educational project only. Not a medical diagnosis.")

# ------------------------------------------------------------------ Dashboard
if page == "Dashboard":
    banner("🩺 Disease Prediction Dashboard", "Machine Learning based disease prediction from medical data")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Patients", len(df))
    c2.metric("Features", len(features))
    c3.metric("Malignant", int((df.target == 0).sum()))
    c4.metric("Benign", int((df.target == 1).sum()))
    st.success(f"Best model: {best} (Accuracy {results.loc[best, 'Accuracy']:.2%})")

    st.subheader("Class Distribution")
    class_df = (
        df["target"]
        .map({0: "Malignant", 1: "Benign"})
        .value_counts()
        .rename_axis("Class")
        .reset_index(name="Count")
    )
    class_bars = alt.Chart(class_df).mark_bar(size=60).encode(
        x=alt.X("Class:N", sort=None, axis=alt.Axis(labelAngle=0), title=None),
        y=alt.Y("Count:Q", title="Count"),
        color=alt.Color(
            "Class:N",
            scale=alt.Scale(domain=["Benign", "Malignant"], range=["#16a34a", "#d64545"]),
            legend=None,
        ),
        tooltip=["Class", "Count"],
    ).properties(height=300)
    class_labels = class_bars.mark_text(dy=-8, fontSize=13).encode(text="Count:Q")
    st.altair_chart(class_bars + class_labels, width="stretch")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), width="stretch")

# ------------------------------------------------------------------ Prediction
elif page == "Disease Prediction":
    banner("🔬 Disease Prediction", "Enter medical values and get an instant, explained prediction")
    left, right = st.columns([2, 1])
    model_name = left.selectbox("Choose model", list(models), index=list(models).index(best))
    thr = right.slider("Malignant alert threshold", 0.05, 0.95, 0.50, 0.05,
                       help="Malignant risk is compared with this value. Lower threshold = fewer "
                            "missed malignant cases (higher recall) but more false alarms.")
    rf = models["Random Forest"]
    top = pd.Series(rf.feature_importances_, index=features).nlargest(8).index.tolist()
    st.caption("Top 8 important features set karo. Baaki features average value par rahenge.")
    vals = means.to_dict()
    cols = st.columns(2)
    for i, f in enumerate(top):
        lo, hi = float(df[f].min()), float(df[f].max())
        vals[f] = cols[i % 2].slider(f, lo, hi, float(df[f].mean()))

    if st.button("Predict", type="primary"):
        x = pd.DataFrame([vals])[features]
        p_mal = float(p_malignant(models[model_name], x)[0])
        label = "Malignant" if p_mal >= thr else "Benign"
        conf = p_mal if label == "Malignant" else 1 - p_mal
        exp = explain(models[model_name], x, background, features)
        now = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        st.session_state.last = {
            "time": now, "model": model_name, "label": label, "conf": conf,
            "p_mal": p_mal, "thr": thr,
            "inputs": {f: float(vals[f]) for f in top},
            "factors": [(r.Feature, float(r.Impact)) for r in exp.head(8).itertuples()],
            "exp": exp.head(10),
        }
        st.session_state.history.append({
            "Time": now, "Model": model_name, "Result": label,
            "Confidence": f"{conf:.1%}", "Malignant risk": f"{p_mal:.1%}",
            "Threshold": f"{thr:.0%}",
        })

    last = st.session_state.last
    if last:
        st.markdown("---")
        st.subheader("Result")
        if last["label"] == "Malignant":
            st.error(f"Prediction: MALIGNANT (confidence {last['conf']:.1%})")
        else:
            st.success(f"Prediction: BENIGN (confidence {last['conf']:.1%})")
        if abs(last["p_mal"] - last["thr"]) < 0.10:
            st.warning("Borderline case: risk threshold ke bahut paas hai. Is result par zyada bharosa mat karein.")
        st.caption(f"Last Predict result ({last['model']}, threshold {last['thr']:.0%}, {last['time']}).")

        g, e = st.columns([1, 2])
        g.markdown(gauge_svg(last["p_mal"]), unsafe_allow_html=True)
        with e:
            st.markdown("**Which features increased or decreased the risk.**")
            if (last["exp"]["Impact"].abs() < 1e-9).all():
                st.info("Is model ka prediction bahut confident hai, isliye koi ek feature result nahi "
                        "badalta. Explanation ke liye Logistic Regression ya Random Forest chunein.")
                chart = None
            else:
                chart = alt.Chart(last["exp"]).mark_bar().encode(
                    x=alt.X("Impact:Q", title="Effect on malignant score (+ = malignant)"),
                    y=alt.Y("Feature:N", sort=None, title=None),
                    color=alt.condition(alt.datum.Impact > 0, alt.value("#d64545"), alt.value("#1aa6a6")),
                    tooltip=["Feature", alt.Tooltip("Impact:Q", format="+.2f")],
                ).properties(height=300)
            if chart is not None:
                st.altair_chart(chart, width="stretch")
            st.caption("Red = malignant ki taraf, green = benign ki taraf (typical patients ke muqable). "
                       "Random Forest aur KNN ke liye ye andaza approximate hai.")

        pdf = make_report(last)
        if pdf:
            st.download_button("Download patient report (PDF)", pdf,
                               file_name="disease_prediction_report.pdf", mime="application/pdf")
        else:
            st.info("PDF ke liye terminal mein chalayein: python -m pip install reportlab")
        st.caption("Ye sirf ML demo hai, doctor ki salah ka vikalp nahi.")

# ------------------------------------------------------------------ History
elif page == "Prediction History":
    banner("🕘 Prediction History", "All predictions made in this session")
    hist = st.session_state.history
    if hist:
        hdf = pd.DataFrame(hist[::-1])  # newest first
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Predictions", len(hdf))
        c2.metric("Malignant", int((hdf["Result"] == "Malignant").sum()))
        c3.metric("Benign", int((hdf["Result"] == "Benign").sum()))
        st.dataframe(hdf, width="stretch", hide_index=True)
        st.download_button("Download CSV", hdf.to_csv(index=False),
                           "prediction_history.csv", "text/csv")
        if st.button("Clear history"):
            st.session_state.history = []
            st.session_state.last = None
            st.rerun()
    else:
        st.info("No prediction has been made yet. First go to the Disease Prediction page and click predict.")

# ------------------------------------------------------------------ Performance
elif page == "Model Performance":
    banner("📊 Model Performance", "Compare models, ROC curves and the effect of the decision threshold")
    st.dataframe(results.style.format("{:.3f}"), width="stretch")

    st.subheader("Accuracy Comparison")
    acc = results["Accuracy"].reset_index()
    bars = alt.Chart(acc).mark_bar(color="#1f77b4").encode(
        x=alt.X("Model:N", sort=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[0.90, 1.0])),
    )
    labels = bars.mark_text(dy=-8, fontSize=14).encode(text=alt.Text("Accuracy:Q", format=".1%"))
    st.altair_chart(bars + labels, width="stretch")

    st.subheader("ROC Curves and Threshold")
    name = st.selectbox("Model", list(models), index=list(models).index(best))
    thr = st.slider("Decision threshold (malignant risk)", 0.05, 0.95, 0.50, 0.05)

    curves = []
    for m_name, m in models.items():
        fpr, tpr, _ = roc_curve(yte, m.predict_proba(Xte)[:, 1])
        auc = results.loc[m_name, "ROC-AUC"]
        curves.append(pd.DataFrame({"FPR": fpr, "TPR": tpr, "Model": f"{m_name} (AUC {auc:.3f})"}))
    roc_df = pd.concat(curves)
    p_mal_test = p_malignant(models[name], Xte)
    s = threshold_stats(yte, p_mal_test, thr)

    roc_line = alt.Chart(roc_df).mark_line().encode(
        x=alt.X("FPR:Q", title="False Positive Rate"),
        y=alt.Y("TPR:Q", title="True Positive Rate"), color="Model:N")
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
        strokeDash=[5, 5], color="grey").encode(x="x:Q", y="y:Q")
    point = alt.Chart(pd.DataFrame({"FPR": [s["fpr"]], "TPR": [s["recall"]]})).mark_point(
        size=160, filled=True, color="#d64545").encode(x="FPR:Q", y="TPR:Q")
    st.altair_chart((roc_line + diag + point).properties(height=380), width="stretch")
    st.caption(f"Laal bindu = {name} ka current threshold ({thr:.0%}) wala operating point.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recall (malignant pakde)", f"{s['recall']:.1%}")
    m2.metric("Precision", f"{s['precision']:.1%}")
    m3.metric("Missed malignant", s["fn"])
    m4.metric("False alarms", s["fp"])
    st.info("Medical problem mein malignant ko miss karna (low recall) zyada khatarnak hai. ")


    # ------------------------------------------------------------------ Feature Importance
elif page == "Feature Importance":
    banner("🧬 Feature Importance", "See which medical features matter most for prediction")

    c1, c2 = st.columns([2, 1])
    imp_model = c1.selectbox("Select Model", ["Random Forest", "Logistic Regression"])
    top_n = c2.slider("Top N Features", 5, 30, 10)

    if imp_model == "Random Forest":
        rf_est = models["Random Forest"]
        imp_df = pd.DataFrame({
            "Feature": features,
            "Importance": rf_est.feature_importances_
        }).sort_values("Importance", ascending=False).head(top_n)

        imp_chart = alt.Chart(imp_df).mark_bar(color="#1aa6a6").encode(
            x=alt.X("Importance:Q", title="Importance"),
            y=alt.Y("Feature:N", sort="-x", title=None),
            tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f")]
        ).properties(height=400)
        st.altair_chart(imp_chart, width="stretch")
    else:
        lr_est = models["Logistic Regression"].named_steps["logisticregression"]
        coefs = -lr_est.coef_[0]
        imp_df = pd.DataFrame({
            "Feature": features,
            "Coefficient": coefs,
            "Abs": np.abs(coefs)
        }).sort_values("Abs", ascending=False).head(top_n)

        imp_chart = alt.Chart(imp_df).mark_bar().encode(
            x=alt.X("Coefficient:Q", title="Effect on malignant score (+ = malignant)"),
            y=alt.Y("Feature:N", sort="-x", title=None),
            color=alt.condition(alt.datum.Coefficient > 0, alt.value("#d64545"), alt.value("#16a34a")),
            tooltip=["Feature", alt.Tooltip("Coefficient:Q", format="+.3f")]
        ).properties(height=400)
        st.altair_chart(imp_chart, width="stretch")

    st.subheader("Benign vs Malignant Comparison")
    selected_feat = st.selectbox("Select feature", imp_df["Feature"].tolist())
    dist_df = df[[selected_feat, "target"]].copy()
    dist_df["Diagnosis"] = dist_df["target"].map({0: "Malignant", 1: "Benign"})

    box = alt.Chart(dist_df).mark_boxplot(extent="min-max", size=60).encode(
        x=alt.X("Diagnosis:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{selected_feat}:Q", title=selected_feat),
        color=alt.Color(
            "Diagnosis:N",
            scale=alt.Scale(domain=["Benign", "Malignant"], range=["#16a34a", "#d64545"]),
            legend=None
        ),
    ).properties(height=300)
    st.altair_chart(box, width="stretch")