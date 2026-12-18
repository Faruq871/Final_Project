import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# 7 Classification Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
)

# Page Configuration
st.set_page_config(
    page_title="Heart Attack Analysis & Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM INTERACTIVE DARK THEME CSS ---
st.markdown("""
<style>
    /* Main background gradient */
    .stApp {
        background: radial-gradient(circle at top left, #132238 0%, #0B1120 45%, #070B14 100%);
        color: #F1F5F9;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #111C33 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.18);
    }

    /* Hero banner */
    .hero-card {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.16), rgba(244, 63, 94, 0.12));
        border: 1px solid rgba(125, 211, 252, 0.25);
        border-radius: 18px;
        padding: 22px 26px;
        margin-bottom: 18px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38BDF8, #A78BFA, #FB7185);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 6px;
    }
    .hero-sub {
        color: #CBD5E1;
        font-size: 0.98rem;
        margin: 0;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 14px 18px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: #38BDF8;
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-weight: 700;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(15, 23, 42, 0.75);
        padding: 8px;
        border-radius: 14px;
        border: 1px solid rgba(148, 163, 184, 0.16);
        flex-wrap: wrap;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 8px 14px;
        color: #CBD5E1;
        font-weight: 600;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #0284C7, #6366F1) !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 14px rgba(56, 189, 248, 0.35);
    }

    /* Buttons & form submit */
    .stButton > button, .stFormSubmitButton > button {
        background: linear-gradient(90deg, #0EA5E9, #6366F1);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.65rem 1.2rem;
        font-weight: 700;
        transition: all 0.2s ease;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 20px rgba(99, 102, 241, 0.45);
    }

    /* Dataframe container */
    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# Matplotlib / Seaborn Dark Styling Helper
plt.rcParams.update({
    "figure.facecolor": "#0F172A",
    "axes.facecolor": "#111C33",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#E2E8F0",
    "xtick.color": "#CBD5E1",
    "ytick.color": "#CBD5E1",
    "text.color": "#F8FAFC",
    "grid.color": "#1E293B",
    "legend.facecolor": "#0F172A",
    "legend.edgecolor": "#334155",
})
sns.set_theme(style="darkgrid", rc={
    "axes.facecolor": "#111C33",
    "figure.facecolor": "#0F172A",
    "grid.color": "#1E293B",
})

PALETTE_TARGET = {0: "#38BDF8", 1: "#FB7185"}

st.markdown("""
<div class="hero-card">
    <div class="hero-title">🫀 Heart Attack Analysis & Prediction Dashboard</div>
    <p class="hero-sub">
        Upload <code>heart.csv</code> di sidebar untuk eksplorasi interaktif, uji statistik,
        perbandingan <strong>7 model Machine Learning</strong>, dan simulasi risiko pasien.
    </p>
</div>
""", unsafe_allow_html=True)

# --- SIDEBAR: UPLOAD DATASET ---
st.sidebar.header("1. Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV file (heart.csv)", type=["csv"])

if uploaded_file is None:
    st.info(
        "👈 Silakan upload file `heart.csv` di sidebar untuk memulai.\n\n"
        "Belum punya dataset-nya? Unduh di sini: "
        "[Heart Attack Analysis & Prediction Dataset on Kaggle](https://www.kaggle.com/datasets/sonialikhan/heart-attack-analysis-and-prediction-dataset)"
    )
    st.stop()

df = pd.read_csv(uploaded_file)

required_cols = [
    "age", "sex", "cp", "trtbps", "chol", "fbs", "restecg",
    "thalachh", "exng", "oldpeak", "slp", "caa", "thall", "output"
]
missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    st.error(f"Kolom berikut tidak ditemukan pada dataset: {missing_cols}")
    st.stop()

numerical_features = ["age", "trtbps", "chol", "thalachh", "oldpeak"]
categorical_features = ["sex", "cp", "fbs", "restecg", "exng", "slp", "caa", "thall"]

# --- SIDEBAR: PREPROCESSING & MODELING OPTIONS ---
st.sidebar.header("2. Modeling Settings")
drop_duplicates = st.sidebar.checkbox("Drop duplicate rows before modeling", value=True)
test_size = st.sidebar.slider("Test Set Proportion", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random State", value=42, step=1)
risk_threshold = st.sidebar.slider("Risk Decision Threshold", 0.20, 0.80, 0.50, 0.05)

# --- NAVIGATION TABS ---
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "1. Data Quality",
    "2. Target Distribution",
    "3. Descriptive Stats",
    "4. Numerical EDA",
    "5. Categorical EDA",
    "6. Correlation Matrix",
    "7. Statistical Tests",
    "8. Modeling & Evaluation (7 Models)",
    "9. Prediction Simulator"
])

# TAB 1: DATA STRUCTURE & QUALITY SUMMARY
with tab1:
    st.header("1. Data Structure & Quality Summary")
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Number of Rows", df.shape[0])
    col2.metric("Number of Columns", df.shape[1])
    col3.metric("Total Missing Values", int(df.isna().sum().sum()))
    col4.metric("Duplicate Rows", int(df.duplicated().sum()))

    st.subheader("Data Types, Missing Values & Uniqueness")
    quality_summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_percent (%)": (df.isna().mean() * 100).round(2),
        "unique_values": df.nunique(dropna=True)
    })
    st.dataframe(quality_summary, use_container_width=True)

    st.subheader("Categorical Domain Validation & Special Codes")
    expected_categories = {
        "sex": [0, 1], "cp": [0, 1, 2, 3], "fbs": [0, 1],
        "restecg": [0, 1, 2], "exng": [0, 1], "slp": [0, 1, 2],
        "caa": [0, 1, 2, 3], "thall": [1, 2, 3], "output": [0, 1]
    }
    category_check = []
    for col, expected in expected_categories.items():
        observed = sorted(df[col].dropna().unique().tolist())
        unexpected = sorted(set(observed) - set(expected))
        category_check.append({
            "feature": col,
            "observed_values": str(observed),
            "expected_values": str(expected),
            "values_to_review": str(unexpected)
        })
    st.dataframe(pd.DataFrame(category_check), use_container_width=True)

    special_code_summary = pd.DataFrame({
        "feature": ["caa", "thall"],
        "code_to_review": [4, 0],
        "frequency": [int((df["caa"] == 4).sum()), int((df["thall"] == 0).sum())]
    })
    st.dataframe(special_code_summary, use_container_width=True)
    st.caption(
        "Note: Explicit missing values and special codes are distinct. "
        "`caa = 4` and `thall = 0` are flagged for verification and retained in the raw dataset during EDA."
    )

# TAB 2: TARGET VARIABLE DISTRIBUTION
with tab2:
    st.header("2. Target Variable Distribution (`output`)")
    col_t1, col_t2 = st.columns([1, 2])
    with col_t1:
        target_counts = df["output"].value_counts().sort_index()
        target_percent = (df["output"].value_counts(normalize=True).sort_index() * 100).round(2)
        st.dataframe(pd.DataFrame({"count": target_counts, "percentage (%)": target_percent}), use_container_width=True)
    with col_t2:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        order = sorted(df["output"].dropna().unique())
        colors = [PALETTE_TARGET.get(int(v), "#38BDF8") for v in order]
        sns.countplot(data=df, x="output", order=order, palette=colors, ax=ax)
        ax.set_title("Target Class Distribution (output)", fontweight="bold")
        ax.set_xlabel("Target Class (output)")
        ax.set_ylabel("Number of Observations")
        for bar in ax.patches:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                (bar.get_x() + bar.get_width() / 2, h),
                ha="center", va="bottom", xytext=(0, 5), textcoords="offset points",
                color="#F8FAFC", fontweight="bold"
            )
        st.pyplot(fig)

# TAB 3: DESCRIPTIVE STATISTICS (NUMERICAL)
with tab3:
    st.header("3. Descriptive Statistics for Numerical Features")
    st.subheader("Overall Descriptive Statistics")
    st.dataframe(df[numerical_features].describe().T.round(2), use_container_width=True)

    st.subheader("Descriptive Statistics Grouped by Target (`output`)")
    num_by_target = df.groupby("output")[numerical_features].agg(["count", "mean", "median", "std"]).round(2)
    st.dataframe(num_by_target, use_container_width=True)

# TAB 4: NUMERICAL DISTRIBUTIONS & OUTLIERS
with tab4:
    st.header("4. Numerical Feature Distributions & Outliers by Target")
    selected_num = st.selectbox("Select a numerical feature:", numerical_features)
    col_n1, col_n2 = st.columns(2)
    with col_n1:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        sns.histplot(data=df, x=selected_num, hue="output", palette=PALETTE_TARGET, kde=True, element="step", ax=ax)
        ax.set_title(f"Histogram: {selected_num} vs output", fontweight="bold")
        st.pyplot(fig)
    with col_n2:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        sns.boxplot(data=df, x="output", y=selected_num, palette=PALETTE_TARGET, ax=ax)
        ax.set_title(f"Boxplot: {selected_num} vs output", fontweight="bold")
        st.pyplot(fig)

# TAB 5: CATEGORICAL DISTRIBUTIONS & TARGET RATE
with tab5:
    st.header("5. Categorical Feature Distributions & Target Class Proportions")
    selected_cat = st.selectbox("Select a categorical feature:", categorical_features)

    col_c1, col_c2 = st.columns([2, 1])
    with col_c1:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        sns.countplot(data=df, x=selected_cat, hue="output", palette=PALETTE_TARGET, ax=ax)
        ax.set_title(f"Count Distribution of {selected_cat} by output", fontweight="bold")
        ax.set_ylabel("Count")
        st.pyplot(fig)
    with col_c2:
        st.subheader("Cross-Tabulation (%)")
        ct_pct = (pd.crosstab(df[selected_cat], df["output"], normalize="index") * 100).round(2)
        st.dataframe(ct_pct, use_container_width=True)

# TAB 6: CORRELATION MATRIX
with tab6:
    st.header("6. Correlation Matrix (Numerical Features)")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    corr = df[numerical_features + ["output"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="mako", center=0, linewidths=0.5, linecolor="#0F172A", ax=ax)
    ax.set_title("Correlation Heatmap", fontweight="bold")
    st.pyplot(fig)

# TAB 7: EXPLORATORY STATISTICAL TESTS
with tab7:
    st.header("7. Exploratory Statistical Association Tests")
    st.subheader("Mann-Whitney U Test (Numerical Features vs Target)")
    mw_results = []
    for col in numerical_features:
        g0 = df[df["output"] == 0][col].dropna()
        g1 = df[df["output"] == 1][col].dropna()
        stat, p_val = mannwhitneyu(g0, g1, alternative="two-sided")
        mw_results.append({
            "Feature": col,
            "Median (output=0)": round(g0.median(), 2),
            "Median (output=1)": round(g1.median(), 2),
            "U Statistic": round(stat, 2),
            "p-value": round(p_val, 5),
            "Significant (α=0.05)": "Yes" if p_val < 0.05 else "No"
        })
    st.dataframe(pd.DataFrame(mw_results), use_container_width=True)

    st.subheader("Chi-Square Test of Independence (Categorical Features vs Target)")
    chi_results = []
    for col in categorical_features:
        ct = pd.crosstab(df[col], df["output"])
        chi2, p_val, dof, _ = chi2_contingency(ct)
        chi_results.append({
            "Feature": col,
            "Chi-Square": round(chi2, 2),
            "DoF": dof,
            "p-value": round(p_val, 5),
            "Significant (α=0.05)": "Yes" if p_val < 0.05 else "No"
        })
    st.dataframe(pd.DataFrame(chi_results), use_container_width=True)

# MODELING PIPELINE: 7 MODELS (CACHED)
@st.cache_resource
def train_models(data, drop_dup, test_sz, seed):
    df_model = data.drop_duplicates().copy() if drop_dup else data.copy()
    X = df_model.drop(columns=["output"])
    y = df_model["output"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_sz, stratify=y, random_state=seed
    )

    num_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", num_transformer, numerical_features),
        ("cat", cat_transformer, categorical_features)
    ])

    models = {
        "Logistic Regression": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=seed))
        ]),
        "Random Forest": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=seed))
        ]),
        "Decision Tree": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", DecisionTreeClassifier(random_state=seed))
        ]),
        "Support Vector Machine (SVM)": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", SVC(probability=True, random_state=seed))
        ]),
        "K-Nearest Neighbors (KNN)": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", KNeighborsClassifier(n_neighbors=5))
        ]),
        "Gaussian Naive Bayes": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", GaussianNB())
        ]),
        "Gradient Boosting": Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", GradientBoostingClassifier(random_state=seed))
        ])
    }

    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    for name, pipe in models.items():
        cv_scores = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"]
        )
        pipe.fit(X_train, y_train)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        results[name] = {
            "model": pipe,
            "cv_roc_auc": cv_scores["test_roc_auc"].mean(),
            "y_proba": y_proba,
            "roc_auc": roc_auc_score(y_test, y_proba),
        }
    return results, X_train, X_test, y_train, y_test

results, X_train, X_test, y_train, y_test = train_models(df, drop_duplicates, test_size, random_state)

# TAB 8: MODELING & EVALUATION (7 MODELS)
with tab8:
    st.header("8. Model Training & Performance Evaluation (7 Models)")
    st.caption(f"Evaluasi menggunakan threshold aktif: **{risk_threshold:.2f}** (bisa digeser di sidebar).")

    metrics_rows = {}
    for name, res in results.items():
        y_pred_t = (res["y_proba"] >= risk_threshold).astype(int)
        metrics_rows[name] = {
            "CV ROC-AUC (5-Fold)": round(res["cv_roc_auc"], 4),
            "Test Accuracy": round(accuracy_score(y_test, y_pred_t), 4),
            "Test Precision": round(precision_score(y_test, y_pred_t, zero_division=0), 4),
            "Test Recall": round(recall_score(y_test, y_pred_t, zero_division=0), 4),
            "Test F1-Score": round(f1_score(y_test, y_pred_t, zero_division=0), 4),
            "Test ROC-AUC": round(res["roc_auc"], 4),
        }

    metrics_df = pd.DataFrame(metrics_rows).T.sort_values(by="Test ROC-AUC", ascending=False)
    st.dataframe(metrics_df.style.background_gradient(cmap="YlGnBu", axis=0), use_container_width=True)

    selected_model_name = st.selectbox("Select a model for detailed diagnostics:", list(results.keys()))
    res = results[selected_model_name]
    y_pred_selected = (res["y_proba"] >= risk_threshold).astype(int)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        fig, ax = plt.subplots(figsize=(5, 4))
        cm = confusion_matrix(y_test, y_pred_selected)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Confusion Matrix - {selected_model_name}", fontweight="bold")
        st.pyplot(fig)

    with col_m2:
        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_predictions(y_test, res["y_proba"], name=selected_model_name, color="#38BDF8", ax=ax)
        ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1)
        ax.set_title(f"ROC Curve - {selected_model_name}", fontweight="bold")
        st.pyplot(fig)

    st.subheader(f"Permutation Feature Importance ({selected_model_name})")
    perm = permutation_importance(
        res["model"], X_test, y_test, n_repeats=10,
        random_state=random_state, scoring="roc_auc"
    )
    imp_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance Mean": perm.importances_mean
    }).sort_values(by="Importance Mean", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=imp_df, x="Importance Mean", y="Feature", color="#22D3EE", ax=ax)
    ax.set_title("Permutation Importance (ROC-AUC)", fontweight="bold")
    st.pyplot(fig)

# TAB 9: INTERACTIVE PREDICTION SIMULATOR
with tab9:
    st.header("9. Interactive Heart Attack Risk Simulator")
    pred_model_name = st.selectbox("Select Primary Model:", list(results.keys()), key="pred_model")
    active_model = results[pred_model_name]["model"]

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age (years)", 20, 100, int(df["age"].median()))
        sex = c2.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
        cp = c3.selectbox("Chest Pain Type (cp: 0-3)", [0, 1, 2, 3])

        trtbps = c1.number_input("Resting Blood Pressure (trtbps, mm Hg)", 80, 220, int(df["trtbps"].median()))
        chol = c2.number_input("Serum Cholesterol (chol, mg/dL)", 100, 600, int(df["chol"].median()))
        fbs = c3.selectbox("Fasting Blood Sugar > 120 mg/dL (fbs: 0=No, 1=Yes)", [0, 1])

        restecg = c1.selectbox("Resting ECG Results (restecg: 0-2)", [0, 1, 2])
        thalachh = c2.number_input("Max Heart Rate Achieved (thalachh)", 60, 220, int(df["thalachh"].median()))
        exng = c3.selectbox("Exercise Induced Angina (exng: 0=No, 1=Yes)", [0, 1])

        oldpeak = c1.number_input("ST Depression Induced by Exercise (oldpeak)", 0.0, 7.0, float(df["oldpeak"].median()), step=0.1)
        slp = c2.selectbox("Slope of Peak Exercise ST Segment (slp: 0-2)", [0, 1, 2])
        caa = c3.selectbox("Number of Major Vessels (caa: 0-4)", [0, 1, 2, 3, 4])
        thall = c1.selectbox("Thalassemia (thall: 0-3)", [0, 1, 2, 3])

        submitted = st.form_submit_button("Predict Risk Now")

    if submitted:
        input_df = pd.DataFrame([{
            "age": age, "sex": sex, "cp": cp, "trtbps": trtbps, "chol": chol,
            "fbs": fbs, "restecg": restecg, "thalachh": thalachh, "exng": exng,
            "oldpeak": oldpeak, "slp": slp, "caa": caa, "thall": thall
        }])

        prob = float(active_model.predict_proba(input_df)[0][1])
        pred = int(prob >= risk_threshold)

        st.subheader(f"Primary Model Result: {pred_model_name}")
        st.progress(min(max(prob, 0.0), 1.0), text=f"Estimated Risk Probability: {prob*100:.2f}% (Threshold: {risk_threshold*100:.0f}%)")

        if pred == 1:
            st.error(f"**Prediction: High Risk (Output = 1)** — Estimated Probability: **{prob*100:.2f}%**")
        else:
            st.success(f"**Prediction: Low Risk (Output = 0)** — Estimated Probability: **{prob*100:.2f}%**")

        st.divider()
        st.subheader("All 7 Models Prediction Comparison")
        all_preds = []
        high_risk_votes = 0

        for name, res in results.items():
            m = res["model"]
            p = float(m.predict_proba(input_df)[0][1])
            cls = int(p >= risk_threshold)
            if cls == 1:
                high_risk_votes += 1
            all_preds.append({
                "Model": name,
                "Prediction": "High Risk (1)" if cls == 1 else "Low Risk (0)",
                "High Risk Probability (%)": round(p * 100, 2),
                "Model Test ROC-AUC": round(res["roc_auc"], 4)
            })

        pred_summary_df = pd.DataFrame(all_preds).sort_values(by="High Risk Probability (%)", ascending=False)

        col_p1, col_p2 = st.columns([1.2, 1])
        with col_p1:
            st.dataframe(pred_summary_df, use_container_width=True)
        with col_p2:
            fig, ax = plt.subplots(figsize=(6, 3.8))
            bar_colors = ["#FB7185" if v >= risk_threshold * 100 else "#38BDF8" for v in pred_summary_df["High Risk Probability (%)"]]
            ax.barh(pred_summary_df["Model"], pred_summary_df["High Risk Probability (%)"], color=bar_colors)
            ax.axvline(risk_threshold * 100, color="#FACC15", linestyle="--", linewidth=1.5, label="Threshold")
            ax.invert_yaxis()
            ax.set_xlabel("Probability (%)")
            ax.set_title("Risk Probability Across 7 Models", fontweight="bold")
            ax.legend()
            st.pyplot(fig)

        st.info(
            f"**Ensemble Consensus:** **{high_risk_votes} out of {len(results)} models** "
            f"predict **High Risk (Output = 1)** at threshold **{risk_threshold:.2f}**."
        )
