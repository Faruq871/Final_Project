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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
)

# Konfigurasi Halaman
st.set_page_config(
    page_title="Heart Attack Analysis & Prediction",
    page_icon="❤️",
    layout="wide"
)

sns.set_theme(style="whitegrid")

st.title("❤️ Heart Attack Analysis & Prediction Dashboard")
st.markdown("Unggah dataset `heart.csv` pada sidebar di sebelah kiri untuk memulai analisis EDA, uji statistik, dan pemodelan Machine Learning.")

# --- SIDEBAR: UPLOAD DATASET ---
st.sidebar.header("1. Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload file CSV (heart.csv)", type=["csv"])

if uploaded_file is None:
    st.info("👈 Silakan unggah file `heart.csv` terlebih dahulu di sidebar.")
    st.stop()

# Load data
df = pd.read_csv(uploaded_file)

# Validasi kolom wajib
required_cols = [
    "age", "sex", "cp", "trtbps", "chol", "fbs", "restecg",
    "thalachh", "exng", "oldpeak", "slp", "caa", "thall", "output"
]
missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    st.error(f"Kolom berikut tidak ditemukan di dataset Anda: {missing_cols}")
    st.stop()

numerical_features = ["age", "trtbps", "chol", "thalachh", "oldpeak"]
categorical_features = ["sex", "cp", "fbs", "restecg", "exng", "slp", "caa", "thall"]

# --- SIDEBAR: OPSI PREPROCESSING & MODELING ---
st.sidebar.header("2. Pengaturan Pemodelan")
drop_duplicates = st.sidebar.checkbox("Hapus baris duplikat sebelum modeling", value=True)
test_size = st.sidebar.slider("Proporsi Data Test", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random State", value=42, step=1)

# --- TABS NAVIGASI ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Ringkasan & Kualitas Data",
    "📊 EDA & Visualisasi",
    "🧪 Uji Statistik",
    "🤖 Pemodelan & Evaluasi",
    "🩺 Simulasi Prediksi"
])

# ==========================================
# TAB 1: RINGKASAN & KUALITAS DATA
# ==========================================
with tab1:
    st.subheader("Pratinjau Dataset")
    st.dataframe(df.head(10), use_container_width=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah Baris", df.shape[0])
    col2.metric("Jumlah Kolom", df.shape[1])
    col3.metric("Total Missing Values", int(df.isna().sum().sum()))
    col4.metric("Baris Duplikat", int(df.duplicated().sum()))

    st.subheader("Struktur & Kualitas Data")
    quality_summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_percent (%)": (df.isna().mean() * 100).round(2),
        "unique_values": df.nunique(dropna=True)
    })
    st.dataframe(quality_summary, use_container_width=True)

    st.subheader("Pemeriksaan Domain Nilai Kategori")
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
    st.caption("Catatan: `caa = 4` dan `thall = 0` ditandai untuk verifikasi (bukan otomatis dianggap missing value selama EDA).")

# ==========================================
# TAB 2: EDA & VISUALISASI
# ==========================================
with tab2:
    st.subheader("1. Distribusi Variabel Target (`output`)")
    col_t1, col_t2 = st.columns([1, 2])
    with col_t1:
        target_counts = df["output"].value_counts().sort_index()
        target_percent = (df["output"].value_counts(normalize=True).sort_index() * 100).round(2)
        st.dataframe(pd.DataFrame({"count": target_counts, "percentage (%)": target_percent}), use_container_width=True)
    with col_t2:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        sns.countplot(data=df, x="output", color="steelblue", ax=ax)
        ax.set_title("Distribusi Kelas Target (output)")
        for bar in ax.patches:
            h = bar.get_height()
            ax.annotate(f"{int(h)}", (bar.get_x() + bar.get_width()/2, h), ha="center", va="bottom", xytext=(0, 3), textcoords="offset points")
        st.pyplot(fig)

    st.divider()
    st.subheader("2. Statistik Deskriptif Fitur Numerik")
    st.dataframe(df[numerical_features].describe().T.round(2), use_container_width=True)

    st.subheader("3. Distribusi Fitur Numerik Berdasarkan Target")
    selected_num = st.selectbox("Pilih fitur numerik:", numerical_features)
    col_n1, col_n2 = st.columns(2)
    with col_n1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=df, x=selected_num, hue="output", kde=True, element="step", ax=ax)
        ax.set_title(f"Histogram {selected_num} vs output")
        st.pyplot(fig)
    with col_n2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x="output", y=selected_num, ax=ax)
        ax.set_title(f"Boxplot {selected_num} vs output")
        st.pyplot(fig)

    st.divider()
    st.subheader("4. Distribusi Fitur Kategorikal Berdasarkan Target")
    selected_cat = st.selectbox("Pilih fitur kategorikal:", categorical_features)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(data=df, x=selected_cat, hue="output", ax=ax)
    ax.set_title(f"Distribusi {selected_cat} berdasarkan output")
    st.pyplot(fig)

    st.divider()
    st.subheader("5. Korelasi Antarfitur Numerik")
    fig, ax = plt.subplots(figsize=(7, 5))
    corr = df[numerical_features + ["output"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig)

# ==========================================
# TAB 3: UJI STATISTIK EKSPLORATIF
# ==========================================
with tab3:
    st.subheader("Uji Mann-Whitney U (Fitur Numerik vs Target)")
    mw_results = []
    for col in numerical_features:
        g0 = df[df["output"] == 0][col].dropna()
        g1 = df[df["output"] == 1][col].dropna()
        stat, p_val = mannwhitneyu(g0, g1, alternative="two-sided")
        mw_results.append({
            "Fitur": col,
            "Median (output=0)": round(g0.median(), 2),
            "Median (output=1)": round(g1.median(), 2),
            "Statistik U": round(stat, 2),
            "p-value": round(p_val, 5),
            "Signifikan (α=0.05)": "Ya" if p_val < 0.05 else "Tidak"
        })
    st.dataframe(pd.DataFrame(mw_results), use_container_width=True)

    st.subheader("Uji Chi-Square (Fitur Kategorikal vs Target)")
    chi_results = []
    for col in categorical_features:
        ct = pd.crosstab(df[col], df["output"])
        chi2, p_val, dof, _ = chi2_contingency(ct)
        chi_results.append({
            "Fitur": col,
            "Chi-Square": round(chi2, 2),
            "DoF": dof,
            "p-value": round(p_val, 5),
            "Signifikan (α=0.05)": "Ya" if p_val < 0.05 else "Tidak"
        })
    st.dataframe(pd.DataFrame(chi_results), use_container_width=True)

# ==========================================
# PERSIAPAN PIPELINE MODELING (CACHED)
# ==========================================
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
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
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
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        results[name] = {
            "model": pipe,
            "cv_roc_auc": cv_scores["test_roc_auc"].mean(),
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
            "y_pred": y_pred,
            "y_proba": y_proba
        }
    return results, X_train, X_test, y_train, y_test

results, X_train, X_test, y_train, y_test = train_models(df, drop_duplicates, test_size, random_state)

# ==========================================
# TAB 4: PEMODELAN & EVALUASI
# ==========================================
with tab4:
    st.subheader("Perbandingan Performa Model (Test Set & 5-Fold CV)")
    metrics_df = pd.DataFrame({
        name: {
            "CV ROC-AUC (5-Fold)": round(res["cv_roc_auc"], 4),
            "Test Accuracy": round(res["accuracy"], 4),
            "Test Precision": round(res["precision"], 4),
            "Test Recall": round(res["recall"], 4),
            "Test F1-Score": round(res["f1"], 4),
            "Test ROC-AUC": round(res["roc_auc"], 4),
        }
        for name, res in results.items()
    }).T
    st.dataframe(metrics_df, use_container_width=True)

    selected_model_name = st.selectbox("Pilih model untuk detail evaluasi:", list(results.keys()))
    res = results[selected_model_name]

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        fig, ax = plt.subplots(figsize=(5, 4))
        cm = confusion_matrix(y_test, res["y_pred"])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Confusion Matrix - {selected_model_name}")
        st.pyplot(fig)

    with col_m2:
        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_estimator(res["model"], X_test, y_test, ax=ax)
        ax.set_title(f"ROC Curve - {selected_model_name}")
        st.pyplot(fig)

    st.subheader(f"Permutation Feature Importance ({selected_model_name})")
    perm = permutation_importance(res["model"], X_test, y_test, n_repeats=10, random_state=random_state, scoring="roc_auc")
    imp_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance Mean": perm.importances_mean
    }).sort_values(by="Importance Mean", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=imp_df, x="Importance Mean", y="Feature", color="teal", ax=ax)
    ax.set_title("Permutation Importance (ROC-AUC)")
    st.pyplot(fig)

# ==========================================
# TAB 5: SIMULASI PREDIKSI INTERAKTIF
# ==========================================
with tab5:
    st.subheader("Simulasi Prediksi Risiko Serangan Jantung")
    pred_model_name = st.selectbox("Gunakan Model:", list(results.keys()), key="pred_model")
    active_model = results[pred_model_name]["model"]

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age (Umur)", 20, 100, int(df["age"].median()))
        sex = c2.selectbox("Sex (0=Perempuan, 1=Laki-laki)", [0, 1])
        cp = c3.selectbox("Chest Pain Type (cp: 0-3)", [0, 1, 2, 3])

        trtbps = c1.number_input("Resting Blood Pressure (trtbps)", 80, 220, int(df["trtbps"].median()))
        chol = c2.number_input("Cholesterol (chol)", 100, 600, int(df["chol"].median()))
        fbs = c3.selectbox("Fasting Blood Sugar > 120 (fbs)", [0, 1])

        restecg = c1.selectbox("Resting ECG (restecg: 0-2)", [0, 1, 2])
        thalachh = c2.number_input("Max Heart Rate (thalachh)", 60, 220, int(df["thalachh"].median()))
        exng = c3.selectbox("Exercise Induced Angina (exng)", [0, 1])

        oldpeak = c1.number_input("ST Depression (oldpeak)", 0.0, 7.0, float(df["oldpeak"].median()), step=0.1)
        slp = c2.selectbox("Slope (slp: 0-2)", [0, 1, 2])
        caa = c3.selectbox("Major Vessels (caa: 0-4)", [0, 1, 2, 3, 4])
        thall = c1.selectbox("Thalassemia (thall: 0-3)", [0, 1, 2, 3])

        submitted = st.form_submit_button("Prediksi Sekarang")

    if submitted:
        input_df = pd.DataFrame([{
            "age": age, "sex": sex, "cp": cp, "trtbps": trtbps, "chol": chol,
            "fbs": fbs, "restecg": restecg, "thalachh": thalachh, "exng": exng,
            "oldpeak": oldpeak, "slp": slp, "caa": caa, "thall": thall
        }])
        prob = active_model.predict_proba(input_df)[0][1]
        pred = active_model.predict(input_df)[0]

        if pred == 1:
            st.error(f"**Hasil Prediksi: Risiko Tinggi (Output = 1)** — Probabilitas: **{prob*100:.2f}%**")
        else:
            st.success(f"**Hasil Prediksi: Risiko Rendah (Output = 0)** — Probabilitas Risiko Tinggi: **{prob*100:.2f}%**")
