import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="Tourist Attraction Analysis & Recommendation",
    page_icon="🌴",
    layout="wide",
)

sns.set_theme(style="whitegrid")

CITY_KEYWORDS = {
    "Bali": ["Ubud", "Kuta", "Seminyak", "Nusa Dua", "Sanur", "Pecatu", "Tegalalang", "Tabanan"],
    "Malang": ["Malang", "Pakis", "Jodipan", "Sumbermanjing Wetan", "Lumajang"],
    "Yogyakarta": ["Yogyakarta", "Sleman", "Kulon Progo", "Semanu", "Jl. Boyong Taman Wisata", "Jl. Taman, 55133"],
}

NUM_FEATURES = ["VisitYear", "VisitMonth"]
CAT_FEATURES = ["VisitMode", "CityName", "AttractionType"]
FEATURES = NUM_FEATURES + CAT_FEATURES


def map_city(address: object) -> str:
    addr = str(address).lower()
    for city, keywords in CITY_KEYWORDS.items():
        if any(k.lower() in addr for k in keywords):
            return city
    return "Unknown"


@st.cache_data
def load_data(uploaded_file=None) -> pd.DataFrame:
    if uploaded_file is not None:
        df = pd.read_excel(uploaded_file)
    else:
        default_path = os.path.join("data", "Clean_Dataset.xlsx")
        if not os.path.exists(default_path):
            raise FileNotFoundError(
                "Clean_Dataset.xlsx was not found in 'data/'. Please upload the file from the sidebar."
            )
        df = pd.read_excel(default_path)

    if "CityName" not in df.columns and "AttractionAddress" in df.columns:
        df["CityName"] = df["AttractionAddress"].apply(map_city)

    for col in ["VisitYear", "VisitMonth", "Rating"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["VisitYear", "VisitMonth", "Rating", "VisitMode", "AttractionType", "CityName"])
    df[["VisitYear", "VisitMonth", "Rating"]] = df[["VisitYear", "VisitMonth", "Rating"]].astype(int)
    return df


@st.cache_resource
def train_models(df: pd.DataFrame):
    X = df[FEATURES]
    y = df["Rating"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    preprocessor = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)],
        remainder="passthrough",
    )

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    baseline_pred = baseline.predict(X_test)

    rf_pipe = Pipeline(
        [
            ("prep", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    min_samples_leaf=20,
                    random_state=1,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train, y_train)
    rf_pred = rf_pipe.predict(X_test)

    metrics_df = pd.DataFrame(
        [
            {
                "Model": "Baseline (mean)",
                "MAE": mean_absolute_error(y_test, baseline_pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, baseline_pred)),
                "R2": r2_score(y_test, baseline_pred),
            },
            {
                "Model": "Random Forest",
                "MAE": mean_absolute_error(y_test, rf_pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, rf_pred)),
                "R2": r2_score(y_test, rf_pred),
            },
        ]
    ).round(4)

    perm = permutation_importance(
        rf_pipe,
        X_test,
        y_test,
        n_repeats=10,
        scoring="neg_root_mean_squared_error",
        random_state=1,
    )
    feat_imp_df = (
        pd.DataFrame(
            {
                "Feature": FEATURES,
                "Importance": perm.importances_mean,
                "Std": perm.importances_std,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    return rf_pipe, metrics_df, feat_imp_df


def recommend_attractions(
    df: pd.DataFrame,
    model_pipe: Pipeline,
    city: str,
    month: int,
    year: int,
    visit_mode: str,
    crowd_pref: str,
    top_n: int = 5,
) -> pd.DataFrame:
    city_df = df[df["CityName"] == city]
    if city_df.empty:
        return pd.DataFrame()

    catalog = (
        city_df.groupby(["Attraction", "AttractionType"], as_index=False)
        .agg(
            Historical_Visits=("TransactionId", "count") if "TransactionId" in city_df.columns else ("Rating", "count"),
            Avg_Historical_Rating=("Rating", "mean"),
        )
    )

    # Relative crowd score within the selected city
    max_visits = catalog["Historical_Visits"].max()
    catalog["Crowd_Index"] = catalog["Historical_Visits"] / max_visits if max_visits > 0 else 0.0

    candidate_X = pd.DataFrame(
        {
            "VisitYear": year,
            "VisitMonth": month,
            "VisitMode": visit_mode,
            "CityName": city,
            "AttractionType": catalog["AttractionType"],
        }
    )
    catalog["Predicted_Rating"] = model_pipe.predict(candidate_X)

    # Crowd preference adjustment (soft ranking score)
    if crowd_pref == "Quiet / Off-peak":
        catalog["Recommendation_Score"] = catalog["Predicted_Rating"] - 0.35 * catalog["Crowd_Index"]
    elif crowd_pref == "Popular / Bustling":
        catalog["Recommendation_Score"] = catalog["Predicted_Rating"] + 0.35 * catalog["Crowd_Index"]
    else:
        catalog["Recommendation_Score"] = catalog["Predicted_Rating"]

    catalog["Crowd_Level"] = pd.cut(
        catalog["Crowd_Index"],
        bins=[-0.01, 0.33, 0.66, 1.01],
        labels=["Low", "Moderate", "High"],
    )

    return (
        catalog.sort_values(["Recommendation_Score", "Predicted_Rating"], ascending=False)
        .head(top_n)
        .round({"Avg_Historical_Rating": 2, "Predicted_Rating": 3, "Recommendation_Score": 3})
    )


# --- Header ---
st.title("Tourist Attraction Analysis & Recommendation")
st.caption("Exploring visitor ratings and recommending attractions across Bali, Malang, and Yogyakarta.")

# --- Sidebar ---
st.sidebar.header("Data & Filters")
uploaded_file = st.sidebar.file_uploader("Upload Clean_Dataset.xlsx (optional)", type=["xlsx"])

try:
    df = load_data(uploaded_file)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

cities = sorted(df["CityName"].unique().tolist())
selected_cities = st.sidebar.multiselect("Cities to inspect", cities, default=cities)
filtered_df = df[df["CityName"].isin(selected_cities)] if selected_cities else df

# --- Top KPIs ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Visits", f"{len(filtered_df):,}")
c2.metric("Unique Attractions", f"{filtered_df['Attraction'].nunique():,}")
c3.metric("Average Rating", f"{filtered_df['Rating'].mean():.2f} / 5")
c4.metric("Cities Covered", f"{filtered_df['CityName'].nunique()}")

st.divider()

# --- Tabs ---
tab_eda, tab_model, tab_rec = st.tabs(["Overview & EDA", "Model Evaluation", "Recommendation"])

with tab_eda:
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Top 10 Most Visited Attractions")
        attr_counts = filtered_df["Attraction"].value_counts().head(10)
        attr_pct = (attr_counts / len(filtered_df) * 100).round(2)
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.barplot(x=attr_counts.values, y=attr_counts.index, color="steelblue", ax=ax)
        for i, (cnt, pct) in enumerate(zip(attr_counts.values, attr_pct.values)):
            ax.text(cnt + max(attr_counts.values) * 0.015, i, f"{cnt:,} ({pct}%)", va="center", fontsize=9)
        ax.set(xlabel="Visits", ylabel="", xlim=(0, attr_counts.max() * 1.25))
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        st.subheader("Distribution of Visitor Ratings")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.countplot(data=filtered_df, x="Rating", color="steelblue", ax=ax)
        for p in ax.patches:
            cnt = int(p.get_height())
            pct = cnt / len(filtered_df) * 100 if len(filtered_df) else 0
            ax.annotate(
                f"{cnt:,}\n({pct:.1f}%)",
                (p.get_x() + p.get_width() / 2.0, cnt),
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set(xlabel="Rating", ylabel="Visits", ylim=(0, ax.get_ylim()[1] * 1.18 if ax.get_ylim()[1] else 1))
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    col_m, col_v = st.columns(2)

    with col_m:
        st.subheader("Visits per Month")
        fig, ax = plt.subplots(figsize=(9, 4.5))
        order_month = sorted(filtered_df["VisitMonth"].unique())
        sns.countplot(data=filtered_df, x="VisitMonth", order=order_month, color="steelblue", ax=ax)
        for p in ax.patches:
            cnt = int(p.get_height())
            ax.annotate(f"{cnt:,}", (p.get_x() + p.get_width() / 2.0, cnt), ha="center", va="bottom", fontsize=8.5)
        ax.set(xlabel="Month", ylabel="Visits", ylim=(0, ax.get_ylim()[1] * 1.12 if ax.get_ylim()[1] else 1))
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_v:
        st.subheader("Average Rating by Visit Mode (95% CI)")
        order_mode = (
            filtered_df.groupby("VisitMode")["Rating"]
            .mean()
            .sort_values(ascending=False)
            .index
        )
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(
            data=filtered_df,
            x="VisitMode",
            y="Rating",
            order=order_mode,
            color="steelblue",
            errorbar=("ci", 95),
            ax=ax,
        )
        ax.set(xlabel="Visit Mode", ylabel="Average Rating", ylim=(0, 5.2))
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Average Rating by Attraction Type")
    type_summary = (
        filtered_df.groupby("AttractionType")["Rating"]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=type_summary["mean"], y=type_summary.index, color="steelblue", ax=ax)
    for i, (mean_val, cnt) in enumerate(zip(type_summary["mean"], type_summary["count"])):
        ax.text(mean_val + 0.05, i, f"{mean_val:.3f} (n={cnt:,})", va="center", fontsize=8.5)
    ax.set(xlabel="Average Rating", ylabel="", xlim=(0, 5.7))
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab_model:
    rf_pipe, metrics_df, feat_imp_df = train_models(df)

    st.subheader("Model Performance (Holdout Test Set)")
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.subheader("Permutation Importance (Increase in RMSE)")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=feat_imp_df, x="Importance", y="Feature", color="steelblue", ax=ax)
    ax.set(xlabel="Importance (RMSE increase)", ylabel="Feature")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab_rec:
    rf_pipe, _, _ = train_models(df)
    st.subheader("Recommend Attractions")

    r1, r2, r3, r4 = st.columns(4)
    rec_city = r1.selectbox("City", cities)
    rec_month = r2.selectbox("Visit Month", sorted(df["VisitMonth"].unique().tolist()))
    rec_year = r3.selectbox("Visit Year", sorted(df["VisitYear"].unique().tolist()))
    rec_mode = r4.selectbox("Visit Mode", sorted(df["VisitMode"].unique().tolist()))

    crowd_pref = st.radio(
        "Crowd Preference",
        ["Balanced", "Quiet / Off-peak", "Popular / Bustling"],
        horizontal=True,
    )
    top_n = st.slider("Number of recommendations", min_value=3, max_value=10, value=5)

    recs = recommend_attractions(
        df=df,
        model_pipe=rf_pipe,
        city=rec_city,
        month=int(rec_month),
        year=int(rec_year),
        visit_mode=rec_mode,
        crowd_pref=crowd_pref,
        top_n=top_n,
    )

    if recs.empty:
        st.warning("No attractions available for the selected filters.")
    else:
        st.dataframe(
            recs[
                [
                    "Attraction",
                    "AttractionType",
                    "Crowd_Level",
                    "Historical_Visits",
                    "Avg_Historical_Rating",
                    "Predicted_Rating",
                    "Recommendation_Score",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
