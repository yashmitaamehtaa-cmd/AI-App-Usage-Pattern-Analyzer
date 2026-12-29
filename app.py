from pathlib import Path
from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler


# PAGE CONFIGURATION
st.set_page_config(
    page_title="AI App Usage Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM STYLING
st.markdown(
    """
    <style>
    .metric-card {
        background-color: rgba(28, 131, 225, 0.08);
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #1C83E1;
    }
    </style>
    """,
    unsafe_allow_html=True
)

app_columns = [
    "social_media",
    "entertainment",
    "communication",
    "gaming",
    "productivity"
]

frequency_columns = [
    "social_media_frequency",
    "entertainment_frequency",
    "communication_frequency",
    "gaming_frequency",
    "productivity_frequency"
]


# CACHED DATA LOADER (prefers 100-user CSV if synced, else Excel)
@st.cache_data
def load_data(excel_path: str, csv_path: str) -> tuple[pd.DataFrame, str]:
    excel_file = Path(excel_path)
    csv_file = Path(csv_path)

    excel_df = pd.read_excel(excel_file) if excel_file.exists() else None
    csv_df = pd.read_csv(csv_file) if csv_file.exists() else None

    if csv_df is not None and (excel_df is None or len(csv_df) > len(excel_df)):
        return csv_df, str(csv_file)
    if excel_df is not None:
        return excel_df, str(excel_file)
    raise FileNotFoundError("Neither AI_App_Usage_Cleaned.xlsx nor dataset/app_usage.csv was found.")


data, data_source = load_data("AI_App_Usage_Cleaned.xlsx", "dataset/app_usage.csv")


# SIDEBAR NAVIGATION & FILTERS
st.sidebar.title("📊 AI App Analyzer")

page = st.sidebar.radio(
    "Project Navigation",
    ["Dashboard", "Usage Analysis", "ML Predictions", "About Project"]
)

st.sidebar.divider()
st.sidebar.subheader("Interactive Filters")

available_categories = [c for c in app_columns if c in data.columns]

selected_categories = st.sidebar.multiselect(
    "Select App Categories",
    options=available_categories,
    default=available_categories,
    format_func=lambda x: x.replace("_", " ").title()
)

if not selected_categories:
    st.sidebar.warning("Please select at least one category.")
    selected_categories = available_categories


# HELPER FOR CLEAN LABELS
def format_label(col_name: str) -> str:
    return col_name.replace("_frequency", "").replace("_", " ").title()


# HEADER
st.title("AI App Usage Pattern Analyzer")
st.markdown(
    """
    <p style="color: gray; font-size: 17px;">
    Interactive machine learning dashboard for exploring mobile AI app usage patterns.
    </p>
    """,
    unsafe_allow_html=True
)
st.caption(f"Active dataset source: `{data_source}` ({len(data)} participants)")


# ==========================================
# DASHBOARD PAGE
# ==========================================
if page == "Dashboard":

    col1, col2, col3, col4 = st.columns(4)

    total_usage = float(data[selected_categories].sum().sum())
    avg_usage_per_user = total_usage / len(data) if len(data) > 0 else 0
    most_used_app = data[selected_categories].sum().idxmax()

    col1.metric("Total Participants", len(data))
    col2.metric("Selected Categories", len(selected_categories))
    col3.metric("Total Usage (Hours)", f"{total_usage:,.1f}")
    col4.metric("Avg Usage / User", f"{avg_usage_per_user:.1f} hrs")

    st.divider()

    st.success(
        f"**Top Category (Filtered):** {format_label(most_used_app)} "
        f"with {data[most_used_app].sum():,.1f} total hours"
    )

    left_col, right_col = st.columns([3, 2])

    with left_col:
        st.subheader("App Usage Comparison")
        usage_data = data[selected_categories].sum()
        usage_data.index = [format_label(c) for c in usage_data.index]
        st.bar_chart(usage_data, color="#1C83E1")

    with right_col:
        st.subheader("Usage Share (%)")
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_alpha(0.0)
        ax.set_facecolor("none")

        _, _, autotexts = ax.pie(
            usage_data.values,
            labels=usage_data.index,
            autopct="%1.1f%%",
            startangle=90,
            textprops=dict(color="gray", fontsize=10)
        )
        for autotext in autotexts:
            autotext.set_color("white")
            autotext.set_weight("bold")

        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Preview Raw Dataset & Download"):
        st.dataframe(data, width="stretch")

        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            data.to_excel(writer, index=False)

        st.download_button(
            label="📥 Download Cleaned Dataset (.xlsx)",
            data=output.getvalue(),
            file_name="AI_App_Usage_Data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )


# ==========================================
# USAGE ANALYSIS PAGE
# ==========================================
elif page == "Usage Analysis":

    st.subheader("AI Application Usage Analysis")

    tab1, tab2 = st.tabs(["Total Usage Hours", "Average Daily Frequency"])

    with tab1:
        app_usage = data[selected_categories].sum().sort_values(ascending=False)
        labels = [format_label(c) for c in app_usage.index]

        fig, ax = plt.subplots(figsize=(10, 4.5))
        bars = ax.bar(labels, app_usage.values, color="#1C83E1", edgecolor="none", width=0.6)

        ax.set_title("Total Usage by App Category", fontsize=13, fontweight="bold", pad=12)
        ax.set_ylabel("Total Hours")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, height,
                f"{height:.1f}", ha="center", va="bottom", fontsize=9
            )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab2:
        selected_freq_cols = [
            f"{c}_frequency" for c in selected_categories if f"{c}_frequency" in data.columns
        ]
        if selected_freq_cols:
            frequency_avg = data[selected_freq_cols].mean().sort_values(ascending=False)
            freq_labels = [format_label(c) for c in frequency_avg.index]

            fig, ax = plt.subplots(figsize=(10, 4.5))
            bars = ax.bar(freq_labels, frequency_avg.values, color="#00C49F", edgecolor="none", width=0.6)

            ax.set_title("Average Daily Opening Frequency", fontsize=13, fontweight="bold", pad=12)
            ax.set_ylabel("Average Opens / Day")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2, height,
                    f"{height:.1f}", ha="center", va="bottom", fontsize=9
                )

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Frequency columns are not available in this dataset.")


# ==========================================
# ML PREDICTIONS PAGE
# ==========================================
elif page == "ML Predictions":

    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    X = data[available_categories].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_clusters = min(3, len(data))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    data = data.copy()
    data["cluster"] = kmeans.fit_predict(X_scaled)

    cluster_means = data.groupby("cluster")[available_categories].sum().sum(axis=1).sort_values()
    labels_pool = ["Light User", "Moderate User", "Heavy User"]
    cluster_label_map = {
        cluster_idx: labels_pool[i] if i < len(labels_pool) else f"Cluster {cluster_idx}"
        for i, cluster_idx in enumerate(cluster_means.index)
    }
    data["user_type"] = data["cluster"].map(cluster_label_map)

    y = data["social_media_frequency"]
    frequency_model = RandomForestRegressor(n_estimators=100, random_state=42)
    frequency_model.fit(X, y)

    cv_splits = min(5, len(data))
    if cv_splits >= 2:
        scores = cross_val_score(
            frequency_model, X, y, cv=cv_splits, scoring="neg_mean_absolute_error"
        )
        mae = -scores.mean()
    else:
        mae = 0.0

    tab_pred, tab_cluster, tab_perf = st.tabs([
        "🎯 Live Predictor", "👥 User Clustering", "📈 Model Performance"
    ])

    with tab_pred:
        st.subheader("Predict Daily Social Media Opening Frequency")
        st.write("Adjust the sliders below to simulate a user's daily app usage:")

        c1, c2 = st.columns(2)
        with c1:
            social = st.slider("Social Media Hours", 0.0, 24.0, 2.0, 0.5)
            entertainment = st.slider("Entertainment Hours", 0.0, 24.0, 1.5, 0.5)
            communication = st.slider("Communication Hours", 0.0, 24.0, 1.0, 0.5)
        with c2:
            gaming = st.slider("Gaming Hours", 0.0, 24.0, 1.0, 0.5)
            productivity = st.slider("Productivity Hours", 0.0, 24.0, 2.0, 0.5)
            st.metric(
                "Total Simulated Usage",
                f"{social + entertainment + communication + gaming + productivity:.1f} hrs/day"
            )

        if st.button("🚀 Predict Frequency & User Type", type="primary"):
            full_input = {
                "social_media": social,
                "entertainment": entertainment,
                "communication": communication,
                "gaming": gaming,
                "productivity": productivity,
            }
            new_user = pd.DataFrame(
                [[full_input[c] for c in available_categories]],
                columns=available_categories
            )

            prediction = float(frequency_model.predict(new_user)[0])
            new_user_scaled = scaler.transform(new_user)
            pred_cluster = int(kmeans.predict(new_user_scaled)[0])
            pred_user_type = cluster_label_map[pred_cluster]

            r1, r2 = st.columns(2)
            r1.success(f"**Predicted Opening Frequency:** {prediction:.2f} opens/day")
            r2.info(f"**Estimated User Profile:** {pred_user_type} (Cluster {pred_cluster})")

            st.session_state.prediction_history.append({
                "Social Media": social,
                "Entertainment": entertainment,
                "Communication": communication,
                "Gaming": gaming,
                "Productivity": productivity,
                "Predicted Opens": round(prediction, 2),
                "User Type": pred_user_type
            })

            report = pd.DataFrame({
                "App Category": [format_label(c) for c in available_categories],
                "Usage Hours": new_user.iloc[0].values
            })
            report["Predicted Frequency"] = round(prediction, 2)
            report["User Profile"] = pred_user_type

            st.download_button(
                label="📥 Download Prediction Report (.csv)",
                data=report.to_csv(index=False),
                file_name="AI_Prediction_Report.csv",
                mime="text/csv"
            )

        st.divider()
        st.subheader("Prediction History")
        if st.session_state.prediction_history:
            st.dataframe(pd.DataFrame(st.session_state.prediction_history), width="stretch")
        else:
            st.info("No predictions made yet. Use the sliders above and click Predict!")

    with tab_cluster:
        st.subheader("User Clustering Results (K-Means)")
        col_a, col_b = st.columns([2, 3])
        with col_a:
            cluster_cols = [c for c in ["user_id", "Name", "cluster", "user_type"] if c in data.columns]
            st.dataframe(data[cluster_cols], width="stretch")
        with col_b:
            st.bar_chart(data["user_type"].value_counts(), color="#FF8042")

    with tab_perf:
        st.subheader("Random Forest Model Performance")
        st.metric("Average Cross-Validation MAE", round(mae, 2))

        importance_data = pd.Series(
            frequency_model.feature_importances_,
            index=[format_label(c) for c in available_categories]
        ).sort_values(ascending=False)

        st.subheader("Feature Importance")
        st.bar_chart(importance_data, color="#00C49F")
        st.write(f"**Most influential feature:** {importance_data.idxmax()}")


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================
elif page == "About Project":

    st.subheader("About This Project")

    st.write(
        """
        **AI App Usage Pattern Analyzer** is an interactive Machine Learning project designed
        to analyze mobile AI application usage patterns across five core categories.

        **Technologies Used:**
        - Python, Pandas & Matplotlib
        - Scikit-learn (K-Means Clustering & Random Forest Regression)
        - Streamlit

        **Key Features:**
        - Interactive sidebar filtering and tabbed navigation
        - Dynamic KPI metrics & distribution charts
        - Real-time user profiling and opening frequency prediction
        - Exportable cleaned datasets and CSV prediction reports
        """
    )

    st.metric("Current Dataset Participants", len(data))


# FOOTER
st.divider()
st.markdown(
    """
    <div style="text-align:center; color:gray; padding:10px;">
    <strong>AI App Usage Pattern Analyzer</strong> | Python · Pandas · Scikit-learn · Streamlit<br>
    © 2026 AI App Usage Analyzer
    </div>
    """,
    unsafe_allow_html=True
)
