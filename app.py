from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler


# PAGE CONFIGURATION
st.set_page_config(
    page_title="AI App Usage Analyzer",
    page_icon="📌",
    layout="wide",
    initial_sidebar_state="expanded"
)

PASTEL_COLORS = ["#C97B63", "#8FA89B", "#D9A773", "#9AA5B1", "#B5838D"]

# PINTEREST / EDITORIAL STYLING
st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600&family=Plus+Jakarta+Sans:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
            color: #2B2623;
        }
        h1, h2, h3, .editorial-title {
            font-family: 'Fraunces', serif !important;
            letter-spacing: -0.02em;
            color: #2B2623;
        }
        .stApp {
            background-color: #FAF7F2;
        }
        .block-container {
            padding-top: 2rem;
            max-width: 1280px;
        }
        [data-testid="stSidebar"] {
            background-color: #F3ECE4;
            border-right: 1px solid rgba(43, 38, 35, 0.08);
        }
        .editorial-hero {
            background: linear-gradient(135deg, #FFFDF9 0%, #F5EAE1 100%);
            border: 1px solid rgba(43, 38, 35, 0.08);
            border-radius: 24px;
            padding: 24px 28px;
            margin-bottom: 18px;
            box-shadow: 0 10px 28px rgba(43, 38, 35, 0.05);
        }
        .editorial-sub {
            color: #6B5E55;
            font-size: 16px;
            margin: 6px 0 0 0;
        }
        [data-testid="stMetric"], .pin-card {
            background: #FFFDF9;
            border: 1px solid rgba(43, 38, 35, 0.08);
            border-radius: 20px;
            padding: 18px 20px;
            box-shadow: 0 8px 24px rgba(43, 38, 35, 0.04);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }
        [data-testid="stMetric"]:hover, .pin-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 14px 30px rgba(43, 38, 35, 0.09);
        }
        .pin-name {
            font-family: 'Fraunces', serif;
            font-size: 18px;
            font-weight: 600;
            color: #2B2623;
            margin-bottom: 4px;
        }
        .pin-meta {
            font-size: 13px;
            color: #6B5E55;
            margin-bottom: 10px;
        }
        .pin-tag {
            display: inline-block;
            background: #F3ECE4;
            color: #5C4D44;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            margin-right: 6px;
            margin-top: 4px;
        }
        .highlight-banner {
            background: #FFFDF9;
            border-left: 5px solid #C97B63;
            border-top: 1px solid rgba(43, 38, 35, 0.06);
            border-right: 1px solid rgba(43, 38, 35, 0.06);
            border-bottom: 1px solid rgba(43, 38, 35, 0.06);
            border-radius: 16px;
            padding: 14px 18px;
            margin-bottom: 16px;
            color: #2B2623;
        }
        .stButton > button[kind="primary"] {
            background: #C97B63;
            color: #FFFDF9;
            border: none;
            border-radius: 999px;
            padding: 0.55rem 1.4rem;
            font-weight: 600;
        }
        .stButton > button[kind="primary"]:hover {
            background: #B46750;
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

ai_tool_columns = [
    "chatgpt_hours",
    "gemini_hours",
    "copilot_hours",
    "claude_hours",
    "perplexity_hours"
]


def format_label(col_name: str) -> str:
    return (
        col_name.replace("_frequency", "")
        .replace("_hours", "")
        .replace("_", " ")
        .title()
    )


def style_fig(fig, height: int = 380):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans", color="#2B2623"),
        margin=dict(t=48, b=28, l=18, r=18),
    )
    return fig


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


raw_data, data_source = load_data("AI_App_Usage_Cleaned.xlsx", "dataset/app_usage.csv")
available_categories = [c for c in app_columns if c in raw_data.columns]

# COMPUTE CLUSTERS GLOBALLY SO SIDEBAR FILTER WORKS ON EVERY PAGE
data = raw_data.copy()
X_all = data[available_categories].fillna(0)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_all)

n_clusters = min(3, len(data))
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
data["cluster"] = kmeans.fit_predict(X_scaled)

cluster_means = data.groupby("cluster")[available_categories].sum().sum(axis=1).sort_values()
labels_pool = ["Light User", "Moderate User", "Heavy User"]
cluster_label_map = {
    cluster_idx: labels_pool[i] if i < len(labels_pool) else f"Cluster {cluster_idx}"
    for i, cluster_idx in enumerate(cluster_means.index)
}
data["user_type"] = data["cluster"].map(cluster_label_map)


# SIDEBAR NAVIGATION & FILTERS
st.sidebar.title("📌 AI App Board")

page = st.sidebar.radio(
    "Project Navigation",
    ["Dashboard", "Usage Analysis", "ML Predictions", "About Project"]
)

st.sidebar.divider()
st.sidebar.subheader("Interactive Filters")

selected_categories = st.sidebar.multiselect(
    "Select App Categories",
    options=available_categories,
    default=available_categories,
    format_func=format_label
)

if not selected_categories:
    st.sidebar.warning("Please select at least one category.")
    selected_categories = available_categories

user_types = sorted(data["user_type"].dropna().unique())
selected_types = st.sidebar.multiselect(
    "User Profiles",
    options=user_types,
    default=user_types
)

search_query = st.sidebar.text_input("Search User (ID / Name / Email)").strip().lower()

filtered_data = data.copy()
if selected_types:
    filtered_data = filtered_data[filtered_data["user_type"].isin(selected_types)]

if search_query:
    mask = pd.Series(False, index=filtered_data.index)
    for col in ("user_id", "Name", "Email"):
        if col in filtered_data.columns:
            mask = mask | filtered_data[col].astype(str).str.lower().str.contains(search_query, na=False)
    filtered_data = filtered_data[mask]


# HERO HEADER
st.markdown(
    f"""
    <div class="editorial-hero">
        <h1 style="margin:0;">AI App Usage Pattern Analyzer</h1>
        <p class="editorial-sub">
            Editorial machine learning board for exploring mobile AI app usage, user pins, and daily habits.
        </p>
        <div style="margin-top:10px;">
            <span class="pin-tag">Source: {data_source}</span>
            <span class="pin-tag">Showing {len(filtered_data)} / {len(data)} Participants</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

if filtered_data.empty:
    st.warning("No users match your current filters. Clear the search box or select more profiles.")
    st.stop()


# ==========================================
# DASHBOARD PAGE
# ==========================================
if page == "Dashboard":

    col1, col2, col3, col4 = st.columns(4)

    total_usage = float(filtered_data[selected_categories].sum().sum())
    avg_usage_per_user = total_usage / len(filtered_data)
    most_used_app = filtered_data[selected_categories].sum().idxmax()

    col1.metric("Filtered Participants", len(filtered_data))
    col2.metric("Selected Categories", len(selected_categories))
    col3.metric("Total Usage (Hours)", f"{total_usage:,.1f}")
    col4.metric("Avg Usage / User", f"{avg_usage_per_user:.1f} hrs")

    st.markdown(
        f"""
        <div class="highlight-banner">
            <strong>Top Category (Filtered):</strong> {format_label(most_used_app)}
            with <strong>{filtered_data[most_used_app].sum():,.1f}</strong> total hours
        </div>
        """,
        unsafe_allow_html=True
    )

    usage_df = (
        filtered_data[selected_categories]
        .sum()
        .reset_index()
        .rename(columns={"index": "category", 0: "hours"})
    )
    usage_df["label"] = usage_df["category"].map(format_label)

    left_col, right_col = st.columns([3, 2])

    with left_col:
        fig_bar = px.bar(
            usage_df,
            x="label",
            y="hours",
            color="label",
            color_discrete_sequence=PASTEL_COLORS,
            text_auto=".1f",
            title="App Usage Comparison",
            labels={"label": "Category", "hours": "Total Hours"}
        )
        fig_bar.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_bar), width="stretch")

    with right_col:
        fig_pie = px.pie(
            usage_df,
            names="label",
            values="hours",
            hole=0.48,
            color_discrete_sequence=PASTEL_COLORS,
            title="Usage Share (%)"
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_fig(fig_pie), width="stretch")

    # PINTEREST-STYLE USER PROFILE PINS
    st.subheader("Participant Pin Board")
    pin_preview = filtered_data.head(6).reset_index(drop=True)
    pin_cols = st.columns(3)
    for idx, row in pin_preview.iterrows():
        name = row.get("Name", f"Participant {idx + 1}")
        user_id = row.get("user_id", f"U-{idx + 1}")
        profile = row.get("user_type", "User")
        ai_tool = row.get("primary_ai_tool", "AI App")
        user_hours = float(row[selected_categories].sum()) if selected_categories else 0.0
        with pin_cols[idx % 3]:
            st.markdown(
                f"""
                <div class="pin-card">
                    <div class="pin-name">{name}</div>
                    <div class="pin-meta">ID: {user_id} · {user_hours:.1f} hrs selected</div>
                    <span class="pin-tag">{profile}</span>
                    <span class="pin-tag">{ai_tool}</span>
                </div>
                """,
                unsafe_allow_html=True
            )

    with st.expander("Preview Filtered Dataset & Download"):
        st.dataframe(filtered_data, width="stretch")

        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            filtered_data.to_excel(writer, index=False)

        st.download_button(
            label="📥 Download Filtered Dataset (.xlsx)",
            data=output.getvalue(),
            file_name="AI_App_Usage_Filtered.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )


# ==========================================
# USAGE ANALYSIS PAGE
# ==========================================
elif page == "Usage Analysis":

    st.subheader("AI Application Usage Analysis")

    available_ai_cols = [c for c in ai_tool_columns if c in filtered_data.columns]
    tab_names = ["Total Usage Hours", "Average Daily Frequency"]
    if available_ai_cols:
        tab_names.append("AI Tools Comparison")

    tabs = st.tabs(tab_names)

    with tabs[0]:
        app_usage = (
            filtered_data[selected_categories]
            .sum()
            .sort_values(ascending=False)
            .reset_index()
            .rename(columns={"index": "category", 0: "hours"})
        )
        app_usage["label"] = app_usage["category"].map(format_label)

        fig = px.bar(
            app_usage,
            x="label",
            y="hours",
            text_auto=".1f",
            color="label",
            color_discrete_sequence=PASTEL_COLORS,
            title="Total Usage by App Category",
            labels={"label": "App Category", "hours": "Total Hours"}
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, height=420), width="stretch")

    with tabs[1]:
        selected_freq_cols = [
            f"{c}_frequency" for c in selected_categories if f"{c}_frequency" in filtered_data.columns
        ]
        if selected_freq_cols:
            freq_df = (
                filtered_data[selected_freq_cols]
                .mean()
                .sort_values(ascending=False)
                .reset_index()
                .rename(columns={"index": "category", 0: "avg_opens"})
            )
            freq_df["label"] = freq_df["category"].map(format_label)

            fig = px.bar(
                freq_df,
                x="label",
                y="avg_opens",
                text_auto=".1f",
                color="label",
                color_discrete_sequence=PASTEL_COLORS,
                title="Average Daily Opening Frequency",
                labels={"label": "App Category", "avg_opens": "Average Opens / Day"}
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig, height=420), width="stretch")
        else:
            st.info("Frequency columns are not available in this dataset.")

    if available_ai_cols:
        with tabs[2]:
            ai_df = (
                filtered_data[available_ai_cols]
                .mean()
                .sort_values(ascending=False)
                .reset_index()
                .rename(columns={"index": "tool", 0: "avg_hours"})
            )
            ai_df["label"] = ai_df["tool"].map(format_label)

            fig_ai = px.bar(
                ai_df,
                x="label",
                y="avg_hours",
                text_auto=".2f",
                color="label",
                color_discrete_sequence=PASTEL_COLORS,
                title="Average Hours by AI Tool",
                labels={"label": "AI Tool", "avg_hours": "Avg Hours / Day"}
            )
            fig_ai.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig_ai, height=420), width="stretch")


# ==========================================
# ML PREDICTIONS PAGE
# ==========================================
elif page == "ML Predictions":

    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    y = data["social_media_frequency"]
    frequency_model = RandomForestRegressor(n_estimators=100, random_state=42)
    frequency_model.fit(X_all, y)

    cv_splits = min(5, len(data))
    if cv_splits >= 2:
        scores = cross_val_score(
            frequency_model, X_all, y, cv=cv_splits, scoring="neg_mean_absolute_error"
        )
        mae = -scores.mean()
    else:
        mae = 0.0

    tab_pred, tab_cluster, tab_perf = st.tabs([
        "🎯 Live Predictor", "👥 User Clustering", "📈 Model Performance"
    ])

    with tab_pred:
        st.subheader("Predict Daily Social Media Opening Frequency")
        st.write("Use a quick preset or adjust the sliders below:")

        p1, p2, p3 = st.columns(3)
        if p1.button("Light User Preset"):
            st.session_state.update(s_soc=0.5, s_ent=0.5, s_com=0.5, s_gam=0.0, s_pro=1.0)
        if p2.button("Balanced User Preset"):
            st.session_state.update(s_soc=2.0, s_ent=1.5, s_com=1.0, s_gam=1.0, s_pro=2.5)
        if p3.button("Heavy User Preset"):
            st.session_state.update(s_soc=4.5, s_ent=3.5, s_com=3.0, s_gam=3.0, s_pro=4.0)

        c1, c2 = st.columns(2)
        with c1:
            social = st.slider("Social Media Hours", 0.0, 24.0, st.session_state.get("s_soc", 2.0), 0.5, key="s_soc")
            entertainment = st.slider("Entertainment Hours", 0.0, 24.0, st.session_state.get("s_ent", 1.5), 0.5, key="s_ent")
            communication = st.slider("Communication Hours", 0.0, 24.0, st.session_state.get("s_com", 1.0), 0.5, key="s_com")
        with c2:
            gaming = st.slider("Gaming Hours", 0.0, 24.0, st.session_state.get("s_gam", 1.0), 0.5, key="s_gam")
            productivity = st.slider("Productivity Hours", 0.0, 24.0, st.session_state.get("s_pro", 2.0), 0.5, key="s_pro")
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
            st.info("No predictions made yet. Use a preset or sliders above and click Predict!")

    with tab_cluster:
        st.subheader("User Clustering Results (K-Means)")
        fig_scatter = px.scatter(
            filtered_data,
            x="social_media",
            y="productivity",
            color="user_type",
            color_discrete_sequence=PASTEL_COLORS,
            hover_data=[c for c in ["user_id", "Name", "primary_ai_tool"] if c in filtered_data.columns],
            title="Clusters: Social Media vs Productivity",
            labels={"social_media": "Social Media Hours", "productivity": "Productivity Hours", "user_type": "Profile"}
        )
        st.plotly_chart(style_fig(fig_scatter, height=420), width="stretch")

        col_a, col_b = st.columns([2, 3])
        with col_a:
            cluster_cols = [c for c in ["user_id", "Name", "cluster", "user_type"] if c in filtered_data.columns]
            st.dataframe(filtered_data[cluster_cols], width="stretch")
        with col_b:
            counts_df = (
                filtered_data["user_type"]
                .value_counts()
                .reset_index()
                .rename(columns={"user_type": "Profile", "count": "Users"})
            )
            fig_counts = px.bar(
                counts_df,
                x="Profile",
                y="Users",
                color="Profile",
                color_discrete_sequence=PASTEL_COLORS,
                text_auto=True,
                title="User Profile Distribution"
            )
            fig_counts.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig_counts, height=360), width="stretch")

    with tab_perf:
        st.subheader("Random Forest Model Performance")
        st.metric("Average Cross-Validation MAE", round(mae, 2))

        imp_df = (
            pd.Series(
                frequency_model.feature_importances_,
                index=[format_label(c) for c in available_categories]
            )
            .sort_values(ascending=True)
            .reset_index()
            .rename(columns={"index": "Feature", 0: "Importance"})
        )
        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Feature Importance",
            color="Feature",
            color_discrete_sequence=PASTEL_COLORS
        )
        fig_imp.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig_imp, height=380), width="stretch")
        st.write(f"**Most influential feature:** {imp_df.iloc[-1]['Feature']}")


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================
elif page == "About Project":

    st.markdown(
        """
        <div class="pin-card">
            <h3 style="margin-top:0;">About This Project</h3>
            <p>
                <strong>AI App Usage Pattern Analyzer</strong> is an interactive Machine Learning board
                designed to explore mobile AI application usage patterns across five core categories.
            </p>
            <p>
                <strong>Stack:</strong> Python, Pandas, Plotly, Scikit-learn (K-Means & Random Forest), Streamlit.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.metric("Current Dataset Participants", len(data))


# FOOTER
st.divider()
st.markdown(
    """
    <div style="text-align:center; color:#6B5E55; padding:10px;">
    <strong>AI App Usage Pattern Analyzer</strong> · Editorial Board Edition<br>
    © 2026 AI App Usage Analyzer
    </div>
    """,
    unsafe_allow_html=True
)
