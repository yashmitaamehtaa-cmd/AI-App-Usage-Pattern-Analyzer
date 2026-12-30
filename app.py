from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="AI App Usage Analyzer",
    layout="wide",
    initial_sidebar_state="expanded"
)

COLORS = ["#C97B63", "#7F9B8C", "#D4A373", "#8E9AAF", "#B5838D"]

# Consistent light editorial styling across PC and phone
st.markdown(
    """
    <style>
        :root {
            --bg-main: #FAF7F2;
            --bg-surface: #FFFDF9;
            --bg-sidebar: #E8F1F8;
            --bg-pill: #F7FBFE;
            --bg-pill-hover: #DCEBF6;
            --bg-badge: #F3ECE4;
            --border-subtle: #C6DCEF;
            --border-card: #E6DDD3;
            --text-primary: #2B2623;
            --text-muted: #6B5E55;
            --text-badge: #4A3F38;
            --accent-teal: #234E52;
            --accent-teal-hover: #2B5B5C;
            --accent-text: #FFFFFF;
        }

        .stApp {
            background-color: var(--bg-main);
            color: var(--text-primary);
        }
        .block-container {
            padding-top: 2rem;
            padding-left: 1.5rem;
            padding-right: 1.5rem;
            max-width: 1200px;
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border-subtle);
        }
        [data-testid="stSidebar"] * {
            color: var(--text-primary);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] {
            display: flex;
            flex-direction: column;
            gap: 8px;
            width: 100%;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label {
            display: flex !important;
            align-items: center;
            background-color: var(--bg-pill);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 0 14px;
            margin: 0 !important;
            width: 100% !important;
            min-width: 0 !important;
            height: 44px;
            min-height: 44px;
            max-height: 44px;
            box-sizing: border-box;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
            display: none;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label > div:last-child,
        [data-testid="stSidebar"] [data-testid="stRadio"] label p {
            width: 100%;
            min-width: 0;
            margin: 0;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            color: var(--text-primary);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            border-color: var(--accent-teal-hover);
            background-color: var(--bg-pill-hover);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked),
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked):hover {
            background-color: var(--accent-teal);
            border-color: var(--accent-teal);
            color: var(--accent-text) !important;
            font-weight: 600;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) * {
            color: var(--accent-text) !important;
        }

        /* Metrics & Cards */
        [data-testid="stMetric"] {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-card);
            border-radius: 12px;
            padding: 14px 16px;
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"] {
            color: var(--text-primary) !important;
        }
        .user-card {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-card);
            border-radius: 12px;
            padding: 14px 16px;
            margin-bottom: 12px;
        }
        .user-card-name {
            font-size: 16px;
            font-weight: 600;
            color: var(--text-primary);
            margin-bottom: 2px;
        }
        .user-card-sub {
            font-size: 13px;
            color: var(--text-muted);
            margin-bottom: 8px;
        }
        .badge {
            display: inline-block;
            background-color: var(--bg-badge);
            color: var(--text-badge);
            border: 1px solid var(--border-card);
            padding: 3px 9px;
            border-radius: 12px;
            font-size: 12px;
            margin-right: 6px;
            margin-bottom: 4px;
        }

        @media (max-width: 768px) {
            .block-container {
                padding-top: 1.25rem;
                padding-left: 0.9rem;
                padding-right: 0.9rem;
            }
            [data-testid="stMetric"] {
                padding: 10px 12px;
                margin-bottom: 8px;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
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


def style_chart(fig, height: int = 360):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#2B2623"),
        margin=dict(t=42, b=24, l=16, r=16),
    )
    return fig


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
    raise FileNotFoundError("Dataset file not found (dataset/app_usage.csv or AI_App_Usage_Cleaned.xlsx).")


raw_data, data_source = load_data("AI_App_Usage_Cleaned.xlsx", "dataset/app_usage.csv")
available_categories = [c for c in app_columns if c in raw_data.columns]

# Run K-Means upfront so sidebar filters work across all pages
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


# Sidebar
st.sidebar.title("Navigation")

page_icons = {
    "Overview": "◉ Overview",
    "Usage Analysis": "▤ Usage Analysis",
    "ML Predictions": "✦ ML Predictions",
    "About": "ⓘ About",
}

page = st.sidebar.radio(
    "◈ PAGES",
    ["Overview", "Usage Analysis", "ML Predictions", "About"],
    format_func=lambda name: page_icons.get(name, name),
)

st.sidebar.divider()
st.sidebar.subheader("Filters")

selected_categories = st.sidebar.multiselect(
    "App Categories",
    options=available_categories,
    default=available_categories,
    format_func=format_label
)

if not selected_categories:
    st.sidebar.warning("Select at least one category.")
    selected_categories = available_categories

user_types = sorted(data["user_type"].dropna().unique())
selected_types = st.sidebar.multiselect(
    "User Profile",
    options=user_types,
    default=user_types
)

search_query = st.sidebar.text_input("Search by ID, Name or Email").strip().lower()

filtered_data = data.copy()
if selected_types:
    filtered_data = filtered_data[filtered_data["user_type"].isin(selected_types)]

if search_query:
    mask = pd.Series(False, index=filtered_data.index)
    for col in ("user_id", "Name", "Email"):
        if col in filtered_data.columns:
            mask = mask | filtered_data[col].astype(str).str.lower().str.contains(search_query, na=False)
    filtered_data = filtered_data[mask]


# Page Header
st.title("AI App Usage Analyzer")
st.caption(f"Data source: {data_source} | Showing {len(filtered_data)} of {len(data)} users")

if filtered_data.empty:
    st.warning("No records match your filters. Try clearing the search box.")
    st.stop()


# OVERVIEW
if page == "Overview":

    total_usage = float(filtered_data[selected_categories].sum().sum())
    avg_usage_per_user = total_usage / len(filtered_data)
    most_used_app = filtered_data[selected_categories].sum().idxmax()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Users", len(filtered_data))
    col2.metric("Categories", len(selected_categories))
    col3.metric("Total Hours", f"{total_usage:,.1f}")
    col4.metric("Avg / User", f"{avg_usage_per_user:.1f} hrs")

    st.info(
        f"Most used category right now: **{format_label(most_used_app)}** "
        f"({filtered_data[most_used_app].sum():,.1f} hrs total)"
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
            color_discrete_sequence=COLORS,
            text_auto=".1f",
            title="Total Usage by Category",
            labels={"label": "Category", "hours": "Hours"}
        )
        fig_bar.update_layout(showlegend=False)
        st.plotly_chart(style_chart(fig_bar), width="stretch", theme="streamlit")

    with right_col:
        fig_pie = px.pie(
            usage_df,
            names="label",
            values="hours",
            hole=0.45,
            color_discrete_sequence=COLORS,
            title="Usage Share (%)"
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_chart(fig_pie), width="stretch", theme="streamlit")

    st.subheader("Sample Users")
    sample_users = filtered_data.head(6).reset_index(drop=True)
    cols = st.columns(3)
    for idx, row in sample_users.iterrows():
        name = row.get("Name", f"User {idx + 1}")
        user_id = row.get("user_id", f"U-{idx + 1}")
        profile = row.get("user_type", "User")
        ai_tool = row.get("primary_ai_tool", "")
        user_hours = float(row[selected_categories].sum())

        tool_badge = f'<span class="badge">{ai_tool}</span>' if ai_tool else ""
        with cols[idx % 3]:
            st.markdown(
                f"""
                <div class="user-card">
                    <div class="user-card-name">{name}</div>
                    <div class="user-card-sub">ID: {user_id} | {user_hours:.1f} hrs</div>
                    <span class="badge">{profile}</span>{tool_badge}
                </div>
                """,
                unsafe_allow_html=True
            )

    with st.expander("View Full Table & Download Excel"):
        st.dataframe(filtered_data, width="stretch")

        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            filtered_data.to_excel(writer, index=False)

        st.download_button(
            label="Download Excel (.xlsx)",
            data=output.getvalue(),
            file_name="AI_App_Usage_Filtered.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )


# USAGE ANALYSIS
elif page == "Usage Analysis":

    st.subheader("Usage Breakdown")

    available_ai_cols = [c for c in ai_tool_columns if c in filtered_data.columns]
    tab_names = ["Total Hours", "Daily Frequency"]
    if available_ai_cols:
        tab_names.append("AI Tools")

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
            color_discrete_sequence=COLORS,
            title="Total Hours by App Category",
            labels={"label": "Category", "hours": "Total Hours"}
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_chart(fig, height=400), width="stretch", theme="streamlit")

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
                color_discrete_sequence=COLORS,
                title="Average Daily Opens",
                labels={"label": "Category", "avg_opens": "Opens / Day"}
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_chart(fig, height=400), width="stretch", theme="streamlit")
        else:
            st.info("No frequency columns found in this dataset.")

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
                color_discrete_sequence=COLORS,
                title="Average Daily Hours per AI Tool",
                labels={"label": "Tool", "avg_hours": "Hours / Day"}
            )
            fig_ai.update_layout(showlegend=False)
            st.plotly_chart(style_chart(fig_ai, height=400), width="stretch", theme="streamlit")


# ML PREDICTIONS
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
        "Predictor", "User Clusters", "Model Accuracy"
    ])

    with tab_pred:
        st.subheader("Estimate Daily Social Media Opens")
        st.write("Pick a preset or move the sliders to test a user profile:")

        p1, p2, p3 = st.columns(3)
        if p1.button("Light User"):
            st.session_state.update(s_soc=0.5, s_ent=0.5, s_com=0.5, s_gam=0.0, s_pro=1.0)
        if p2.button("Moderate User"):
            st.session_state.update(s_soc=2.0, s_ent=1.5, s_com=1.0, s_gam=1.0, s_pro=2.5)
        if p3.button("Heavy User"):
            st.session_state.update(s_soc=4.5, s_ent=3.5, s_com=3.0, s_gam=3.0, s_pro=4.0)

        c1, c2 = st.columns(2)
        with c1:
            social = st.slider("Social Media (hrs)", 0.0, 24.0, st.session_state.get("s_soc", 2.0), 0.5, key="s_soc")
            entertainment = st.slider("Entertainment (hrs)", 0.0, 24.0, st.session_state.get("s_ent", 1.5), 0.5, key="s_ent")
            communication = st.slider("Communication (hrs)", 0.0, 24.0, st.session_state.get("s_com", 1.0), 0.5, key="s_com")
        with c2:
            gaming = st.slider("Gaming (hrs)", 0.0, 24.0, st.session_state.get("s_gam", 1.0), 0.5, key="s_gam")
            productivity = st.slider("Productivity (hrs)", 0.0, 24.0, st.session_state.get("s_pro", 2.0), 0.5, key="s_pro")
            st.metric(
                "Total Usage",
                f"{social + entertainment + communication + gaming + productivity:.1f} hrs/day"
            )

        if st.button("Predict", type="primary"):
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
            r1.success(f"Estimated Opens: **{prediction:.2f} / day**")
            r2.info(f"User Group: **{pred_user_type}** (Cluster {pred_cluster})")

            st.session_state.prediction_history.append({
                "Social Media": social,
                "Entertainment": entertainment,
                "Communication": communication,
                "Gaming": gaming,
                "Productivity": productivity,
                "Predicted Opens": round(prediction, 2),
                "Group": pred_user_type
            })

            report = pd.DataFrame({
                "Category": [format_label(c) for c in available_categories],
                "Hours": new_user.iloc[0].values
            })
            report["Predicted Opens"] = round(prediction, 2)
            report["Group"] = pred_user_type

            st.download_button(
                label="Download Result (.csv)",
                data=report.to_csv(index=False),
                file_name="prediction_result.csv",
                mime="text/csv"
            )

        st.divider()
        st.subheader("Recent Predictions")
        if st.session_state.prediction_history:
            st.dataframe(pd.DataFrame(st.session_state.prediction_history), width="stretch")
        else:
            st.write("No predictions yet.")

    with tab_cluster:
        st.subheader("K-Means User Clusters")
        fig_scatter = px.scatter(
            filtered_data,
            x="social_media",
            y="productivity",
            color="user_type",
            color_discrete_sequence=COLORS,
            hover_data=[c for c in ["user_id", "Name", "primary_ai_tool"] if c in filtered_data.columns],
            title="Social Media vs Productivity",
            labels={"social_media": "Social Media (hrs)", "productivity": "Productivity (hrs)", "user_type": "Group"}
        )
        st.plotly_chart(style_chart(fig_scatter, height=400), width="stretch", theme="streamlit")

        col_a, col_b = st.columns([2, 3])
        with col_a:
            cluster_cols = [c for c in ["user_id", "Name", "cluster", "user_type"] if c in filtered_data.columns]
            st.dataframe(filtered_data[cluster_cols], width="stretch")
        with col_b:
            counts_df = (
                filtered_data["user_type"]
                .value_counts()
                .reset_index()
                .rename(columns={"user_type": "Group", "count": "Users"})
            )
            fig_counts = px.bar(
                counts_df,
                x="Group",
                y="Users",
                color="Group",
                color_discrete_sequence=COLORS,
                text_auto=True,
                title="Users per Group"
            )
            fig_counts.update_layout(showlegend=False)
            st.plotly_chart(style_chart(fig_counts, height=340), width="stretch", theme="streamlit")

    with tab_perf:
        st.subheader("Random Forest Model")
        st.metric("Cross-Validation MAE", round(mae, 2))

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
            color_discrete_sequence=COLORS
        )
        fig_imp.update_layout(showlegend=False)
        st.plotly_chart(style_chart(fig_imp, height=360), width="stretch", theme="streamlit")
        st.write(f"Top feature: **{imp_df.iloc[-1]['Feature']}**")


# ABOUT
elif page == "About":

    st.subheader("About")
    st.write(
        """
AI App Usage Pattern Analyzer is a Machine Learning project.

**Technologies Used:**
- Python
- Pandas
- Plotly
- Scikit-learn
- Streamlit

**Machine Learning Algorithms:**
- K-Means Clustering
- Random Forest Regression

**Project Objective:**

To analyze application usage patterns and predict
estimated social media opening frequency.
        """
    )
    st.metric("Total Users in Dataset", len(data))

st.markdown("""
<style>
.custom-footer {
    margin-top: 50px;
    padding: 20px 10px 10px 10px;
    border-top: 1px solid #E2E8F0;
    text-align: center;
    color: #64748B;
    font-size: 13px;
    line-height: 1.8;
}
.custom-footer a {
    color: #3B82F6;
    text-decoration: none;
    margin: 0 8px;
    font-weight: 500;
}
.custom-footer a:hover {
    text-decoration: underline;
}
</style>

<div class="custom-footer">
    <div>
        Crafted by Yashmita &amp; teammates &nbsp;•&nbsp; App Usage Analyzer
    </div>
    <div>
        <a href="https://github.com/yashmitaamehtaa-cmd/AI-App-Usage-Pattern-Analyzer" target="_blank">GitHub</a>
        •
        <a href="#top">Back to top ↑</a>
    </div>
</div>
""", unsafe_allow_html=True)
