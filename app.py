from io import BytesIO
from pathlib import Path
import html

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------
# PAGE + THEME
# ------------------------------------------------------------
st.set_page_config(
    page_title="AI Usage Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

BG = "#17171D"
PANEL = "#22222B"
PANEL_ALT = "#292934"
PINK = "#E8A5B8"
PINK_DARK = "#C97994"
LAVENDER = "#B9B2E8"
GOLD = "#D9BD91"
TEXT = "#F5F0F3"
MUTED = "#AAA3AD"
COLORS = [PINK, LAVENDER, GOLD, "#91B8B0", "#D69BCB", "#A9B9D8"]

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root {{
        --bg: {BG}; --panel: {PANEL}; --pink: {PINK}; --text: {TEXT}; --muted: {MUTED};
    }}
    html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; }}
    .stApp {{ background: radial-gradient(circle at 82% 0%, #332631 0%, {BG} 34%); color: {TEXT}; }}
    [data-testid="stHeader"] {{ background: rgba(23,23,29,.78); }}
    [data-testid="stSidebar"] {{ background: #1D1D25; border-right: 1px solid #37313A; }}
    [data-testid="stSidebar"] * {{ color: {TEXT}; }}
    .block-container {{ padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1500px; }}
    h1, h2, h3 {{ font-family: 'Manrope', sans-serif !important; letter-spacing: -.5px; color: {TEXT}; }}
    h1 {{ font-size: 2.15rem !important; font-weight: 800 !important; }}
    h2 {{ font-size: 1.45rem !important; font-weight: 750 !important; }}
    h3 {{ font-size: 1.08rem !important; font-weight: 700 !important; }}
    p, label, .stMarkdown {{ color: {TEXT}; }}
    [data-testid="stMetric"] {{
        background: linear-gradient(145deg, #2B2832, #22222B);
        border: 1px solid #4A3945; border-radius: 17px; padding: 17px 18px;
        box-shadow: 0 8px 24px rgba(0,0,0,.12);
    }}
    [data-testid="stMetricLabel"] {{ color: {MUTED} !important; }}
    [data-testid="stMetricValue"] {{ color: {TEXT} !important; font-family: 'Manrope'; }}
    [data-testid="stMetricDelta"] {{ color: {PINK} !important; }}
    div[data-testid="stTabs"] button {{ color: {MUTED}; font-weight: 600; }}
    div[data-testid="stTabs"] button[aria-selected="true"] {{
        color: {PINK} !important; border-bottom-color: {PINK} !important;
    }}
    .hero {{
        padding: 25px 28px; border: 1px solid #59404D; border-radius: 22px;
        background: linear-gradient(115deg, #342832 0%, #292631 55%, #252733 100%);
        margin: 4px 0 22px 0; box-shadow: 0 12px 35px rgba(0,0,0,.16);
    }}
    .hero-kicker {{ color: {PINK}; text-transform: uppercase; letter-spacing: 2px;
        font-size: 11px; font-weight: 700; margin-bottom: 8px; }}
    .hero-title {{ color: {TEXT}; font: 800 28px 'Manrope'; margin-bottom: 6px; }}
    .hero-sub {{ color: #C7BBC4; font-size: 14px; }}
    .section-note {{ color: {MUTED}; font-size: 13px; margin-top: -7px; margin-bottom: 15px; }}
    .app-card {{
        background: linear-gradient(145deg, #302A35, #24242D);
        border: 1px solid #493B49; border-radius: 17px; padding: 16px;
        min-height: 132px; margin-bottom: 10px;
    }}
    .app-name {{ color: {TEXT}; font-size: 15px; font-weight: 700; }}
    .app-hours {{ color: {PINK}; font: 800 25px 'Manrope'; margin: 9px 0 2px; }}
    .app-caption {{ color: {MUTED}; font-size: 11px; }}
    .pill {{
        display:inline-block; padding:4px 9px; border-radius:20px;
        background:#44313D; color:{PINK}; font-size:11px; font-weight:700;
    }}
    .info-panel {{
        background: {PANEL}; border: 1px solid #3D3540; border-radius: 16px;
        padding: 16px 18px; margin: 8px 0 14px;
    }}
    .small-muted {{ color: {MUTED}; font-size: 12px; }}
    div.stButton > button, div.stDownloadButton > button {{
        border-radius: 11px; border: 1px solid #765063; background: #3A2B36;
        color: {TEXT}; font-weight: 650; transition: .2s ease;
    }}
    div.stButton > button:hover, div.stDownloadButton > button:hover {{
        border-color: {PINK}; color: white; background: #513546;
    }}
    [data-baseweb="select"] > div, [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div {{
        background: #292832 !important; border-color: #4B414C !important; border-radius: 10px !important;
    }}
    [data-testid="stDataFrame"] {{ border: 1px solid #403944; border-radius: 12px; overflow: hidden; }}
    hr {{ border-color: #3B3540 !important; }}
    .stAlert {{ border-radius: 12px; }}
    footer {{ visibility: hidden; }}

    .pf-wrap {{
        margin-top: 56px;
        padding-bottom: 16px;
    }}
    .pf-box {{
        max-width: 640px;
        margin: 0 auto;
        padding: 24px 20px;
        background: {PANEL};
        border: 1px dashed #4A3945;
        border-radius: 16px;
        text-align: center;
    }}
    .pf-script {{
        font-family: 'Instrument Serif', Georgia, serif;
        font-style: italic;
        font-size: 21px;
        color: {TEXT};
        letter-spacing: 0.3px;
        margin-bottom: 4px;
    }}
    .pf-sub {{
        font-family: 'DM Sans', sans-serif;
        font-size: 12px;
        color: {MUTED};
        margin-bottom: 12px;
    }}
    .pf-links a {{
        color: {PINK};
        text-decoration: none;
        font-size: 12px;
        margin: 0 10px;
        padding-bottom: 2px;
        border-bottom: 1px solid transparent;
        transition: border-color 0.2s ease;
    }}
    .pf-links a:hover {{
        border-bottom: 1px solid {PINK};
    }}
    .pf-sep {{
        color: #4A3945;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

APP_CATEGORIES = [
    "social_media",
    "entertainment",
    "communication",
    "gaming",
    "productivity"
]

AI_TOOL_COLUMNS = [
    "chatgpt_hours",
    "gemini_hours",
    "copilot_hours",
    "claude_hours",
    "perplexity_hours"
]

AI_LABELS = {
    "chatgpt_hours": "ChatGPT",
    "gemini_hours": "Gemini",
    "copilot_hours": "Copilot",
    "claude_hours": "Claude",
    "perplexity_hours": "Perplexity",
}


def format_label(value):
    return str(value).replace("_frequency", "").replace("_hours", "").replace("_", " ").title()


def safe_name(row, index):
    for col in ["Name", "name", "user_name"]:
        if col in row.index and pd.notna(row[col]) and str(row[col]).strip():
            return str(row[col]).strip()
    return f"User {index + 1}"


def style_chart(fig, height=360):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="DM Sans"),
        margin=dict(t=55, b=28, l=18, r=18),
        title=dict(font=dict(size=16, color=TEXT, family="Manrope")),
        legend=dict(font=dict(color=TEXT)),
        xaxis=dict(gridcolor="#393540", zerolinecolor="#393540"),
        yaxis=dict(gridcolor="#393540", zerolinecolor="#393540"),
        hoverlabel=dict(bgcolor="#292832", font_color=TEXT),
    )
    fig.update_traces(marker_cornerradius=8, selector=dict(type="bar"))
    return fig


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
@st.cache_data
def load_data(excel_path, csv_path, uploaded_bytes=None, uploaded_name=None):

    if uploaded_bytes is not None:
        if uploaded_name.lower().endswith(".xlsx"):
            return pd.read_excel(BytesIO(uploaded_bytes)), uploaded_name
        return pd.read_csv(BytesIO(uploaded_bytes)), uploaded_name

    excel_file = Path(excel_path)
    csv_file = Path(csv_path)

    excel_df = pd.read_excel(excel_file) if excel_file.exists() else None
    csv_df = pd.read_csv(csv_file) if csv_file.exists() else None

    # CSV is given priority so the latest dataset is loaded
    if csv_df is not None:
        return csv_df, str(csv_file)

    if excel_df is not None:
        return excel_df, str(excel_file)

    raise FileNotFoundError(
        "Dataset not found. Add AI_App_Usage_Cleaned.xlsx or dataset/app_usage.csv."
    )


# ------------------------------------------------------------
# SIDEBAR + DATA
# ------------------------------------------------------------
st.sidebar.markdown("## AI Usage Studio")
st.sidebar.caption("Explore digital habits with clarity.")

page = st.sidebar.radio(
    "WORKSPACE",
    ["Overview", "AI Apps Explorer", "Usage Analysis", "ML Predictions", "About"],
    label_visibility="visible",
)

st.sidebar.divider()
st.sidebar.markdown("### Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel",
    type=["csv", "xlsx"]
)

try:
    if uploaded_file:
        raw_data, data_source = load_data(
            "AI_App_Usage_Cleaned.xlsx",
            "dataset/app_usage.csv",
            uploaded_file.getvalue(),
            uploaded_file.name
        )
    else:
        raw_data, data_source = load_data(
            "AI_App_Usage_Cleaned.xlsx",
            "dataset/app_usage.csv"
        )

except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.info(
        "Place your cleaned Excel file beside app.py, "
        "or upload a CSV/Excel file from the sidebar."
    )
    st.stop()


data = raw_data.copy()

for col in APP_CATEGORIES + AI_TOOL_COLUMNS:
    if col in data.columns:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        ).fillna(0).clip(lower=0)


available_categories = [
    c for c in APP_CATEGORIES if c in data.columns
]

available_ai_cols = [
    c for c in AI_TOOL_COLUMNS if c in data.columns
]


if not available_categories:
    st.error(
        "The dataset needs at least one app category column: "
        "social_media, entertainment, communication, gaming or productivity."
    )
    st.stop()


# ------------------------------------------------------------
# K-MEANS CLUSTERING
# ------------------------------------------------------------
if len(data) >= 3:

    X_all = data[available_categories].fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_all)

    n_clusters = min(3, len(data))

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    data["cluster"] = kmeans.fit_predict(X_scaled)

    cluster_means = (
        data.groupby("cluster")[available_categories]
        .sum()
        .sum(axis=1)
        .sort_values()
    )

    labels_pool = [
        "Light User",
        "Moderate User",
        "Heavy User"
    ]

    label_map = {
        cluster: labels_pool[i]
        for i, cluster in enumerate(cluster_means.index)
    }

    data["user_type"] = data["cluster"].map(label_map)

else:
    data["cluster"] = 0
    data["user_type"] = "User"


# ------------------------------------------------------------
# FILTERS
# ------------------------------------------------------------
st.sidebar.markdown("### Filters")

selected_categories = st.sidebar.multiselect(
    "App categories",
    available_categories,
    default=available_categories,
    format_func=format_label
)

if not selected_categories:
    selected_categories = available_categories


selected_types = st.sidebar.multiselect(
    "User profile",
    sorted(data["user_type"].dropna().unique()),
    default=sorted(data["user_type"].dropna().unique())
)


search_query = st.sidebar.text_input(
    "Search user",
    placeholder="Name, ID or email..."
).strip().lower()


filtered_data = data.copy()

if selected_types:
    filtered_data = filtered_data[
        filtered_data["user_type"].isin(selected_types)
    ]


if search_query:

    searchable = [
        c for c in ["user_id", "Name", "name", "Email", "email"]
        if c in filtered_data.columns
    ]

    if searchable:

        mask = pd.Series(
            False,
            index=filtered_data.index
        )

        for col in searchable:
            mask |= filtered_data[col].astype(str).str.lower().str.contains(
                search_query,
                na=False
            )

        filtered_data = filtered_data[mask]


# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------
st.markdown(
    """
    <div id="top" class="hero">
      <div class="hero-kicker">YOUR DIGITAL HABITS &middot; DATA INSIGHTS</div>
      <div class="hero-title">AI Usage Studio</div>
      <div class="hero-sub">
        A clearer view of app habits, AI tool adoption and usage patterns.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption(
    f"Source: {data_source}  |  Showing {len(filtered_data):,} "
    f"of {len(data):,} survey records"
)


if filtered_data.empty:
    st.warning(
        "No users match these filters. Clear the search or adjust the profile filters."
    )
    st.stop()


# ------------------------------------------------------------
# OVERVIEW
# ------------------------------------------------------------
if page == "Overview":

    total_hours = float(
        filtered_data[selected_categories].sum().sum()
    )

    category_totals = (
        filtered_data[selected_categories]
        .sum()
        .sort_values(ascending=False)
    )

    top_category = category_totals.index[0]

    ai_total = (
        float(filtered_data[available_ai_cols].sum().sum())
        if available_ai_cols else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Survey users", f"{len(filtered_data):,}")
    c2.metric("Tracked categories", len(selected_categories))
    c3.metric("Category hours", f"{total_hours:,.1f}")
    c4.metric(
        "AI tool hours",
        f"{ai_total:,.1f}" if available_ai_cols else "Not available"
    )

    st.markdown(
        f'<div class="info-panel"><span class="pill">TOP CATEGORY</span> &nbsp; '
        f'<b>{format_label(top_category)}</b> leads with '
        f'<b>{category_totals.iloc[0]:,.1f} hours</b> across the selected records.</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.35, 1])

    with left:

        usage_df = (
            category_totals.rename("Hours")
            .reset_index()
            .rename(columns={"index": "Category"})
        )

        usage_df["Category"] = usage_df["Category"].map(format_label)

        fig = px.bar(
            usage_df,
            x="Category",
            y="Hours",
            color="Category",
            text_auto=".1f",
            color_discrete_sequence=COLORS,
            title="Usage by app category"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            style_chart(fig, 380),
            use_container_width=True
        )

    with right:

        fig = px.pie(
            usage_df,
            names="Category",
            values="Hours",
            hole=.62,
            color_discrete_sequence=COLORS,
            title="Category usage share"
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent"
        )

        st.plotly_chart(
            style_chart(fig, 380),
            use_container_width=True
        )


    st.subheader("AI tools at a glance")

    if available_ai_cols:

        ai_totals = (
            filtered_data[available_ai_cols]
            .sum()
            .sort_values(ascending=False)
        )

        cards = st.columns(min(5, len(ai_totals)))

        for i, (col, hours) in enumerate(ai_totals.items()):

            with cards[i % len(cards)]:

                st.markdown(
                    f'<div class="app-card">'
                    f'<div class="app-name">{AI_LABELS.get(col, format_label(col))}</div>'
                    f'<div class="app-hours">{hours:.1f}h</div>'
                    f'<div class="app-caption">Total reported hours</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    else:
        st.info(
            "AI tool hour columns are not present in this dataset."
        )


    st.subheader("User snapshot")

    display_cols = [
        c for c in [
            "user_id",
            "Name",
            "name",
            "user_type",
            "primary_ai_tool"
        ]
        if c in filtered_data.columns
    ]

    if display_cols:
        st.dataframe(
            filtered_data[display_cols].head(10),
            use_container_width=True,
            hide_index=True
        )


    with st.expander("View full filtered dataset and export"):

        st.dataframe(
            filtered_data,
            use_container_width=True,
            hide_index=True
        )

        out = BytesIO()

        with pd.ExcelWriter(out, engine="openpyxl") as writer:
            filtered_data.to_excel(
                writer,
                index=False
            )

        st.download_button(
            "Download filtered Excel",
            out.getvalue(),
            "AI_Usage_Filtered.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )


# ------------------------------------------------------------
# AI APPS EXPLORER
# ------------------------------------------------------------
elif page == "AI Apps Explorer":

    st.subheader("AI Apps Explorer")

    st.markdown(
        '<div class="section-note">'
        'Explore reported hours for each AI tool, overall or person by person.'
        '</div>',
        unsafe_allow_html=True
    )

    if not available_ai_cols:

        st.warning(
            "No AI app hour columns found. Expected columns include "
            "chatgpt_hours, gemini_hours, copilot_hours, claude_hours "
            "and perplexity_hours."
        )

        st.stop()


    ai_view = st.radio(
        "View mode",
        ["Overall usage", "Individual user"],
        horizontal=True
    )


    if ai_view == "Overall usage":

        totals = (
            filtered_data[available_ai_cols]
            .sum()
            .sort_values(ascending=False)
        )

        avg = (
            filtered_data[available_ai_cols]
            .mean()
            .sort_values(ascending=False)
        )

        total_ai_hours = float(totals.sum())
        top_tool = totals.index[0]

        a, b, c = st.columns(3)

        a.metric("Total AI hours", f"{total_ai_hours:,.1f} hrs")

        b.metric(
            "Most used AI app",
            AI_LABELS.get(top_tool, format_label(top_tool))
        )

        c.metric(
            "Average AI hours / user",
            f"{total_ai_hours / max(len(filtered_data), 1):.2f} hrs"
        )


        ai_df = pd.DataFrame({
            "AI App": [
                AI_LABELS.get(col, format_label(col))
                for col in totals.index
            ],
            "Total Hours": totals.values,
            "Average Hours / User": [
                avg[col] for col in totals.index
            ],
        })


        left, right = st.columns([1.25, 1])

        with left:

            fig = px.bar(
                ai_df.sort_values("Total Hours"),
                x="Total Hours",
                y="AI App",
                orientation="h",
                text_auto=".1f",
                color="AI App",
                color_discrete_sequence=COLORS,
                title="Total reported hours by AI app"
            )

            fig.update_layout(showlegend=False)

            st.plotly_chart(
                style_chart(fig, 390),
                use_container_width=True
            )


        with right:

            fig = px.pie(
                ai_df,
                names="AI App",
                values="Total Hours",
                hole=.58,
                color_discrete_sequence=COLORS,
                title="Share of AI app usage"
            )

            fig.update_traces(
                textinfo="percent+label",
                textposition="inside"
            )

            st.plotly_chart(
                style_chart(fig, 390),
                use_container_width=True
            )


        st.subheader("AI app leaderboard")

        ai_df["Total Hours"] = ai_df["Total Hours"].round(2)
        ai_df["Average Hours / User"] = ai_df["Average Hours / User"].round(2)

        st.dataframe(
            ai_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download AI usage report (CSV)",
            ai_df.to_csv(index=False),
            "AI_App_Usage_Report.csv",
            "text/csv"
        )


    else:

        user_options = []

        for idx, (row_index, row) in enumerate(filtered_data.iterrows()):

            uid = str(row.get("user_id", row_index))

            user_options.append(
                (f"{safe_name(row, idx)} - {uid}", row_index)
            )


        if not user_options:

            st.info("No users available for this selection.")
            st.stop()


        selected_label = st.selectbox(
            "Choose a user",
            [item[0] for item in user_options]
        )

        selected_index = dict(user_options)[selected_label]

        user_row = filtered_data.loc[selected_index]


        user_ai = pd.Series({
            col: float(user_row[col])
            for col in available_ai_cols
        }).sort_values(ascending=False)


        user_ai_df = pd.DataFrame({
            "AI App": [
                AI_LABELS.get(col, format_label(col))
                for col in user_ai.index
            ],
            "Hours": user_ai.values,
        })


        user_total = float(user_ai.sum())

        used = user_ai[user_ai > 0]

        most_used = used.index[0] if not used.empty else None


        u1, u2, u3 = st.columns(3)

        u1.metric(
            "Reported AI hours",
            f"{user_total:.2f} hrs"
        )

        u2.metric(
            "AI apps used",
            f"{int((user_ai > 0).sum())} / {len(available_ai_cols)}"
        )

        u3.metric(
            "Most used AI app",
            AI_LABELS.get(most_used, "None") if most_used else "None"
        )


        st.markdown(
            f'<div class="info-panel"><b>'
            f'{html.escape(selected_label.split(" - ")[0])}</b>'
            f'<div class="small-muted">'
            f'Individual AI app usage from this survey record'
            f'</div></div>',
            unsafe_allow_html=True,
        )


        left, right = st.columns([1.25, 1])

        with left:

            fig = px.bar(
                user_ai_df,
                x="AI App",
                y="Hours",
                text_auto=".2f",
                color="AI App",
                color_discrete_sequence=COLORS,
                title="Hours spent on each AI app"
            )

            fig.update_layout(showlegend=False)

            st.plotly_chart(
                style_chart(fig, 370),
                use_container_width=True
            )


        with right:

            if user_total > 0:

                fig = px.pie(
                    user_ai_df[user_ai_df["Hours"] > 0],
                    names="AI App",
                    values="Hours",
                    hole=.6,
                    color_discrete_sequence=COLORS,
                    title="This user's AI usage split"
                )

                fig.update_traces(
                    textinfo="percent+label"
                )

                st.plotly_chart(
                    style_chart(fig, 370),
                    use_container_width=True
                )

            else:

                st.info(
                    "No AI app hours have been recorded for this user."
                )


        st.subheader("App-wise details")

        user_ai_df["Hours"] = user_ai_df["Hours"].round(2)

        st.dataframe(
            user_ai_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download this user's AI report",
            user_ai_df.to_csv(index=False),
            "Individual_AI_Usage.csv",
            "text/csv"
        )


# ------------------------------------------------------------
# USAGE ANALYSIS
# ------------------------------------------------------------
elif page == "Usage Analysis":

    st.subheader("Usage Breakdown")

    tab_names = [
        "Category hours",
        "Daily frequency"
    ]

    if available_ai_cols:
        tab_names.append("AI tools")

    tabs = st.tabs(tab_names)


    with tabs[0]:

        category_sum = (
            filtered_data[selected_categories]
            .sum()
            .sort_values(ascending=False)
        )

        chart_df = (
            category_sum.rename("Hours")
            .reset_index()
            .rename(columns={"index": "Category"})
        )

        chart_df["Category"] = chart_df["Category"].map(format_label)

        fig = px.bar(
            chart_df,
            x="Category",
            y="Hours",
            color="Category",
            text_auto=".1f",
            color_discrete_sequence=COLORS,
            title="Total hours by category"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            style_chart(fig, 410),
            use_container_width=True
        )


    with tabs[1]:

        freq_cols = [
            f"{c}_frequency"
            for c in selected_categories
            if f"{c}_frequency" in filtered_data.columns
        ]

        if freq_cols:

            freq = (
                filtered_data[freq_cols]
                .mean()
                .sort_values(ascending=False)
            )

            freq_df = (
                freq.rename("Average opens")
                .reset_index()
                .rename(columns={"index": "Category"})
            )

            freq_df["Category"] = (
                freq_df["Category"]
                .str.replace("_frequency", "", regex=False)
                .map(format_label)
            )

            fig = px.bar(
                freq_df,
                x="Category",
                y="Average opens",
                text_auto=".1f",
                color="Category",
                color_discrete_sequence=COLORS,
                title="Average daily opens"
            )

            fig.update_layout(showlegend=False)

            st.plotly_chart(
                style_chart(fig, 410),
                use_container_width=True
            )

        else:

            st.info(
                "Frequency columns are not available in this dataset."
            )


    if available_ai_cols:

        with tabs[2]:

            ai_avg = (
                filtered_data[available_ai_cols]
                .mean()
                .sort_values(ascending=False)
            )

            ai_avg_df = pd.DataFrame({
                "AI App": [
                    AI_LABELS.get(c, format_label(c))
                    for c in ai_avg.index
                ],
                "Average hours": ai_avg.values,
            })

            fig = px.bar(
                ai_avg_df,
                x="AI App",
                y="Average hours",
                text_auto=".2f",
                color="AI App",
                color_discrete_sequence=COLORS,
                title="Average AI app hours per user"
            )

            fig.update_layout(showlegend=False)

            st.plotly_chart(
                style_chart(fig, 410),
                use_container_width=True
            )


# ------------------------------------------------------------
# ML PREDICTIONS
# ------------------------------------------------------------
elif page == "ML Predictions":

    st.subheader("Explore a usage pattern")

    st.markdown(
        '<div class="section-note">'
        'Try different category-hour inputs and view the model estimate.'
        '</div>',
        unsafe_allow_html=True
    )


    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []


    target_col = "social_media_frequency"

    if target_col not in data.columns:

        st.warning(
            f"Prediction needs the '{target_col}' target column. "
            "Other dashboard sections can still be used."
        )

        st.stop()


    if len(data) < 5:

        st.warning(
            "At least five records are recommended before running this model."
        )

        st.stop()


    X = data[available_categories].fillna(0)

    y = pd.to_numeric(
        data[target_col],
        errors="coerce"
    )

    valid = y.notna()

    X, y = X.loc[valid], y.loc[valid]


    if len(X) < 5:

        st.warning(
            "Not enough valid target values to train the model."
        )

        st.stop()


    model = RandomForestRegressor(
        n_estimators=150,
        random_state=42
    )

    model.fit(X, y)

    cv = min(5, len(X))

    mae = (
        -cross_val_score(
            model,
            X,
            y,
            cv=cv,
            scoring="neg_mean_absolute_error"
        ).mean()
        if cv >= 2 else float("nan")
    )


    predictor_tab, cluster_tab, model_tab = st.tabs([
        "Try a prediction",
        "User clusters",
        "Model insights"
    ])


    with predictor_tab:

        presets = st.columns(3)

        if presets[0].button("Light profile"):
            st.session_state.pred_values = [
                0.5, 0.5, 0.5, 0.0, 1.0
            ]

        if presets[1].button("Balanced profile"):
            st.session_state.pred_values = [
                2.0, 1.5, 1.0, 1.0, 2.5
            ]

        if presets[2].button("High activity"):
            st.session_state.pred_values = [
                4.5, 3.5, 3.0, 3.0, 4.0
            ]


        defaults = st.session_state.get(
            "pred_values",
            [2.0] * 5
        )

        values = {}

        cols = st.columns(2)

        for i, category in enumerate(available_categories):

            with cols[i % 2]:

                values[category] = st.slider(
                    f"{format_label(category)} (hours)",
                    0.0,
                    24.0,
                    float(defaults[i]) if i < len(defaults) else 2.0,
                    0.5,
                    key=f"pred_{category}"
                )


        st.metric(
            "Combined category hours",
            f"{sum(values.values()):.1f} hrs"
        )


        if st.button("Run prediction", type="primary"):

            sample = pd.DataFrame(
                [[values[c] for c in available_categories]],
                columns=available_categories
            )

            estimate = float(model.predict(sample)[0])

            st.success(
                f"Estimated social media opens: {estimate:.2f} per day"
            )

            st.session_state.prediction_history.append({
                **{
                    format_label(k): v
                    for k, v in values.items()
                },
                "Estimated opens/day": round(estimate, 2),
            })


        if st.session_state.prediction_history:

            st.subheader("Recent prediction history")

            st.dataframe(
                pd.DataFrame(st.session_state.prediction_history),
                use_container_width=True,
                hide_index=True
            )

            if st.button("Clear prediction history"):

                st.session_state.prediction_history = []
                st.rerun()


    with cluster_tab:

        if (
            len(data) >= 3
            and all(c in data.columns for c in ["social_media", "productivity"])
        ):

            fig = px.scatter(
                data,
                x="social_media",
                y="productivity",
                color="user_type",
                hover_data=[
                    c for c in ["user_id", "Name", "primary_ai_tool"]
                    if c in data.columns
                ],
                color_discrete_sequence=COLORS,
                title="Social media vs productivity"
            )

            st.plotly_chart(
                style_chart(fig, 420),
                use_container_width=True
            )


        cluster_summary = (
            data["user_type"]
            .value_counts()
            .rename_axis("User profile")
            .reset_index(name="Users")
        )

        st.dataframe(
            cluster_summary,
            use_container_width=True,
            hide_index=True
        )


    with model_tab:

        m1, m2 = st.columns(2)

        m1.metric(
            "Cross-validation MAE",
            f"{mae:.2f}" if pd.notna(mae) else "N/A"
        )

        m2.metric(
            "Training records",
            len(X)
        )


        importance = (
            pd.Series(
                model.feature_importances_,
                index=[
                    format_label(c)
                    for c in available_categories
                ]
            )
            .sort_values()
        )

        imp_df = (
            importance.rename("Importance")
            .reset_index()
            .rename(columns={"index": "Feature"})
        )

        fig = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Feature",
            color_discrete_sequence=COLORS,
            title="Feature importance"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            style_chart(fig, 360),
            use_container_width=True
        )

        st.caption(
            "Model estimates are exploratory and depend on the quality "
            "and size of the survey dataset."
        )


# ------------------------------------------------------------
# ABOUT
# ------------------------------------------------------------
elif page == "About":

    st.subheader("About this project")

    st.markdown(
        """
        <div class="info-panel">
          <h3 style="margin-top:0">AI App Usage Pattern Analyzer</h3>
          <p style="color:#C7BBC4">
          A data analytics and machine learning project that explores how people use
          digital application categories and AI-powered tools.</p>
          <span class="pill">PYTHON</span>
          <span class="pill">PANDAS</span>
          <span class="pill">PLOTLY</span>
          <span class="pill">STREAMLIT</span>
          <span class="pill">SCIKIT-LEARN</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


    st.markdown("**Machine learning methods**")

    st.write(
        "- K-Means clustering for exploratory user grouping"
    )

    st.write(
        "- Random Forest regression for estimating social media opening frequency"
    )


    st.markdown("**Important data note**")

    st.info(
        "This dashboard displays values recorded in the uploaded survey dataset. "
        "It does not automatically read live screen-time or app activity from a phone. "
        "Hours shown are the values reported or stored in the dataset."
    )


    st.metric(
        "Records in dataset",
        len(data)
    )

    st.metric(
        "AI app columns detected",
        len(available_ai_cols)
    )


    with st.expander("Detected dataset columns"):
        st.write(list(data.columns))


# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------
st.sidebar.divider()

st.sidebar.caption(
    "AI Usage Studio | Built with Streamlit"
)


st.markdown(
    """
    <div class="pf-wrap">
        <div class="pf-box">
            <div class="pf-script">crafted by yashmita &amp; teammates</div>
            <div class="pf-sub">
                app usage analyzer &nbsp;|&nbsp; made with care &amp; a lot of chai
            </div>
            <div class="pf-links">
                <a href="https://github.com/yashmitaamehtaa-cmd/AI-App-Usage-Pattern-Analyzer"
                   target="_blank">github</a>
                <span class="pf-sep">/</span>
                <a href="#top">back to top</a>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
