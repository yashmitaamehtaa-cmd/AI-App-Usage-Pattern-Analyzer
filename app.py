
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score


# PAGE CONFIGURATION
st.set_page_config(
    page_title="AI App Usage Analyzer",
    page_icon="📊",
    layout="wide"
)


# LOAD DATA
data = pd.read_excel("AI_App_Usage_Cleaned.xlsx")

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


# SIDEBAR
st.sidebar.title("AI App Analyzer")

page = st.sidebar.radio(
    "Project Navigation",
    ["Dashboard", "Usage Analysis", "ML Predictions", "About Project"]
)

st.title("AI App Usage Pattern Analyzer")

st.markdown(
    """
    <p style="color: gray; font-size: 18px;">
    Welcome to your AI-powered application usage analytics dashboard.
    </p>
    """,
    unsafe_allow_html=True
)


# DASHBOARD PAGE
if page == "Dashboard":

    st.write("Analyze AI application usage patterns using Machine Learning.")

    # KPI CARDS
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Participants", len(data))
    col2.metric("App Categories", len(app_columns))
    col3.metric("Total Usage", int(data[app_columns].sum().sum()))

    st.divider()

    # MOST USED APP CATEGORY
    most_used_app = data[app_columns].sum().idxmax()

    st.subheader("Most Used AI App Category")

    st.success(
        f"Most Used Category: {most_used_app.replace('_', ' ').title()}"
    )

    # APP USAGE COMPARISON
    st.subheader("App Usage Comparison")

    usage_data = data[app_columns].sum()

    st.bar_chart(usage_data)

    # DOWNLOAD CLEANED DATASET
    st.subheader("Download Dataset")

    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        data.to_excel(writer, index=False)

    st.download_button(
        label="Download Cleaned Dataset",
        data=output.getvalue(),
        file_name="AI_App_Usage_Data.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


# USAGE ANALYSIS PAGE
elif page == "Usage Analysis":

    st.subheader("AI Application Usage Analysis")

    app_usage = data[app_columns].sum()

    fig, ax = plt.subplots(figsize=(10, 5))
    app_usage.plot(kind="bar", ax=ax)

    ax.set_title("Total Usage by App Category")
    ax.set_xlabel("App Categories")
    ax.set_ylabel("Total Usage")

    plt.xticks(rotation=0)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Average Daily Usage Frequency")

    frequency_avg = data[frequency_columns].mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    frequency_avg.plot(kind="bar", ax=ax)

    ax.set_title("Average Usage Frequency")
    ax.set_xlabel("App Categories")
    ax.set_ylabel("Average Frequency")

    plt.xticks(rotation=0)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# ML PREDICTIONS PAGE
elif page == "ML Predictions":

    st.subheader("AI User Usage Patterns")

    # INITIALIZE PREDICTION HISTORY
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    # K-MEANS CLUSTERING
    X = data[app_columns]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    data["cluster"] = model.fit_predict(X_scaled)

    st.write("User Clustering Results")
    st.dataframe(data[["user_id", "cluster"]])

    st.subheader("Cluster Distribution")
    st.bar_chart(data["cluster"].value_counts().sort_index())

    st.divider()

    # RANDOM FOREST REGRESSION
    st.subheader("Predict Social Media Opening Frequency")

    y = data["social_media_frequency"]

    frequency_model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    frequency_model.fit(X, y)

    # FEATURE IMPORTANCE
    importance_data = pd.Series(
        frequency_model.feature_importances_,
        index=app_columns
    ).sort_values(ascending=False)

    st.subheader("Feature Importance")
    st.bar_chart(importance_data)

    st.write(
        "Most influential feature:",
        importance_data.idxmax()
    )

    # MODEL EVALUATION
    scores = cross_val_score(
        frequency_model,
        X,
        y,
        cv=5,
        scoring="neg_mean_absolute_error"
    )

    mae = -scores.mean()

    st.subheader("Model Performance")
    st.metric("Average MAE", round(mae, 2))

    # USER INPUT
    st.subheader("Enter App Usage Hours")

    social = st.number_input(
        "Social Media Hours",
        min_value=0.0,
        max_value=24.0,
        value=0.0,
        step=1.0
    )

    entertainment = st.number_input(
        "Entertainment Hours",
        min_value=0.0,
        max_value=24.0,
        value=0.0,
        step=1.0
    )

    communication = st.number_input(
        "Communication Hours",
        min_value=0.0,
        max_value=24.0,
        value=0.0,
        step=1.0
    )

    gaming = st.number_input(
        "Gaming Hours",
        min_value=0.0,
        max_value=24.0,
        value=0.0,
        step=1.0
    )

    productivity = st.number_input(
        "Productivity Hours",
        min_value=0.0,
        max_value=24.0,
        value=0.0,
        step=1.0
    )

    # PREDICTION
    if st.button("Predict Frequency"):

        new_user = pd.DataFrame(
            [[social, entertainment, communication, gaming, productivity]],
            columns=app_columns
        )

        prediction = frequency_model.predict(new_user)

        st.success(
            f"Predicted Daily Social Media Opening Frequency: "
            f"{prediction[0]:.2f}"
        )

        # SAVE HISTORY
        st.session_state.prediction_history.append({
            "Social Media": social,
            "Entertainment": entertainment,
            "Communication": communication,
            "Gaming": gaming,
            "Productivity": productivity,
            "Predicted Frequency": round(prediction[0], 2)
        })

        # DOWNLOAD REPORT
        report = pd.DataFrame({
            "App Category": app_columns,
            "Usage Hours": new_user.iloc[0].values
        })

        report["Predicted Frequency"] = round(prediction[0], 2)

        st.download_button(
            label="Download Prediction Report",
            data=report.to_csv(index=False),
            file_name="AI_Prediction_Report.csv",
            mime="text/csv"
        )

    # DISPLAY HISTORY
    st.subheader("Prediction History")

    if st.session_state.prediction_history:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.dataframe(history_df, use_container_width=True)

    else:
        st.info("No predictions available yet.")


# ABOUT PROJECT PAGE
elif page == "About Project":

    st.subheader("About This Project")

    st.write("""
    AI App Usage Pattern Analyzer is a Machine Learning project.

    **Technologies Used:**
    - Python
    - Pandas
    - Matplotlib
    - Scikit-learn
    - Streamlit

    **Machine Learning Algorithms:**
    - K-Means Clustering
    - Random Forest Regression

    **Project Objective:**

    To analyze application usage patterns and predict
    estimated social media opening frequency.
    """)

    st.write("Dataset Participants:", len(data))


# PROJECT FOOTER
st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray; padding:15px;">
    <h4>AI App Usage Pattern Analyzer</h4>
    <p>Machine Learning Based Data Analysis Project</p>
    <p>Developed using Python | Pandas | Scikit-learn | Streamlit</p>
    <p>© 2026 AI App Usage Analyzer</p>
    </div>
    """,
    unsafe_allow_html=True
)
