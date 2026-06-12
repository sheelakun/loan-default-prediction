
# Loan Default Prediction System - Streamlit Application
# Main UI for data loading, SQL storage, analytics, and charts.


# Imports
import json
import os
from pathlib import Path
import sqlite3

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from scripts.chatbot_helper import ask_project_chatbot



# Project paths and constants

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
DATABASE_DIR = APP_DIR / "database"
MODELS_DIR = APP_DIR / "models"
KNOWLEDGE_DIR = APP_DIR / "knowledge"
CSV_PATH = DATA_DIR / "loan_default.csv"
DB_PATH = DATABASE_DIR / "loan_default.db"
MODEL_PATH = MODELS_DIR / "loan_default_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = MODELS_DIR / "feature_importance.csv"
PROJECT_NOTES_PATH = KNOWLEDGE_DIR / "project_knowledge.md"
APPLICATIONS_TABLE = "applications"
STATUS_COLORS = {"Paid back": "#2E7D32", "Defaulted": "#C62828"}
RISK_COLORS = {
    "Low risk": "#2E7D32",
    "Medium risk": "#F9A825",
    "High risk": "#EF6C00",
    "Very high risk": "#C62828",
}



# Streamlit page setup

st.set_page_config(
    page_title="Loan Default Prediction System",
    page_icon=":bank:",
    layout="wide",
)


# Clean the raw data and create a few extra columns we need later.
def clean_loan_data(df: pd.DataFrame):
    # Remove duplicate rows if there are any.
    df = df.drop_duplicates().copy()

    # Fill missing number values with the middle value of that column.
    number_cols = df.select_dtypes(include="number").columns
    df[number_cols] = df[number_cols].fillna(df[number_cols].median())

    # Fill missing text values with the most common value.
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        mode = df[col].mode(dropna=True)
        fallback = mode.iloc[0] if not mode.empty else "Unknown"
        df[col] = df[col].fillna(fallback)

    # Create extra columns that help with analytics and later ML work.
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[0, 25, 35, 45, 55, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "55+"],
    ).astype(str)
    df["LoanToIncomeRatio"] = (df["LoanAmount"] / df["Income"]).round(2)
    df["LowCreditScore"] = (df["CreditScore"] < 580).astype(int)
    return df


def add_risk_segments(df: pd.DataFrame):
    # Group credit scores into simple risk labels for the dashboard.
    segmented = df.copy()
    segmented["Risk Segment"] = pd.cut(
        segmented["CreditScore"],
        bins=[299, 579, 669, 739, 850],
        labels=["Very high risk", "High risk", "Medium risk", "Low risk"],
        include_lowest=True,
    ).astype(str)
    return segmented


def build_age_group(age):
    # Turn a numeric age into the same age-group label used in training.
    if age <= 25:
        return "18-25"
    if age <= 35:
        return "26-35"
    if age <= 45:
        return "36-45"
    if age <= 55:
        return "46-55"
    return "55+"


# Check if the database already has the applications table with data in it.
def database_has_applications():
    if not DB_PATH.exists():
        return False

    with sqlite3.connect(DB_PATH) as conn:
        table_exists = conn.execute(
            """
            SELECT 1
            FROM sqlite_master
            WHERE type = 'table' AND name = ?
            """,
            (APPLICATIONS_TABLE,),
        ).fetchone()
        if not table_exists:
            return False

        count = conn.execute(f"SELECT COUNT(*) FROM {APPLICATIONS_TABLE}").fetchone()[0]
        return count > 0


@st.cache_data(show_spinner=False)
def read_csv_dataset(csv_path: Path):
    # Read the main CSV dataset.
    return pd.read_csv(csv_path)


def write_database(df: pd.DataFrame):
    # Save the cleaned data into SQLite.
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql(APPLICATIONS_TABLE, conn, if_exists="replace", index=False)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                LoanID TEXT PRIMARY KEY,
                DefaultProbability REAL,
                RiskLabel TEXT,
                Decision TEXT
            )
            """
        )
        conn.commit()


@st.cache_data(show_spinner=False)
def load_data_from_database(db_path: Path):
    # Load the saved SQL data into the app.
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql(f"SELECT * FROM {APPLICATIONS_TABLE}", conn)


@st.cache_resource(show_spinner=False)
def load_model_bundle(model_path: Path):
    # Load the saved ML model if it has already been trained.
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_model_metrics(metrics_path: Path):
    # Load the saved model evaluation results.
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text())


@st.cache_data(show_spinner=False)
def load_feature_importance(feature_path: Path):
    # Load the saved feature importance table.
    if not feature_path.exists():
        return pd.DataFrame()
    return pd.read_csv(feature_path)


def initialize_database(force: bool = False):

    # Build the database from CSV if it is missing or if refresh is requested.
    if force or not database_has_applications():
        if not CSV_PATH.exists():
            st.error(f"Dataset not found: {CSV_PATH}")
            st.stop()

        raw_df = read_csv_dataset(CSV_PATH)
        clean_df = clean_loan_data(raw_df)
        write_database(clean_df)
        load_data_from_database.clear()
        return True
    return False


# Small helpers to format numbers in the UI.
def percent(value: float):
    return "N/A" if pd.isna(value) else f"{value:.1f}%"


def money(value: float):
    return "N/A" if pd.isna(value) else f"${value:,.0f}"


def risk_label_from_probability(probability: float):
    # Convert model probability into a simple risk label.
    if probability >= 0.7:
        return "High risk"
    if probability >= 0.4:
        return "Medium risk"
    return "Low risk"


def build_prediction_row(form_values):
    # Build one prediction row and recreate engineered features for the model.
    age = int(form_values["Age"])
    income = float(form_values["Income"])
    loan_amount = float(form_values["LoanAmount"])
    credit_score = int(form_values["CreditScore"])

    row = {
        "Age": age,
        "Income": income,
        "LoanAmount": loan_amount,
        "CreditScore": credit_score,
        "MonthsEmployed": int(form_values["MonthsEmployed"]),
        "NumCreditLines": int(form_values["NumCreditLines"]),
        "InterestRate": float(form_values["InterestRate"]),
        "LoanTerm": int(form_values["LoanTerm"]),
        "DTIRatio": float(form_values["DTIRatio"]),
        "Education": form_values["Education"],
        "EmploymentType": form_values["EmploymentType"],
        "MaritalStatus": form_values["MaritalStatus"],
        "HasMortgage": form_values["HasMortgage"],
        "HasDependents": form_values["HasDependents"],
        "LoanPurpose": form_values["LoanPurpose"],
        "HasCoSigner": form_values["HasCoSigner"],
    }
    row["AgeGroup"] = build_age_group(age)
    row["LoanToIncomeRatio"] = round(loan_amount / income, 2)
    row["LowCreditScore"] = int(credit_score < 580)
    return pd.DataFrame([row])


def clean_feature_label(label: str):
    # Make model feature names easier to read in the Streamlit chart.
    cleaned = label.replace("num__", "").replace("cat__", "")
    cleaned = cleaned.replace("LoanToIncomeRatio", "Loan To Income Ratio")
    cleaned = cleaned.replace("CreditScore", "Credit Score")
    cleaned = cleaned.replace("InterestRate", "Interest Rate")
    cleaned = cleaned.replace("MonthsEmployed", "Months Employed")
    cleaned = cleaned.replace("NumCreditLines", "Number Of Credit Lines")
    cleaned = cleaned.replace("LoanAmount", "Loan Amount")
    cleaned = cleaned.replace("LoanTerm", "Loan Term")
    cleaned = cleaned.replace("DTIRatio", "DTI Ratio")
    cleaned = cleaned.replace("AgeGroup", "Age Group: ")
    cleaned = cleaned.replace("EmploymentType", "Employment Type: ")
    cleaned = cleaned.replace("HasCoSigner", "Has Co-Signer: ")
    cleaned = cleaned.replace("HasDependents", "Has Dependents: ")
    cleaned = cleaned.replace("HasMortgage", "Has Mortgage: ")
    cleaned = cleaned.replace("_", " ")
    return cleaned.strip()


# Apply sidebar filters so the dashboard updates interactively.
def apply_filters(df: pd.DataFrame):
    st.sidebar.header("Filters")

    employment = st.sidebar.multiselect(
        "Employment type",
        sorted(df["EmploymentType"].dropna().unique()),
        default=[],
    )
    purpose = st.sidebar.multiselect(
        "Loan purpose",
        sorted(df["LoanPurpose"].dropna().unique()),
        default=[],
    )
    age_group = st.sidebar.multiselect(
        "Age group",
        sorted(df["AgeGroup"].dropna().unique()),
        default=[],
    )
    default_status = st.sidebar.selectbox(
        "Default status",
        ["All", "Paid back", "Defaulted"],
    )

    filtered = df.copy()
    if employment:
        filtered = filtered[filtered["EmploymentType"].isin(employment)]
    if purpose:
        filtered = filtered[filtered["LoanPurpose"].isin(purpose)]
    if age_group:
        filtered = filtered[filtered["AgeGroup"].isin(age_group)]
    if default_status == "Paid back":
        filtered = filtered[filtered["Default"] == 0]
    elif default_status == "Defaulted":
        filtered = filtered[filtered["Default"] == 1]

    return filtered


# Show the top metric cards on the page.
def show_metric_row(df: pd.DataFrame):
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Applicants", f"{len(df):,}")
    col2.metric("Default rate", percent(df["Default"].mean() * 100))
    col3.metric("Average income", money(df["Income"].mean()))
    col4.metric("Average loan", money(df["LoanAmount"].mean()))
    col5.metric("Average credit", "N/A" if df.empty else f"{df['CreditScore'].mean():.0f}")


def apply_chart_style(fig: go.Figure, height: int = 380):
    # Give all charts the same clean look.
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=62, b=35),
        legend_title_text="",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
    )
    return fig


def empty_filter_message(df: pd.DataFrame):
    # Show a message if the chosen filters leave no data.
    if df.empty:
        st.warning("No records match the selected filters.")
        return True
    return False


# 
# App Startup
# 
db_was_created = initialize_database()
df = load_data_from_database(DB_PATH)

st.sidebar.title("Loan Default System")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Data Pipeline", "Applicant Explorer", "ML Predictor", "Project Chatbot"],
)
filtered_df = apply_filters(df)

if db_was_created:
    st.sidebar.success("SQL database created from dataset.")


# 
# Page 1: Dashboard
# 
if page == "Dashboard":
    st.title("Loan Default Prediction System")
    st.caption("Streamlit interface for SQL-backed loan default analytics.")

    show_metric_row(filtered_df)
    if empty_filter_message(filtered_df):
        st.stop()

    dashboard_df = add_risk_segments(filtered_df)

    st.divider()
    st.subheader("Key Dashboard Insights")
    st.caption("Seven focused visuals for explaining loan default patterns.")

    left, right = st.columns(2)

    with left:
        status_counts = (
            filtered_df["Default"]
            .map({0: "Paid back", 1: "Defaulted"})
            .value_counts()
            .reset_index()
        )
        status_counts.columns = ["Status", "Applicants"]
        fig = px.pie(
            status_counts,
            values="Applicants",
            names="Status",
            hole=0.42,
            color="Status",
            color_discrete_map=STATUS_COLORS,
            title="Default vs Paid Back",
        )
        fig.update_traces(textinfo="percent+label", pull=[0, 0.04])
        st.plotly_chart(apply_chart_style(fig, 380), use_container_width=True)

    with right:
        risk_outcomes = (
            dashboard_df.groupby(["Risk Segment", "Default"])
            .size()
            .reset_index(name="Applicants")
        )
        risk_outcomes["Status"] = risk_outcomes["Default"].map({0: "Paid back", 1: "Defaulted"})
        fig = px.bar(
            risk_outcomes,
            x="Risk Segment",
            y="Applicants",
            color="Status",
            title="Loan Outcomes by Risk Segment",
            color_discrete_map=STATUS_COLORS,
            category_orders={"Risk Segment": ["Low risk", "Medium risk", "High risk", "Very high risk"]},
        )
        fig.update_yaxes(title="Applicants", showgrid=True, gridcolor="rgba(0,0,0,0.08)")
        fig.update_xaxes(title="")
        st.plotly_chart(apply_chart_style(fig, 380), use_container_width=True)

    st.divider()
    left, right = st.columns(2)

    with left:
        purpose = (
            filtered_df.groupby("LoanPurpose", as_index=False)["Default"]
            .mean()
            .sort_values("Default", ascending=False)
        )
        purpose["Default Rate (%)"] = purpose["Default"] * 100
        fig = px.bar(
            purpose,
            x="LoanPurpose",
            y="Default Rate (%)",
            color="Default Rate (%)",
            color_continuous_scale=["#2E7D32", "#F9A825", "#C62828"],
            title="Default Rate by Loan Purpose",
            labels={"LoanPurpose": "Loan purpose"},
        )
        fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.08)")
        st.plotly_chart(apply_chart_style(fig, 380), use_container_width=True)

    with right:
        fig = px.histogram(
            filtered_df,
            x="CreditScore",
            color=filtered_df["Default"].map({0: "Paid back", 1: "Defaulted"}),
            barmode="overlay",
            opacity=0.72,
            title="Credit Score Distribution",
            labels={"color": "Status", "CreditScore": "Credit score"},
            color_discrete_map=STATUS_COLORS,
        )
        fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.08)")
        st.plotly_chart(apply_chart_style(fig, 380), use_container_width=True)

    st.divider()
    left, right = st.columns(2)

    with left:
        heatmap_data = (
            dashboard_df.groupby(["AgeGroup", "EmploymentType"], as_index=False)["Default"]
            .mean()
        )
        heatmap_data["Default Rate (%)"] = heatmap_data["Default"] * 100
        heatmap = heatmap_data.pivot(
            index="AgeGroup",
            columns="EmploymentType",
            values="Default Rate (%)",
        ).sort_index()
        fig = px.imshow(
            heatmap,
            text_auto=".1f",
            aspect="auto",
            color_continuous_scale=["#2E7D32", "#F9A825", "#C62828"],
            title="Default Rate Heatmap by Age and Employment",
            labels=dict(x="Employment type", y="Age group", color="Default rate (%)"),
        )
        st.plotly_chart(apply_chart_style(fig, 400), use_container_width=True)

    with right:
        dti_summary = (
            dashboard_df.assign(Status=dashboard_df["Default"].map({0: "Paid back", 1: "Defaulted"}))
            .groupby("Status", as_index=False)["DTIRatio"]
            .mean()
        )
        fig = px.bar(
            dti_summary,
            x="Status",
            y="DTIRatio",
            color="Status",
            text="DTIRatio",
            title="Average DTI Ratio by Outcome",
            labels={"DTIRatio": "Average DTI ratio"},
            color_discrete_map=STATUS_COLORS,
        )
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.08)")
        fig.update_xaxes(title="")
        st.plotly_chart(apply_chart_style(fig, 400), use_container_width=True)

    st.divider()
    sample = dashboard_df.sample(min(3500, len(dashboard_df)), random_state=42)
    fig = px.scatter(
        sample,
        x="Income",
        y="LoanAmount",
        color=sample["Default"].map({0: "Paid back", 1: "Defaulted"}),
        size="DTIRatio",
        opacity=0.58,
        title="Income vs Loan Amount",
        labels={"color": "Status", "Income": "Income", "LoanAmount": "Loan amount"},
        color_discrete_map=STATUS_COLORS,
        hover_data=["CreditScore", "InterestRate", "LoanPurpose"],
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(0,0,0,0.08)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.08)")
    st.plotly_chart(apply_chart_style(fig, 430), use_container_width=True)


# 
# Page 2: Data Pipeline
# 
elif page == "Data Pipeline":
    st.title("Data Pipeline")
    st.caption("Read data, clean it, store it in SQL, then load it into the app.")

    source_size = CSV_PATH.stat().st_size / (1024 * 1024) if CSV_PATH.exists() else 0
    db_size = DB_PATH.stat().st_size / (1024 * 1024) if DB_PATH.exists() else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("CSV rows in app", f"{len(df):,}")
    col2.metric("SQL table", APPLICATIONS_TABLE)
    col3.metric("Dataset size", f"{source_size:.1f} MB")
    col4.metric("Database size", f"{db_size:.1f} MB")

    st.subheader("Pipeline status")
    st.dataframe(
        pd.DataFrame(
            [
                {"Step": "Read Data", "Status": "Complete", "Details": str(CSV_PATH.relative_to(APP_DIR))},
                {"Step": "Clean Data", "Status": "Complete", "Details": "Missing values, duplicates, feature engineering"},
                {"Step": "Store in SQL", "Status": "Complete", "Details": f"{DB_PATH.relative_to(APP_DIR)} -> {APPLICATIONS_TABLE}"},
                {"Step": "Analytics", "Status": "Complete", "Details": "Counts, grouping, default rates, averages"},
                {"Step": "Visualizations", "Status": "Complete", "Details": "Plotly pie, bar, histogram, scatter, box charts"},
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    if st.button("Refresh SQL database from CSV"):
        initialize_database(force=True)
        st.cache_data.clear()
        st.success("Database refreshed from the CSV dataset.")
        st.rerun()

    st.subheader("Database preview")
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)


# 
# Page 3: Applicant Explorer
# 
elif page == "Applicant Explorer":
    st.title("Applicant Explorer")
    st.caption("Search and browse records loaded from the SQL database.")

    loan_id = st.text_input("Search by Loan ID", placeholder="Example: I38PQUQS96")
    if loan_id:
        result = df[df["LoanID"].str.upper() == loan_id.strip().upper()]
        if result.empty:
            st.error(f"Loan ID '{loan_id}' was not found.")
        else:
            st.success("Loan found.")
            st.dataframe(result, use_container_width=True, hide_index=True)

    st.subheader(f"Filtered applications: {len(filtered_df):,}")
    explorer_columns = [
        "LoanID",
        "Age",
        "Income",
        "LoanAmount",
        "CreditScore",
        "EmploymentType",
        "LoanPurpose",
        "DTIRatio",
        "Default",
        "AgeGroup",
        "LoanToIncomeRatio",
    ]
    st.dataframe(
        filtered_df[explorer_columns].reset_index(drop=True),
        use_container_width=True,
        height=560,
    )


# Page 4: ML Predictor
elif page == "ML Predictor":
    st.title("ML Loan Default Predictor")

    model_bundle = load_model_bundle(MODEL_PATH)
    model_metrics = load_model_metrics(METRICS_PATH)
    feature_importance = load_feature_importance(FEATURE_IMPORTANCE_PATH)

    if model_bundle is None:
        st.warning("No trained model found yet.")
        st.code("python scripts/train_model.py", language="powershell")
        st.stop()

    if model_metrics:
        st.subheader("Model Summary")
        best_model_name = model_metrics["best_model"]
        results_df = pd.DataFrame(model_metrics["results"])
        best_row = results_df[results_df["model"] == best_model_name].iloc[0]
        display_results_df = results_df.drop(columns=["threshold_results"], errors="ignore")

        st.markdown(f"**Best model:** {best_model_name}")
        st.markdown(f"**Decision threshold:** {best_row['threshold']:.2f}")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("F1-score", f"{best_row['f1_score']:.4f}")
        col2.metric("Recall", f"{best_row['recall']:.4f}")
        col3.metric("Precision", f"{best_row['precision']:.4f}")
        col4.metric("ROC-AUC", f"{best_row['roc_auc']:.4f}")

        st.dataframe(display_results_df, use_container_width=True, hide_index=True)

    left, right = st.columns([1.15, 0.85])

    with left:
        st.subheader("Predict Applicant Risk")

        education_options = sorted(df["Education"].dropna().unique())
        employment_options = sorted(df["EmploymentType"].dropna().unique())
        marital_options = sorted(df["MaritalStatus"].dropna().unique())
        yes_no_options = sorted(df["HasMortgage"].dropna().unique())
        purpose_options = sorted(df["LoanPurpose"].dropna().unique())
        loan_term_options = sorted(df["LoanTerm"].dropna().unique().tolist())

        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)
            form_values = {}

            form_values["Age"] = c1.number_input("Age", min_value=18, max_value=75, value=int(df["Age"].median()))
            form_values["Income"] = c2.number_input("Income", min_value=10000.0, value=float(df["Income"].median()), step=1000.0)
            form_values["LoanAmount"] = c3.number_input("Loan Amount", min_value=1000.0, value=float(df["LoanAmount"].median()), step=1000.0)

            form_values["CreditScore"] = c1.number_input("Credit Score", min_value=300, max_value=850, value=int(df["CreditScore"].median()))
            form_values["InterestRate"] = c2.number_input("Interest Rate", min_value=0.0, value=float(df["InterestRate"].median()), step=0.1)
            form_values["DTIRatio"] = c3.number_input("DTI Ratio", min_value=0.0, max_value=2.0, value=float(round(df["DTIRatio"].median(), 2)), step=0.01)

            form_values["MonthsEmployed"] = c1.number_input("Months Employed", min_value=0, max_value=600, value=int(df["MonthsEmployed"].median()))
            form_values["NumCreditLines"] = c2.number_input("Number of Credit Lines", min_value=0, max_value=20, value=int(df["NumCreditLines"].median()))
            form_values["LoanTerm"] = c3.selectbox("Loan Term", loan_term_options, index=loan_term_options.index(int(df["LoanTerm"].median())))

            form_values["Education"] = c1.selectbox("Education", education_options)
            form_values["EmploymentType"] = c2.selectbox("Employment Type", employment_options)
            form_values["MaritalStatus"] = c3.selectbox("Marital Status", marital_options)

            form_values["HasMortgage"] = c1.selectbox("Has Mortgage", yes_no_options)
            form_values["HasDependents"] = c2.selectbox("Has Dependents", yes_no_options)
            form_values["HasCoSigner"] = c3.selectbox("Has Co-Signer", yes_no_options)
            form_values["LoanPurpose"] = st.selectbox("Loan Purpose", purpose_options)

            run_prediction = st.form_submit_button("Predict Default Risk")

        if run_prediction:
            prediction_row = build_prediction_row(form_values)
            pipeline = model_bundle["pipeline"]
            threshold = float(model_bundle.get("threshold", 0.5))
            probability = float(pipeline.predict_proba(prediction_row)[0][1])
            prediction = int(probability >= threshold)
            label = "Default likely" if prediction == 1 else "Paid back likely"
            risk_label = risk_label_from_probability(probability)

            col1, col2, col3 = st.columns(3)
            col1.metric("Prediction", label)
            col2.metric("Default probability", f"{probability * 100:.1f}%")
            col3.metric("Risk label", risk_label)

            st.session_state["latest_applicant_context"] = {
                "raw_form_values": form_values,
                "engineered_features": prediction_row.iloc[0].to_dict(),
                "default_probability": probability,
                "risk_label": risk_label,
                "decision": label,
                "threshold": threshold,
            }

            with sqlite3.connect(DB_PATH) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO predictions
                    (LoanID, DefaultProbability, RiskLabel, Decision)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        "MANUAL_INPUT",
                        probability,
                        risk_label,
                        label,
                    ),
                )
                conn.commit()

            st.success("Prediction complete. A sample result was also saved in the predictions table.")
            st.dataframe(prediction_row, use_container_width=True, hide_index=True)

    with right:
        st.subheader("Top Model Features")
        if feature_importance.empty:
            st.info("Feature importance will appear after training finishes.")
        else:
            display_features = feature_importance.head(12).copy()
            display_features["feature"] = display_features["feature"].apply(clean_feature_label)
            fig = px.bar(
                display_features.sort_values("importance"),
                x="importance",
                y="feature",
                orientation="h",
                title="Most Influential Features",
                labels={"importance": "Importance", "feature": "Feature"},
            )
            st.plotly_chart(apply_chart_style(fig, 460), use_container_width=True)


# Page 5: Project Chatbot
elif page == "Project Chatbot":
    st.title("Loan Risk Assistant")
    st.caption("Ask about applicant risk, approval chances, profile strength, and project insights.")

    default_api_key = st.session_state.get("groq_api_key") or os.getenv("GROQ_API_KEY", "")
    api_key = st.text_input(
        "Groq API Key",
        value=default_api_key,
        type="password",
        help="Used only to generate chatbot answers from your project context through Groq.",
    )
    st.session_state["groq_api_key"] = api_key

    st.markdown("**Try asking:**")
    st.markdown(
        "- Why was my loan rejected?\n"
        "- What factors affected my risk?\n"
        "- How can I improve my approval chances?\n"
        "- Summarize my profile.\n"
        "- What is my risk level?"
    )

    if "latest_applicant_context" not in st.session_state:
        st.info("Run a prediction in the ML Predictor page first if you want applicant-specific answers.")

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = [
            {
                "role": "assistant",
                "content": "Hi - I can explain loan risk, approval chances, profile strength, and project insights using your prediction results and project data.",
                "sources": ["project notes"],
            }
        ]

    for message in st.session_state["chat_messages"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("sources"):
                st.caption("Sources: " + ", ".join(message["sources"]))

    user_question = st.chat_input("Ask about your loan risk or the project")
    if user_question:
        st.session_state["chat_messages"].append(
            {"role": "user", "content": user_question, "sources": []}
        )
        with st.chat_message("user"):
            st.write(user_question)

        if not api_key:
            with st.chat_message("assistant"):
                st.warning("Add your Groq API key to start the chatbot.")
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": "Add your Groq API key to start the chatbot.",
                    "sources": [],
                }
            )
        else:
            with st.chat_message("assistant"):
                with st.spinner("Searching project files and preparing an answer..."):
                    try:
                        result = ask_project_chatbot(
                            question=user_question,
                            api_key=api_key,
                            db_path=DB_PATH,
                            metrics_path=METRICS_PATH,
                            feature_path=FEATURE_IMPORTANCE_PATH,
                            notes_path=PROJECT_NOTES_PATH,
                            applicant_context=st.session_state.get("latest_applicant_context"),
                        )
                        st.write(result["answer"])
                        if result["sources"]:
                            st.caption("Sources: " + ", ".join(result["sources"]))
                    except Exception as exc:
                        result = {
                            "answer": f"Chatbot error: {exc}",
                            "sources": [],
                        }
                        st.error(result["answer"])

            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                }
            )

    if st.button("Clear chat"):
        st.session_state["chat_messages"] = [
            {
                "role": "assistant",
                "content": "Hi - I can explain loan risk, approval chances, profile strength, and project insights using your prediction results and project data.",
                "sources": ["project notes"],
            }
        ]
        st.rerun()

