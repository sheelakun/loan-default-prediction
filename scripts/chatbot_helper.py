import json
import re
import sqlite3
from pathlib import Path

import pandas as pd


LOAN_ID_PATTERN = re.compile(r"\b[A-Z0-9]{8,}\b")


def load_project_notes(notes_path: Path):
    if not notes_path.exists():
        return ""
    return notes_path.read_text(encoding="utf-8")


def load_model_metrics(metrics_path: Path):
    if not metrics_path.exists():
        return {}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def load_feature_importance(feature_path: Path):
    if not feature_path.exists():
        return pd.DataFrame()
    return pd.read_csv(feature_path)


def clean_feature_label(label: str):
    cleaned = label.replace("num__", "").replace("cat__", "")
    cleaned = cleaned.replace("LoanToIncomeRatio", "Loan-to-income ratio")
    cleaned = cleaned.replace("CreditScore", "Credit score")
    cleaned = cleaned.replace("InterestRate", "Interest rate")
    cleaned = cleaned.replace("MonthsEmployed", "Months employed")
    cleaned = cleaned.replace("NumCreditLines", "Number of credit lines")
    cleaned = cleaned.replace("LoanAmount", "Loan amount")
    cleaned = cleaned.replace("LoanTerm", "Loan term")
    cleaned = cleaned.replace("DTIRatio", "DTI ratio")
    cleaned = cleaned.replace("AgeGroup", "Age group")
    cleaned = cleaned.replace("EmploymentType", "Employment type")
    cleaned = cleaned.replace("HasCoSigner", "Has co-signer")
    cleaned = cleaned.replace("HasDependents", "Has dependents")
    cleaned = cleaned.replace("HasMortgage", "Has mortgage")
    cleaned = cleaned.replace("_", " ")
    return cleaned.strip()


def find_loan_id(question: str):
    match = LOAN_ID_PATTERN.search(question.upper())
    return match.group(0) if match else None


def query_loan_record(db_path: Path, loan_id: str):
    if not db_path.exists():
        return None

    with sqlite3.connect(db_path) as conn:
        return pd.read_sql(
            "SELECT * FROM applications WHERE UPPER(LoanID) = ?",
            conn,
            params=(loan_id.upper(),),
        )


def build_dataset_summary(db_path: Path):
    if not db_path.exists():
        return {}

    with sqlite3.connect(db_path) as conn:
        total_applicants = conn.execute("SELECT COUNT(*) FROM applications").fetchone()[0]
        defaults = conn.execute('SELECT COUNT(*) FROM applications WHERE "Default" = 1').fetchone()[0]
        paid_back = conn.execute('SELECT COUNT(*) FROM applications WHERE "Default" = 0').fetchone()[0]

        top_purpose = pd.read_sql(
            """
            SELECT LoanPurpose, ROUND(AVG("Default") * 100, 2) AS default_rate
            FROM applications
            GROUP BY LoanPurpose
            ORDER BY default_rate DESC
            LIMIT 1
            """,
            conn,
        )

    default_rate = round((defaults / total_applicants) * 100, 2) if total_applicants else 0.0
    summary = {
        "total_applicants": total_applicants,
        "defaults": defaults,
        "paid_back": paid_back,
        "default_rate": default_rate,
    }
    if not top_purpose.empty:
        summary["highest_default_purpose"] = top_purpose.iloc[0]["LoanPurpose"]
        summary["highest_default_purpose_rate"] = float(top_purpose.iloc[0]["default_rate"])
    return summary


def build_project_insights(db_path: Path):
    if not db_path.exists():
        return {}

    insights = {}
    with sqlite3.connect(db_path) as conn:
        top_purpose = pd.read_sql(
            """
            SELECT LoanPurpose, ROUND(AVG("Default") * 100, 2) AS default_rate
            FROM applications
            GROUP BY LoanPurpose
            ORDER BY default_rate DESC
            LIMIT 3
            """,
            conn,
        )

        age_employment = pd.read_sql(
            """
            SELECT AgeGroup, EmploymentType, ROUND(AVG("Default") * 100, 2) AS default_rate
            FROM applications
            GROUP BY AgeGroup, EmploymentType
            ORDER BY default_rate DESC
            LIMIT 5
            """,
            conn,
        )

        outcome_profile = pd.read_sql(
            """
            SELECT
                ROUND(AVG(CASE WHEN "Default" = 1 THEN Income END), 2) AS avg_income_defaulted,
                ROUND(AVG(CASE WHEN "Default" = 0 THEN Income END), 2) AS avg_income_paid_back,
                ROUND(AVG(CASE WHEN "Default" = 1 THEN LoanAmount END), 2) AS avg_loan_defaulted,
                ROUND(AVG(CASE WHEN "Default" = 0 THEN LoanAmount END), 2) AS avg_loan_paid_back,
                ROUND(AVG(CASE WHEN "Default" = 1 THEN CreditScore END), 2) AS avg_credit_defaulted,
                ROUND(AVG(CASE WHEN "Default" = 0 THEN CreditScore END), 2) AS avg_credit_paid_back
            FROM applications
            """,
            conn,
        )

    if not top_purpose.empty:
        insights["top_default_purposes"] = top_purpose.to_dict(orient="records")
    if not age_employment.empty:
        insights["highest_risk_age_employment_groups"] = age_employment.to_dict(orient="records")
    if not outcome_profile.empty:
        insights["outcome_profile"] = outcome_profile.iloc[0].to_dict()
    return insights


def clean_context_labels(text: str):
    cleaned = text
    replacements = {
        "avg_income_defaulted": "average income for defaulted applicants",
        "avg_income_paid_back": "average income for paid-back applicants",
        "avg_loan_defaulted": "average loan amount for defaulted applicants",
        "avg_loan_paid_back": "average loan amount for paid-back applicants",
        "avg_credit_defaulted": "average credit score for defaulted applicants",
        "avg_credit_paid_back": "average credit score for paid-back applicants",
        "highest_risk_age_employment_groups": "highest-risk age and employment groups",
        "top_default_purposes": "loan purposes with the highest default rates",
        "outcome_profile": "outcome profile summary",
    }
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)
    return cleaned


def build_applicant_context(applicant_record: dict, db_path: Path):
    if not applicant_record:
        return {}

    row = applicant_record.get("raw_form_values", {})
    engineered = applicant_record.get("engineered_features", {})
    probability = float(applicant_record.get("default_probability", 0.0))
    risk_label = applicant_record.get("risk_label", "Unknown")
    decision = applicant_record.get("decision", "Unknown")

    risk_increasing = []
    risk_reducing = []
    recommendations = []

    credit_score = float(row.get("CreditScore", 0))
    dti_ratio = float(row.get("DTIRatio", 0))
    income = float(row.get("Income", 0))
    loan_amount = float(row.get("LoanAmount", 0))
    months_employed = float(row.get("MonthsEmployed", 0))
    loan_to_income = float(engineered.get("LoanToIncomeRatio", 0))

    if credit_score < 580:
        risk_increasing.append("Low credit score increases default risk.")
        recommendations.append("Improve your credit score by lowering missed payments and outstanding balances.")
    elif credit_score >= 700:
        risk_reducing.append("Strong credit score supports a lower-risk profile.")

    if dti_ratio > 0.45:
        risk_increasing.append("High debt-to-income ratio suggests repayment pressure.")
        recommendations.append("Lower your debt-to-income ratio by reducing debt or increasing income.")
    elif dti_ratio < 0.35:
        risk_reducing.append("Healthy debt-to-income ratio supports repayment ability.")

    if loan_to_income > 2:
        risk_increasing.append("The requested loan is high relative to income.")
        recommendations.append("Consider requesting a smaller loan amount.")
    elif loan_to_income < 1.3:
        risk_reducing.append("Loan amount is moderate relative to income.")

    if months_employed < 24:
        risk_increasing.append("Short employment history may reduce repayment confidence.")
        recommendations.append("A longer and more stable employment history can improve the application.")
    elif months_employed >= 60:
        risk_reducing.append("Stable employment history supports lower risk.")

    if row.get("HasCoSigner") == "Yes":
        risk_reducing.append("Having a co-signer may reduce perceived lending risk.")

    if row.get("EmploymentType") == "Unemployed":
        risk_increasing.append("Unemployed status raises repayment risk.")
        recommendations.append("Stable employment can improve approval chances.")

    if income < 50000:
        risk_increasing.append("Lower income may make repayment harder.")
        recommendations.append("Higher income or a smaller loan would improve affordability.")

    summary = {
        "decision": decision,
        "risk_label": risk_label,
        "default_probability_percent": round(probability * 100, 2),
        "credit_score": credit_score,
        "income": income,
        "loan_amount": loan_amount,
        "dti_ratio": dti_ratio,
        "employment_type": row.get("EmploymentType"),
        "loan_purpose": row.get("LoanPurpose"),
        "loan_to_income_ratio": loan_to_income,
        "risk_increasing_factors": risk_increasing,
        "risk_reducing_factors": risk_reducing,
        "recommendations": recommendations[:5],
    }

    if db_path.exists():
        with sqlite3.connect(db_path) as conn:
            averages = pd.read_sql(
                """
                SELECT
                    ROUND(AVG(Income), 2) AS avg_income,
                    ROUND(AVG(LoanAmount), 2) AS avg_loan_amount,
                    ROUND(AVG(CreditScore), 2) AS avg_credit_score,
                    ROUND(AVG(DTIRatio), 2) AS avg_dti_ratio
                FROM applications
                """,
                conn,
            ).iloc[0].to_dict()
        summary["comparison_to_average"] = {
            "income_vs_average": "above average" if income > averages["avg_income"] else "below average",
            "loan_amount_vs_average": "above average" if loan_amount > averages["avg_loan_amount"] else "below average",
            "credit_score_vs_average": "above average" if credit_score > averages["avg_credit_score"] else "below average",
            "dti_vs_average": "above average" if dti_ratio > averages["avg_dti_ratio"] else "below average",
        }

    return summary


def build_direct_applicant_answer(question: str, applicant_summary: dict):
    if not applicant_summary:
        return None

    question_lower = question.lower()
    decision = applicant_summary.get("decision", "Unknown")
    risk_label = applicant_summary.get("risk_label", "Unknown")
    probability = applicant_summary.get("default_probability_percent", 0)
    risk_increasing = applicant_summary.get("risk_increasing_factors", [])
    risk_reducing = applicant_summary.get("risk_reducing_factors", [])
    recommendations = applicant_summary.get("recommendations", [])
    comparison = applicant_summary.get("comparison_to_average", {})

    if "why was my loan rejected" in question_lower or "why was my loan approved" in question_lower:
        if decision == "Default likely":
            lines = [
                f"Your application was flagged as higher risk because the model predicted **{probability:.1f}% default probability**, which falls into the **{risk_label}** category."
            ]
            if risk_increasing:
                lines.append("The main reasons are:")
                lines.extend([f"- {item}" for item in risk_increasing[:4]])
            if recommendations:
                lines.append("To improve your chances, you could:")
                lines.extend([f"- {item}" for item in recommendations[:3]])
            return "\n".join(lines)
        return (
            f"Your application was not flagged as rejected by the model. "
            f"It was assessed as **{decision}** with **{probability:.1f}% default probability**, which is in the **{risk_label}** range."
        )

    if "what is my risk level" in question_lower or "is my application high risk or low risk" in question_lower:
        return (
            f"Your current application is in the **{risk_label}** category with an estimated "
            f"**{probability:.1f}% probability of default**."
        )

    if "what factors affected my risk" in question_lower or "why is my risk high" in question_lower:
        lines = [f"Your risk level is mainly influenced by these factors:"]
        if risk_increasing:
            lines.extend([f"- {item}" for item in risk_increasing[:5]])
        if risk_reducing:
            lines.append("Factors helping your profile:")
            lines.extend([f"- {item}" for item in risk_reducing[:3]])
        return "\n".join(lines)

    if "how can i improve my approval chances" in question_lower or "what should i change to reduce my risk" in question_lower:
        if recommendations:
            lines = ["Here are the clearest ways to improve this application:"]
            lines.extend([f"- {item}" for item in recommendations[:5]])
            return "\n".join(lines)
        return "Your profile does not show any major negative signals in the saved applicant context."

    if "summarize my profile" in question_lower or "what does my financial profile look like" in question_lower:
        return (
            f"Your profile shows a credit score of {applicant_summary.get('credit_score')}, "
            f"income of ${applicant_summary.get('income'):,.0f}, "
            f"loan amount of ${applicant_summary.get('loan_amount'):,.0f}, and "
            f"DTI ratio of {applicant_summary.get('dti_ratio'):.2f}. "
            f"The model assessed this application as {decision} with {probability:.1f}% default probability. "
            f"Compared with the dataset average, your credit score is {comparison.get('credit_score_vs_average', 'unknown')} "
            f"and your DTI is {comparison.get('dti_vs_average', 'unknown')}."
        )

    return None


def select_context(question: str, db_path: Path, metrics_path: Path, feature_path: Path, notes_path: Path, applicant_context=None):
    question_lower = question.lower()
    sources = []
    context_parts = []

    metrics = load_model_metrics(metrics_path)
    features = load_feature_importance(feature_path)
    notes = load_project_notes(notes_path)
    dataset_summary = build_dataset_summary(db_path)
    project_insights = build_project_insights(db_path)
    applicant_summary = build_applicant_context(applicant_context or {}, db_path)

    if dataset_summary:
        context_parts.append(f"Dataset summary: {json.dumps(dataset_summary, indent=2)}")
        sources.append("database summary")

    if applicant_summary and any(
        phrase in question_lower
        for phrase in [
            "my loan",
            "my risk",
            "my profile",
            "my application",
            "approved",
            "rejected",
            "approval",
            "reduce my risk",
            "improve my chances",
            "summarize my profile",
            "income sufficient",
            "loan amount too high",
            "recommendation",
            "safe for me",
        ]
    ):
        context_parts.append(f"Applicant summary: {json.dumps(applicant_summary, indent=2)}")
        sources.append("current applicant profile")

    if project_insights and any(
        word in question_lower
        for word in [
            "risk",
            "default rate",
            "pattern",
            "purpose",
            "factors",
            "analysis",
            "insight",
            "age",
            "employment",
            "income",
            "credit score",
        ]
    ):
        context_parts.append(f"Project insights: {json.dumps(project_insights, indent=2)}")
        sources.append("project insights")

    if any(word in question_lower for word in ["model", "logistic", "random forest", "xgboost", "threshold", "f1", "recall", "precision", "roc", "accuracy"]):
        if metrics:
            context_parts.append(f"Model metrics: {json.dumps(metrics, indent=2)}")
            sources.append("model metrics")

    if any(word in question_lower for word in ["feature", "important", "importance", "age", "interest", "income", "credit"]):
        if not features.empty:
            cleaned_features = features.head(12).copy()
            cleaned_features["feature"] = cleaned_features["feature"].apply(clean_feature_label)
            top_features = cleaned_features.to_dict(orient="records")
            context_parts.append(f"Top feature importance rows: {json.dumps(top_features, indent=2)}")
            sources.append("feature importance")

    loan_id = find_loan_id(question)
    if loan_id:
        record = query_loan_record(db_path, loan_id)
        if record is not None and not record.empty:
            context_parts.append(
                f"Applicant record for LoanID {loan_id}: {record.to_json(orient='records', indent=2)}"
            )
            sources.append("loan record")
        else:
            context_parts.append(f"No applicant record was found for LoanID {loan_id}.")
            sources.append("loan record lookup")

    if any(word in question_lower for word in ["project", "dashboard", "streamlit", "sql", "database", "rag", "chatbot", "explain", "work", "pipeline"]):
        if notes:
            context_parts.append(f"Project notes: {notes}")
            sources.append("project notes")

    if any(word in question_lower for word in ["predict", "prediction", "why was this applicant", "default likely", "paid back likely"]):
        if metrics:
            context_parts.append(f"Model metrics: {json.dumps(metrics, indent=2)}")
            sources.append("model metrics")
        if not features.empty:
            cleaned_features = features.head(8).copy()
            cleaned_features["feature"] = cleaned_features["feature"].apply(clean_feature_label)
            top_features = cleaned_features.to_dict(orient="records")
            context_parts.append(f"Prediction explanation features: {json.dumps(top_features, indent=2)}")
            sources.append("feature importance")

    if not context_parts:
        if metrics:
            context_parts.append(f"Model metrics: {json.dumps(metrics, indent=2)}")
            sources.append("model metrics")
        if notes:
            context_parts.append(f"Project notes: {notes}")
            sources.append("project notes")

    combined_context = "\n\n".join(context_parts)
    return clean_context_labels(combined_context), list(dict.fromkeys(sources))


def ask_project_chatbot(question: str, api_key: str, db_path: Path, metrics_path: Path, feature_path: Path, notes_path: Path, applicant_context=None, model: str = "llama-3.1-8b-instant"):
    try:
        
        from groq import Groq
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "The Groq package is not installed in the Python environment running Streamlit."
        ) from exc

    applicant_summary = build_applicant_context(applicant_context or {}, db_path)
    direct_answer = build_direct_applicant_answer(question, applicant_summary)
    if direct_answer:
        return {
            "answer": direct_answer,
            "sources": ["current applicant profile"],
            "context": json.dumps(applicant_summary, indent=2),
        }

    context, sources = select_context(
        question,
        db_path,
        metrics_path,
        feature_path,
        notes_path,
        applicant_context=applicant_context,
    )

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful loan risk assistant for a Loan Default Prediction System. "
                    "Answer only from the retrieved project context. "
                    "If the answer is not supported by the context, say that clearly. "
                    "When the question is about a current applicant, explain the decision clearly, mention the main risk factors, and give practical improvement suggestions when appropriate. "
                    "For general insight questions, avoid raw field names, avoid overly technical wording, avoid overconfident causal claims, and answer in short, natural, user-friendly language. "
                    "Prefer phrases like 'the analysis suggests' or 'the data indicates' instead of making absolute claims. "
                    "Keep answers clear, simple, and suitable for a college project presentation."
                ),
            },
            {
                "role": "user",
                "content": f"Project context:\n{context}\n\nUser question:\n{question}",
            }
        ],
    )

    answer_text = (response.choices[0].message.content or "").strip()
    if not answer_text:
        answer_text = "I could not generate an answer from the available project context."

    return {
        "answer": answer_text,
        "sources": sources,
        "context": context,
    }
