# Loan Default Prediction System

This project is a Streamlit-based Loan Default Prediction System. It reads loan applicant data from CSV, cleans and stores it in SQLite, performs analytics, shows dashboard visualizations, and includes a machine learning prediction page.

## Project Structure

```text
Loan Default Prediction System/
|- app.py
|- requirements.txt
|- README.md
|- data/
|  |- loan_default.csv
|  `- loan_default.csv.xlsx
|- database/
|  `- loan_default.db
|- models/
|  |- loan_default_model.joblib
|  |- model_metrics.json
|  `- feature_importance.csv
|- knowledge/
|  `- project_knowledge.md
|- scripts/
|  |- build_database.py
|  |- eda_analysis.py
|  |- chatbot_helper.py
|  `- train_model.py
`- outputs/
   `- charts/
```

## How to Run

```powershell
pip install -r requirements.txt
streamlit run app.py
```

If you are using the bundled Python runtime from this workspace:

```powershell
C:\Users\kunwa\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m streamlit run app.py
```

## Helper Scripts

Refresh the SQLite database from the CSV:

```powershell
python scripts/build_database.py
```

Run offline EDA and regenerate chart images in `outputs/charts/`:

```powershell
python scripts/eda_analysis.py
```

Train and save the ML models:

```powershell
python scripts/train_model.py
```

## Current Project Scope

- Streamlit UI
- CSV dataset loading and cleaning
- SQLite database storage in `database/loan_default.db`
- Analytics metrics and grouped summaries
- Plotly dashboard charts
- ML model comparison:
  - Logistic Regression
  - Random Forest
  - XGBoost
- Threshold tuning for the final model
- Streamlit prediction page
- Streamlit RAG chatbot using:
  - SQLite data
  - model metrics
  - feature importance
  - project notes
