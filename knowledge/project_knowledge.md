# Loan Default Prediction System Notes

This project reads loan applicant data from a CSV dataset, cleans it, stores it in SQLite, performs analytics, and shows dashboard visualizations in Streamlit.

The project also includes machine learning for loan default prediction. The current compared models are Logistic Regression, Random Forest, and XGBoost.

The final selected model is Logistic Regression because, after threshold tuning, it gave the best F1-score among the tested models. The selected decision threshold is 0.60.

Threshold tuning was used because the dataset is imbalanced. There are many more paid-back cases than default cases, so testing multiple thresholds helped improve the final classification balance.

The dashboard focuses on key analytics such as total applicants, default rate, loan outcomes by risk segment, default rate by loan purpose, credit score distribution, default rate heatmap by age and employment, average DTI ratio by outcome, and income vs loan amount.

The chatbot should answer grounded project questions only. It can explain analytics, model comparison, threshold choice, top features, Streamlit flow, SQL storage, and simple applicant lookups when a Loan ID is provided.

The dataset does not contain repayment timeline or installment history, so the project cannot answer questions about exactly when borrowers stopped paying.
