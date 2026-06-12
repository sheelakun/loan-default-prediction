
import json
from pathlib import Path
import sqlite3

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "database" / "loan_default.db"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "loan_default_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
FEATURES_PATH = MODELS_DIR / "feature_importance.csv"
THRESHOLD_OPTIONS = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]


#  columns the model will learn from.
FEATURE_COLUMNS = [
    "Age",
    "Income",
    "LoanAmount",
    "CreditScore",
    "MonthsEmployed",
    "NumCreditLines",
    "InterestRate",
    "LoanTerm",
    "DTIRatio",
    "Education",
    "EmploymentType",
    "MaritalStatus",
    "HasMortgage",
    "HasDependents",
    "LoanPurpose",
    "HasCoSigner",
    "AgeGroup",
    "LoanToIncomeRatio",
    "LowCreditScore",
]
TARGET_COLUMN = "Default"
MAX_TRAINING_ROWS = 120000
NUMERIC_FEATURES = [
    "Age",
    "Income",
    "LoanAmount",
    "CreditScore",
    "MonthsEmployed",
    "NumCreditLines",
    "InterestRate",
    "LoanTerm",
    "DTIRatio",
    "LoanToIncomeRatio",
    "LowCreditScore",
]
CATEGORICAL_FEATURES = [
    "Education",
    "EmploymentType",
    "MaritalStatus",
    "HasMortgage",
    "HasDependents",
    "LoanPurpose",
    "HasCoSigner",
    "AgeGroup",
]


def load_training_data():
    # Load the cleaned application data from SQLite.
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}. Run scripts/build_database.py first."
        )

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT * FROM applications", conn)

    return df


def build_preprocessor():
    # Prepare number columns and text columns before model training.
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_models(y_train):
    # Compare a simple baseline, a tree ensemble, and XGBoost.
    default_count = int((y_train == 1).sum())
    paid_back_count = int((y_train == 0).sum())
    scale_pos_weight = round(paid_back_count / default_count, 2) if default_count else 1.0

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=14,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
        ),
    }


def evaluate_threshold(y_test, probabilities, threshold):
    # Turn probabilities into final predictions using a chosen cutoff.
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "precision": round(precision_score(y_test, predictions, zero_division=0), 4),
        "recall": round(recall_score(y_test, predictions, zero_division=0), 4),
        "f1_score": round(f1_score(y_test, predictions, zero_division=0), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }


def evaluate_model(model_name, pipeline, x_test, y_test):
    # Measure how well the model predicts default on unseen data.
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    roc_auc = round(roc_auc_score(y_test, probabilities), 4)

    threshold_results = [evaluate_threshold(y_test, probabilities, threshold) for threshold in THRESHOLD_OPTIONS]
    ranked_thresholds = sorted(
        threshold_results,
        key=lambda item: (item["f1_score"], item["recall"], item["precision"]),
        reverse=True,
    )
    best_threshold_result = ranked_thresholds[0]

    return {
        "model": model_name,
        "accuracy": best_threshold_result["accuracy"],
        "precision": best_threshold_result["precision"],
        "recall": best_threshold_result["recall"],
        "f1_score": best_threshold_result["f1_score"],
        "roc_auc": roc_auc,
        "confusion_matrix": best_threshold_result["confusion_matrix"],
        "threshold": best_threshold_result["threshold"],
        "threshold_results": threshold_results,
    }


def choose_best_model(results):
    # Pick the best model based on F1-score first, then ROC-AUC.
    ranked = sorted(
        results,
        key=lambda item: (item["f1_score"], item["roc_auc"], item["recall"]),
        reverse=True,
    )
    return ranked[0]


def build_feature_importance(best_pipeline):
    # Save a simple importance table for the final chosen model.
    preprocessor = best_pipeline.named_steps["preprocessor"]
    model = best_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        raw_importance = model.feature_importances_
    elif hasattr(model, "coef_"):
        raw_importance = abs(model.coef_[0])
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": raw_importance,
        }
    ).sort_values("importance", ascending=False)

    return importance_df.head(20)


def train_and_save_models():
    # Load data, split it, train models, and save the best one.
    df = load_training_data()
    if len(df) > MAX_TRAINING_ROWS:
        sample_fraction = MAX_TRAINING_ROWS / len(df)
        df = (
            df.groupby(TARGET_COLUMN, group_keys=False)
            .sample(frac=sample_fraction, random_state=42)
            .reset_index(drop=True)
        )
        print(f"Using a stratified sample of {len(df):,} rows for training.")

    x = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = build_preprocessor()
    model_results = []
    trained_pipelines = {}

    for model_name, model in build_models(y_train).items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        pipeline.fit(x_train, y_train)
        model_results.append(evaluate_model(model_name, pipeline, x_test, y_test))
        trained_pipelines[model_name] = pipeline

    best_result = choose_best_model(model_results)
    best_pipeline = trained_pipelines[best_result["model"]]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model_name": best_result["model"],
        "threshold": best_result["threshold"],
        "pipeline": best_pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }
    joblib.dump(bundle, MODEL_PATH)

    metrics_payload = {
        "best_model": best_result["model"],
        "test_size": len(x_test),
        "train_size": len(x_train),
        "default_rate": round(float(y.mean()), 4),
        "results": model_results,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2))

    importance_df = build_feature_importance(best_pipeline)
    importance_df.to_csv(FEATURES_PATH, index=False)

    print("Model training complete.")
    print(f"Best model: {best_result['model']}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Saved feature importance: {FEATURES_PATH}")


if __name__ == "__main__":
    train_and_save_models()
