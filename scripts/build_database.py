
# Build Database Script
# Reads the raw CSV, cleans the data, creates features, and
# stores the final table in SQLite.



# Imports

import sqlite3
from pathlib import Path
import pandas as pd


# Project paths

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "data" / "loan_default.csv"
DB_PATH = PROJECT_ROOT / "database" / "loan_default.db"


# Clean the data before saving it into SQL.
def clean_data(df: pd.DataFrame):
    print("\nCleaning data...")
    before_rows = len(df)
    df = df.drop_duplicates().copy()
    print(f"Duplicate rows removed: {before_rows - len(df):,}")

    # Fill missing number values with the median.
    number_cols = df.select_dtypes(include="number").columns
    df[number_cols] = df[number_cols].fillna(df[number_cols].median())

    # Fill missing text values with the most common value.(mode)
    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        mode = df[col].mode(dropna=True)
        fallback = mode.iloc[0] if not mode.empty else "Unknown"
        df[col] = df[col].fillna(fallback)

    print("Creating new features...")
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[0, 25, 35, 45, 55, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "55+"],
    ).astype(str)
    df["LoanToIncomeRatio"] = (df["LoanAmount"] / df["Income"]).round(2)
    df["LowCreditScore"] = (df["CreditScore"] < 580).astype(int)

    return df


# Save the cleaned data into the SQLite database.
def save_to_database(df: pd.DataFrame):
    print("\nSaving to SQL database...")
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("applications", conn, if_exists="replace", index=False)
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


# Main function that runs the full CSV to database process.
def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {CSV_PATH}")

    print("Loading dataset...")
    df = pd.read_csv(CSV_PATH)

    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values before cleaning:")
    print(df.isna().sum())

    print("\nDefault rate:")
    print(df["Default"].value_counts(normalize=True) * 100)

    cleaned_df = clean_data(df)

    print("\nMissing values after cleaning:")
    print(cleaned_df.isna().sum())
    print("\nEngineered features preview:")
    print(cleaned_df[["AgeGroup", "LoanToIncomeRatio", "LowCreditScore"]].head())

    save_to_database(cleaned_df)
    print(f"Total records stored: {len(cleaned_df):,}")
    print(f"Database path: {DB_PATH}")


if __name__ == "__main__":
    main()
