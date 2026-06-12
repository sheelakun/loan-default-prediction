
# EDA Analysis Script
# Loads cleaned SQL data, checks data quality, and saves
# offline exploratory charts as PNG files.



# Imports

import sqlite3
from pathlib import Path
import matplotlib
import pandas as pd
import seaborn as sns



matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Project paths

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "database" / "loan_default.db"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "charts"


# Load the cleaned data from the SQL database.
def load_data():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            "loan_default.db was not found. Run app.py or scripts/build_database.py first."
        )

    print("Loading data from SQL...")
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT * FROM applications", conn)

    print(f"Data loaded. Total records: {len(df):,}")
    print(f"Columns: {df.columns.tolist()}")
    return df


# Print basic checks so we know the data is clean.
def print_data_quality(df: pd.DataFrame):
    print("\nData Quality Checks")
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    if "LoanID" in df.columns:
        print(f"Duplicate LoanID values: {df['LoanID'].duplicated().sum():,}")

    missing = df.isna().sum()
    print(f"Total missing values: {missing.sum():,}")
    if missing.sum() > 0:
        print("\nMissing values by column:")
        print(missing[missing > 0])
    else:
        print("Missing values by column: None")

    print("\nDefault counts:")
    print(df["Default"].value_counts().sort_index())
    print(f"Default rate: {df['Default'].mean() * 100:.2f}%")

    print("\nBasic statistics:")
    print(df.describe())


# Add labels on top of bar charts.
def save_bar_labels(ax, bars, values, suffix="", y_offset=0.2):
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + y_offset,
            f"{val:,.1f}{suffix}" if suffix else f"{val:,.0f}",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )


# Create and save the EDA charts as image files.
def create_charts(df: pd.DataFrame):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_style("whitegrid")
    plt.rcParams["figure.facecolor"] = "white"

    print("\nCreating Chart 1: Default overview...")
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = df["Default"].value_counts().sort_index()
    labels = ["Paid Back", "Defaulted"]
    colors = ["#639922", "#E24B4A"]
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", linewidth=1.5)
    ax.set_title("Overall Default Status", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Number of Applicants")
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 500,
            f"{val:,}\n({val / len(df) * 100:.1f}%)",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "chart1_default_overview.png", dpi=150)
    plt.close()

    print("Creating Chart 2: Default rate by loan purpose...")
    fig, ax = plt.subplots(figsize=(10, 5))
    purpose = df.groupby("LoanPurpose")["Default"].mean().sort_values(ascending=False) * 100
    bars = ax.bar(purpose.index, purpose.values, color="#E24B4A", edgecolor="white")
    ax.set_title("Default Rate by Loan Purpose (%)", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Default Rate (%)")
    plt.xticks(rotation=30, ha="right")
    save_bar_labels(ax, bars, purpose.values, suffix="%")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "chart2_by_purpose.png", dpi=150)
    plt.close()

    print("Creating Chart 3: Default rate by age group...")
    fig, ax = plt.subplots(figsize=(8, 4))
    age = df.groupby("AgeGroup", observed=True)["Default"].mean().sort_index() * 100
    bars = ax.bar(age.index, age.values, color="#378ADD", edgecolor="white")
    ax.set_title("Default Rate by Age Group (%)", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Default Rate (%)")
    save_bar_labels(ax, bars, age.values, suffix="%")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "chart3_by_age.png", dpi=150)
    plt.close()

    print("Creating Chart 4: Credit score distribution...")
    fig, ax = plt.subplots(figsize=(9, 4))
    df[df["Default"] == 0]["CreditScore"].hist(
        bins=40, alpha=0.6, color="#639922", label="Paid Back", ax=ax
    )
    df[df["Default"] == 1]["CreditScore"].hist(
        bins=40, alpha=0.6, color="#E24B4A", label="Defaulted", ax=ax
    )
    ax.set_title("Credit Score Distribution by Default Status", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Credit Score")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "chart4_credit_score.png", dpi=150)
    plt.close()

    print("Creating Chart 5: Default rate by employment type...")
    fig, ax = plt.subplots(figsize=(8, 4))
    emp = df.groupby("EmploymentType")["Default"].mean().sort_values(ascending=False) * 100
    bars = ax.bar(emp.index, emp.values, color="#EF9F27", edgecolor="white")
    ax.set_title("Default Rate by Employment Type (%)", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Default Rate (%)")
    save_bar_labels(ax, bars, emp.values, suffix="%")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "chart5_by_employment.png", dpi=150)
    plt.close()

    print("Creating Chart 6: Income vs loan amount...")
    fig, ax = plt.subplots(figsize=(8, 5))
    sample = df.sample(min(2000, len(df)), random_state=42)
    ax.scatter(
        sample[sample["Default"] == 0]["Income"],
        sample[sample["Default"] == 0]["LoanAmount"],
        alpha=0.4,
        color="#639922",
        label="Paid Back",
        s=15,
    )
    ax.scatter(
        sample[sample["Default"] == 1]["Income"],
        sample[sample["Default"] == 1]["LoanAmount"],
        alpha=0.4,
        color="#E24B4A",
        label="Defaulted",
        s=15,
    )
    ax.set_title("Income vs Loan Amount", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Income")
    ax.set_ylabel("Loan Amount")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "chart6_income_vs_loan.png", dpi=150)
    plt.close()

    print("Creating Chart 7: DTI ratio by default status...")
    fig, ax = plt.subplots(figsize=(7, 4))
    df.boxplot(
        column="DTIRatio",
        by="Default",
        ax=ax,
        patch_artist=True,
        boxprops=dict(facecolor="#E6F1FB", color="#378ADD"),
        medianprops=dict(color="#E24B4A", linewidth=2),
    )
    ax.set_title("DTI Ratio by Default Status", fontsize=14, fontweight="bold")
    plt.suptitle("")
    ax.set_xlabel("Default (0 = Paid Back, 1 = Defaulted)")
    ax.set_ylabel("DTI Ratio")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "chart7_dti_ratio.png", dpi=150)
    plt.close()

    print("Charts saved successfully.")


# Main function for running the EDA script.
def main():
    df = load_data()
    print_data_quality(df)
    create_charts(df)


if __name__ == "__main__":
    main()
