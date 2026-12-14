import os
import pandas as pd
import sys
# R1: Load customer data
def load_raw(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return df

# Clean customer data
def clean_customers(raw):
    df = raw.copy()
    # R1: Remove extra spaces
    for col in df.columns:
        df[col] = df[col].str.strip()
    # R2: Convert plan and area_type to title case
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()
    # R3: Convert monthly_fee into integer
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )
    # R4: Convert churned Yes/No into 1/0
    df["churned"] = df["churned"].str.lower().map({
        "yes": 1,
        "no": 0
    })
    df = df.dropna(subset=["churned"])
    df["churned"] = df["churned"].astype(int)

    # R5: Remove duplicate customer IDs
    df = df.drop_duplicates(
        subset=["customer_id"],
        keep="first"
    )
    # R6: Remove invalid tenure values
    df["tenure_months"] = pd.to_numeric(
        df["tenure_months"],
        errors="coerce"
    )
    df = df.dropna(subset=["tenure_months"])
    df = df[df["tenure_months"] >= 1]
    df["tenure_months"] = df["tenure_months"].astype(int)
    # R7: Convert average speed into numeric
    # Missing values remain NaN
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"],
        errors="coerce"
    )

    # R8: Convert three columns into integers
    int_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for col in int_columns:
        df[col] = pd.to_numeric(df[col]).astype(int)
    # Keep original column order and reset index
    df = df[raw.columns].reset_index(drop=True)

    return df
# Calculate churn rate by category
def churn_rate_by(df, column):
    result = df.groupby(column)["churned"].mean() * 100
    return result.round(1).sort_index()
# Main function
def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    path = argv[0] if argv else "data/customers.csv"
    raw = load_raw(path)
    clean = clean_customers(raw)
    os.makedirs("out", exist_ok=True)
    clean.to_csv("out/customers_clean.csv", index=False)
    print("Raw rows:", len(raw))
    print("Clean rows:", len(clean))
    print("Churn rate:", f"{clean['churned'].mean() * 100:.1f}%")
    print("Missing avg_speed_mbps:", clean["avg_speed_mbps"].isna().sum())
    return 0
if __name__ == "__main__":
    sys.exit(main())
