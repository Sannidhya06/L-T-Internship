"""Exploratory Data Analysis (EDA) for synthetic vendor payments using pandas.

Covers:
1. Loading the CSV with read_csv()
2. Dataset shape
3. Column data types
4. Missing values
5. Duplicate record & duplicate invoice detection
6. Descriptive statistics
7. GroupBy aggregations and merge with vendor master metadata
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "vendor_payments.csv"

VENDOR_METADATA = pd.DataFrame(
    [
        ("VND-001", "Mechanical Equipment", "West", 30),
        ("VND-002", "Structural Steel", "South", 45),
        ("VND-003", "Electrical Systems", "West", 30),
        ("VND-004", "Logistics & Freight", "North", 15),
        ("VND-005", "IT & Digital Services", "South", 30),
        ("VND-006", "Precision Machining", "West", 30),
        ("VND-007", "Civil Construction", "Central", 60),
        ("VND-008", "Industrial Supplies", "Central", 15),
        ("VND-009", "Marine & Port Supply", "West", 45),
        ("VND-010", "Automation & Controls", "South", 30),
        ("VND-011", "Packaging Materials", "North", 15),
        ("VND-012", "HSE & Safety Gear", "North", 30),
    ],
    columns=["vendor_id", "category", "region", "contract_terms_days"],
)


def main() -> None:
    # 1. Load CSV using read_csv()
    df = pd.read_csv(DATA_PATH, parse_dates=["invoice_date", "due_date", "payment_date"])

    print("=" * 72)
    print("1. DATASET OVERVIEW")
    print("=" * 72)
    print(f"File: {DATA_PATH}")
    print(f"Shape (rows, columns): {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    # 2. Column data types
    print("\n" + "=" * 72)
    print("2. COLUMN DATA TYPES")
    print("=" * 72)
    print(df.dtypes.to_string())

    # 3. Missing values
    print("\n" + "=" * 72)
    print("3. MISSING VALUES PER COLUMN")
    print("=" * 72)
    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_summary = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
    print(missing_summary.to_string())

    # 4. Duplicate checks
    print("\n" + "=" * 72)
    print("4. DUPLICATE RECORD ANALYSIS")
    print("=" * 72)
    exact_row_dups = df.duplicated().sum()
    no_id_cols = [c for c in df.columns if c != "payment_id"]
    dup_excluding_id = df.duplicated(subset=no_id_cols).sum()
    dup_invoices = df[df.duplicated(subset=["vendor_id", "invoice_number"], keep=False)].sort_values(
        ["vendor_id", "invoice_number", "payment_id"]
    )
    print(f"Exact full-row duplicates (including payment_id): {exact_row_dups}")
    print(f"Exact duplicates excluding payment_id: {dup_excluding_id}")
    print(f"Duplicate invoice records (by vendor_id + invoice_number): {len(dup_invoices)} rows across "
          f"{dup_invoices[['vendor_id', 'invoice_number']].drop_duplicates().shape[0]} invoice numbers")
    print("\nDuplicate invoice details:")
    print(
        dup_invoices[
            ["payment_id", "vendor_id", "vendor_name", "invoice_number", "payment_date", "payment_amount", "payment_status"]
        ].to_string(index=False)
    )

    # 5. Summary statistics
    print("\n" + "=" * 72)
    print("5. PAYMENT AMOUNT STATISTICS (INR)")
    print("=" * 72)
    stats = df["payment_amount"].describe()
    print(stats.round(2).to_string())
    print(f"Total payment volume (all statuses): {df['payment_amount'].sum():,.2f}")

    paid_df = df[df["payment_status"] == "Paid"].copy()
    paid_df["days_past_due"] = (paid_df["payment_date"] - paid_df["due_date"]).dt.days
    late_paid = paid_df[paid_df["days_past_due"] > 0]
    print(f"\nPaid records: {len(paid_df)} | Late paid records: {len(late_paid)} "
          f"({len(late_paid) / len(paid_df) * 100:.1f}%)")
    if not late_paid.empty:
        print(f"Average days late (among late paid): {late_paid['days_past_due'].mean():.1f} days "
              f"| Max days late: {late_paid['days_past_due'].max()} days")

    # 6. GroupBy aggregations
    print("\n" + "=" * 72)
    print("6. GROUPBY SUMMARY BY PAYMENT STATUS")
    print("=" * 72)
    status_summary = (
        df.groupby("payment_status", as_index=False)
        .agg(
            transaction_count=("payment_id", "count"),
            total_amount=("payment_amount", "sum"),
            avg_amount=("payment_amount", "mean"),
        )
        .sort_values("total_amount", ascending=False)
    )
    print(status_summary.round(2).to_string(index=False))

    print("\n" + "=" * 72)
    print("7. GROUPBY SUMMARY BY VENDOR (TOP 5 BY TOTAL AMOUNT)")
    print("=" * 72)
    vendor_summary = (
        df.groupby(["vendor_id", "vendor_name"], as_index=False)
        .agg(
            transaction_count=("payment_id", "count"),
            total_amount=("payment_amount", "sum"),
            avg_amount=("payment_amount", "mean"),
        )
        .sort_values("total_amount", ascending=False)
    )
    print(vendor_summary.head(5).round(2).to_string(index=False))

    # 7. Merge with vendor master metadata
    print("\n" + "=" * 72)
    print("8. MERGE WITH VENDOR METADATA (SPEND BY CATEGORY & REGION)")
    print("=" * 72)
    merged = df.merge(VENDOR_METADATA, on="vendor_id", how="left")
    unmatched = merged["category"].isna().sum()
    print(f"Merged shape: {merged.shape} | Unmatched vendor rows: {unmatched}")
    region_summary = (
        merged.groupby("region", as_index=False)
        .agg(
            vendors=("vendor_id", "nunique"),
            transactions=("payment_id", "count"),
            total_amount=("payment_amount", "sum"),
        )
        .sort_values("total_amount", ascending=False)
    )
    print(region_summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
