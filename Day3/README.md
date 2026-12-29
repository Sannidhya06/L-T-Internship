# Day 3 – Vendor Payments Data Wrangling and SQL Analysis

**Project:** TrustGuard / OpsPilot  
**Assignment:** Day 3 – Data Wrangling and SQL  
**Tech Stack:** Python 3.12, pandas, PostgreSQL 18.4, SQL

## Assignment Objective
Load a synthetic vendor-payments dataset into PostgreSQL, explore data quality using pandas, answer 10 core business questions with PostgreSQL-compatible SQL, evaluate indexing using `EXPLAIN (ANALYZE, BUFFERS)`, and summarize five evidence-backed findings.

## Folder Structure

```text
Day3/
├── data/
│   └── vendor_payments.csv       # 184 synthetic vendor payment records
├── scripts/
│   ├── generate_data.py          # Deterministic synthetic CSV generator (seed=42)
│   └── explore_data.py           # pandas EDA script
├── sql/
│   ├── schema.sql                # PostgreSQL table DDL and constraints
│   ├── load_data.sql             # CSV import via \copy + validation counts
│   ├── queries.sql               # 10 analytical SQL business queries
│   └── indexing_explain.sql      # Before/after index EXPLAIN (ANALYZE, BUFFERS)
├── insights.md                   # 5 verified business findings + EXPLAIN analysis
└── README.md                     # Assignment overview and usage instructions
```

## Dataset Description
No vendor-payments CSV existed in the repository, so `scripts/generate_data.py` generates a purely synthetic, deterministic dataset at `data/vendor_payments.csv` (seed `42`, reference date `2026-11-25`, currency: INR). No real payment or vendor data is used.

- **Rows / Columns:** 184 rows, 10 columns
- **Vendors:** 12 fictional industrial and enterprise vendors (`VND-001` to `VND-012`)
- **Date Range:** `2026-01-01` to `2026-11-22`
- **Columns:** `payment_id`, `vendor_id`, `vendor_name`, `invoice_number`, `invoice_date`, `due_date`, `payment_date` (nullable), `payment_amount`, `payment_status` (`Paid`, `Pending`, `Overdue`, `Failed`), `payment_method` (nullable)
- **Built-in data quality scenarios:** 6 duplicate invoice numbers (12 rows), 49 NULL `payment_date` values (matching unpaid/failed rows), 6 NULL `payment_method` values, late payments, and 4 high-value milestone outliers.

## How to Run

### 1. Python / pandas Exploration
From the repository root:

```powershell
# Optional: regenerate the deterministic dataset
.\.venv312\Scripts\python.exe Day3\scripts\generate_data.py

# Run pandas exploration (shape, dtypes, nulls, duplicates, stats, groupby, merge)
.\.venv312\Scripts\python.exe Day3\scripts\explore_data.py
```

### 2. PostgreSQL Setup & Execution
Ensure PostgreSQL is installed and running locally (tested with PostgreSQL 18.4). Create a target database without modifying any existing databases:

```powershell
createdb -U postgres trustguard_opspilot
```

Run the SQL scripts from inside the `Day3` directory so the relative path `data/vendor_payments.csv` in `load_data.sql` resolves cleanly:

```powershell
cd Day3
psql -v ON_ERROR_STOP=1 -U postgres -d trustguard_opspilot -f sql/schema.sql
psql -v ON_ERROR_STOP=1 -U postgres -d trustguard_opspilot -f sql/load_data.sql
psql -v ON_ERROR_STOP=1 -U postgres -d trustguard_opspilot -f sql/queries.sql
psql -v ON_ERROR_STOP=1 -U postgres -d trustguard_opspilot -f sql/indexing_explain.sql
```

No passwords, credentials, or `.env` files are stored in this repository.

## Summary of the 10 SQL Queries (`sql/queries.sql`)
1. **Top vendors by total payment amount** — ranks vendors by total billed volume, settled (`Paid`) amount, and share of total spend.
2. **Duplicate invoice detection** — uses `ROW_NUMBER()` and `COUNT()` with `PARTITION BY vendor_id, invoice_number` to flag duplicate entries.
3. **Monthly payment totals** — aggregates invoice counts, total/paid/unpaid amounts, and averages by invoice month (`DATE_TRUNC`).
4. **Late payment analysis** — measures late-payment counts, late rate %, average/max days late, and late value per vendor for `Paid` invoices.
5. **Highest transaction count vendors** — compares total rows vs distinct invoice numbers to reveal both high volume and duplicate rows.
6. **Average payment amount by vendor** — reports mean, median (`PERCENTILE_CONT`), min, and max amounts per vendor.
7. **Payments by payment status** — breaks down counts, percentages, totals, averages, and missing `payment_method` counts across `Paid`, `Pending`, `Overdue`, and `Failed`.
8. **Unusually high payment amounts** — flags statistical outliers exceeding `mean + 2 * stddev` (₹848,044.67) with z-scores.
9. **Unpaid or pending invoices** — lists all `Pending`, `Overdue`, and `Failed` rows with days past due relative to `2026-11-25`.
10. **Vendor payment trends** — uses `LAG()` and a running `SUM() OVER (...)` window function to track month-over-month change and cumulative spend per vendor.

## Key Insights Snapshot
See [`insights.md`](insights.md) for the complete analysis and verified `EXPLAIN` output:
- Top 3 vendors account for **58.33%** (₹28.81M) of total spend (₹49.38M).
- **6 duplicate invoice numbers** (₹1.31M total exposure), including **4 paid twice** (₹1.00M duplicate payouts).
- March 2026 peaked at **₹9.38M** (19.00% of total volume) before dropping **83.06%** in April.
- **28.15%** of paid invoices (38 of 135) were paid late (avg 16.1 days), and **27 of 49** unpaid/failed invoices are past due as of `2026-11-25`.
- **4 high-value outliers** exceed ₹848,044.67 (₹7.44M combined), highlighting the need for tiered approvals and automated pre-payment controls.
- On 184 rows (3 heap pages), PostgreSQL correctly prefers `Seq Scan` even with B-tree indexes present; forced index plans confirm the indexes are valid and prepared for production scale.
