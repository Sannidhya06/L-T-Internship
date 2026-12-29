# Vendor Payments Analysis – Insights

**Project:** TrustGuard / OpsPilot (Day 3 – Data Wrangling and SQL)  
**Database:** PostgreSQL 18.4 (`vendor_payments` table)  
**Dataset:** 184 synthetic payment records across 12 fictional vendors (January–November 2026, reference date `2026-11-25`)  
**Total Payment Volume:** ₹49,384,884.08 (INR)

---

## Five Key Business Findings

### 1. Spending Is Heavily Concentrated in Three Vendors
Queries 1, 5, and 6 show that the top three vendors by value account for **₹28,805,877.04 (58.33%)** of total payment volume:
- **Kaveri Steel Fabricators (`VND-002`):** ₹10,844,928.93 across 22 transactions (21.96%)
- **Vindhya Civil Contractors (`VND-007`):** ₹9,078,410.61 across 14 transactions (18.38%)
- **Bharat Valve Works (`VND-001`):** ₹8,882,537.50 across 20 transactions (17.99%)

By contrast, **Zenith Logistics Pvt Ltd (`VND-004`)** has the highest transaction count (23 transactions) but represents only **₹2,278,666.87 (4.61%)** of spend, with an average payment of ₹99,072.47. Meanwhile, Vindhya Civil Contractors has the highest average invoice size at ₹648,457.90 (median ₹539,006.03). Payment approvals and supplier risk reviews should focus on these high-value vendors rather than treating all vendors equally by transaction count.

### 2. Duplicate Invoices Create Immediate Cash-Leakage Risk
Query 2 (`ROW_NUMBER()` partitioned by `vendor_id` and `invoice_number`) detected **6 duplicated invoice numbers** (12 total rows), totaling **₹1,311,981.15 (2.66% of total dataset volume)** in duplicated exposure:
- **4 invoices were paid twice:** `INV-2026-1006` (₹458,757.47), `INV-2026-1027` (₹420,024.96), `INV-2026-1069` (₹77,583.68), and `INV-2026-1127` (₹46,254.95) — representing **₹1,002,621.06** in duplicate settled payouts.
- **1 invoice is both Paid and Pending:** `INV-2026-1047` (Deccan Electricals, ₹154,376.02), risking another double payment if not blocked before processing.
- **1 invoice is both Paid and Overdue:** `INV-2026-1097` (Sahyadri Precision Tools, ₹154,984.07), creating a false overdue balance after settlement.

This demonstrates why duplicate checks on `(vendor_id, invoice_number)` are essential before releasing payment batches.

### 3. Monthly Payment Activity Peaks in March and Rebounds in October–November
Query 3 shows clear seasonal shifts across the 11-month period:
- **Peak month:** March 2026 (`2026-03`) recorded **29 invoices totaling ₹9,383,503.73** (19.00% of total volume) with the highest average invoice size (₹323,569.09), consistent with fiscal year-end billing.
- **Post-peak drop:** April 2026 (`2026-04`) fell **83.06%** to 9 invoices totaling ₹1,589,890.85.
- **Late-year surge:** October (`2026-10`, ₹6,763,798.64 across 21 invoices) and November (`2026-11`, ₹5,697,731.38 across 22 invoices) showed renewed procurement activity. Because the reference date is `2026-11-25`, **₹5,002,387.31 (87.80%)** of November's invoice value remains unpaid/pending.

Cash-flow forecasting should plan extra working capital ahead of fiscal year-end and late-year project surges.

### 4. Late, Overdue, and Failed Payments Affect a Substantial Share of Payables
Queries 4, 7, and 9 highlight delays across both settled and open invoices:
- Out of **135 Paid invoices** (₹34,425,043.50; 69.71% of total value), **38 (28.15%)** were paid after their due date, totaling **₹12,790,473.14**. Late payments averaged **16.1 days past due** (maximum 34 days).
- **Kaveri Steel Fabricators (`VND-002`)** alone accounted for 11 of the 38 late payments (57.89% late rate, ₹6,636,429.51 paid late). **Vindhya Civil Contractors (`VND-007`)** had the longest average delay at **30.5 days late** across its 2 late invoices.
- Across the **49 unpaid or failed invoices** (₹14,959,840.58; 30.29% of total value), status breaks down as 34 Pending (₹10,898,905.80), 11 Overdue (₹2,727,101.29), and 4 Failed (₹1,333,833.49).
- As of `2026-11-25`, **27 of those 49 open records (₹6,664,884.62)** are already **past due** (12 Pending, 11 Overdue, and 4 Failed), with the oldest unpaid invoice 305 days past due (`PAY-1009`). Only 22 Pending invoices (₹8,294,955.96) are not yet due.

### 5. High-Value Outliers and Missing Metadata Indicate Stronger Controls Are Needed
Queries 7, 8, and 10 point to specific accounts-payable governance opportunities:
- Using a statistical threshold of `mean + 2 * stddev` (**₹848,044.67**), Query 8 flags **4 unusually high milestone payments** totaling **₹7,435,000.00 (15.06% of total spend)**: `PAY-1149` (Vindhya Civil Contractors, ₹2,480,000.00, z-score `7.63`, currently Pending), `PAY-1052` (Kaveri Steel Fabricators, ₹1,950,000.00, Paid), `PAY-1091` (Bharat Valve Works, ₹1,625,000.00, Paid), and `PAY-1137` (Indus Automation Systems, ₹1,380,000.00, Paid).
- **6 unpaid records** (4 Pending and 2 Overdue) are missing a `payment_method`, which can stall payment runs once approved.
- Combined with the 6 duplicate invoices and 12 past-due `Pending` records still not reclassified as `Overdue`, the data shows clear value in automating three OpsPilot/TrustGuard controls: (1) pre-payment duplicate invoice blocking, (2) dual-approval workflows for invoices above the outlier threshold, and (3) automated status updates and retry alerts for aging or failed payments.

---

## Indexing and EXPLAIN Analysis

To test query performance, two B-tree indexes were evaluated against `vendor_payments` using PostgreSQL 18.4 (full script: [`sql/indexing_explain.sql`](sql/indexing_explain.sql)):
- `idx_vendor_payments_vendor_id` on `(vendor_id)`
- `idx_vendor_payments_vendor_invoice` on `(vendor_id, invoice_number)`

### Recorded Execution Plans (`EXPLAIN (ANALYZE, BUFFERS)`)

| Query | Condition | Plan Chosen | Estimated Cost | Execution Time | Buffers |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Filter by `vendor_id = 'VND-002'` (22 rows) | Before index | `Seq Scan` | `0.00..5.30` | `0.064 ms` | `shared hit=3` |
| Filter by `vendor_id = 'VND-002'` (22 rows) | After index (default) | `Seq Scan` | `0.00..5.30` | `0.037 ms` | `shared hit=3` |
| Filter by `vendor_id = 'VND-002'` (22 rows) | After index (`enable_seqscan = off`) | `Bitmap Index Scan` → `Bitmap Heap Scan` | `4.32..7.59` | `0.086 ms` | `shared hit=3 read=1` |
| Lookup by `vendor_id` + `invoice_number` (2 rows) | Before index | `Seq Scan` | `0.00..5.76` | `0.028 ms` | `shared hit=3` |
| Lookup by `vendor_id` + `invoice_number` (2 rows) | After index (default) | `Seq Scan` | `0.00..5.76` | `0.033 ms` | `shared hit=3` |
| Lookup by `vendor_id` + `invoice_number` (2 rows) | After index (`enable_seqscan = off`) | `Bitmap Index Scan` → `Bitmap Heap Scan` | `4.31..7.64` | `0.054 ms` | `shared hit=3 read=1` |

### Explanation of Observed Differences
1. **PostgreSQL kept `Seq Scan` under default settings.** The entire 184-row table occupies only **3 heap pages** (`shared hit=3`). Reading 3 pages sequentially from memory is cheaper than reading an index page plus fetching the same 3 heap pages.
2. **No fabricated speedup on small data.** The slight execution-time difference between `0.064 ms` and `0.037 ms` for the same `Seq Scan` is normal sub-millisecond timing noise/cache variance, not an index improvement.
3. **Forced index check confirms index validity.** Setting `SET LOCAL enable_seqscan = off` inside a rolled-back transaction forced PostgreSQL to use `Bitmap Index Scan` on the created B-tree indexes, increasing estimated cost (`5.30 → 7.59` and `5.76 → 7.64`) and buffer reads (`3 → 4`) on this small dataset.
4. **Why these indexes still matter at scale.** In a production table with hundreds of thousands or millions of payment records spanning thousands of pages, a selective lookup on `(vendor_id, invoice_number)` or `vendor_id` would avoid scanning the full table and switch automatically to an `Index Scan` or `Bitmap Index Scan` with substantial I/O savings.
