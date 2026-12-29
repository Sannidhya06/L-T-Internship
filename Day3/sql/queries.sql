-- TrustGuard / OpsPilot | Day 3 Vendor Payments SQL Analysis
-- 10 Business Queries executed against PostgreSQL (vendor_payments table)
-- Currency: INR | Synthetic dataset reference date: 2026-11-25

-- Query 1: Top vendors by total payment amount, showing share of overall spend and settled (Paid) amount.
SELECT
    vendor_id,
    vendor_name,
    COUNT(*) AS total_transactions,
    SUM(payment_amount) AS total_amount,
    SUM(payment_amount) FILTER (WHERE payment_status = 'Paid') AS total_paid_amount,
    ROUND(
        100.0 * SUM(payment_amount) / SUM(SUM(payment_amount)) OVER (),
        2
    ) AS pct_of_total_spend
FROM vendor_payments
GROUP BY vendor_id, vendor_name
ORDER BY total_amount DESC;

-- Query 2: Duplicate invoice detection using ROW_NUMBER() and PARTITION BY vendor_id and invoice_number.
WITH ranked_invoices AS (
    SELECT
        payment_id,
        vendor_id,
        vendor_name,
        invoice_number,
        invoice_date,
        payment_date,
        payment_amount,
        payment_status,
        ROW_NUMBER() OVER (
            PARTITION BY vendor_id, invoice_number
            ORDER BY payment_date ASC NULLS LAST, payment_id ASC
        ) AS row_num,
        COUNT(*) OVER (
            PARTITION BY vendor_id, invoice_number
        ) AS invoice_occurrences
    FROM vendor_payments
)
SELECT
    payment_id,
    vendor_id,
    vendor_name,
    invoice_number,
    invoice_date,
    payment_date,
    payment_amount,
    payment_status,
    row_num,
    invoice_occurrences,
    CASE WHEN row_num = 1 THEN 'Original' ELSE 'Duplicate' END AS record_flag
FROM ranked_invoices
WHERE invoice_occurrences > 1
ORDER BY vendor_id, invoice_number, row_num;

-- Query 3: Monthly payment totals based on invoice month, including paid vs unpaid breakdown.
SELECT
    TO_CHAR(DATE_TRUNC('month', invoice_date), 'YYYY-MM') AS invoice_month,
    COUNT(*) AS invoice_count,
    SUM(payment_amount) AS total_amount,
    COALESCE(SUM(payment_amount) FILTER (WHERE payment_status = 'Paid'), 0) AS paid_amount,
    COALESCE(SUM(payment_amount) FILTER (WHERE payment_status <> 'Paid'), 0) AS unpaid_or_failed_amount,
    ROUND(AVG(payment_amount), 2) AS avg_invoice_amount
FROM vendor_payments
GROUP BY DATE_TRUNC('month', invoice_date)
ORDER BY DATE_TRUNC('month', invoice_date);

-- Query 4: Late payment analysis by vendor for settled (Paid) invoices where payment_date exceeded due_date.
SELECT
    vendor_id,
    vendor_name,
    COUNT(*) AS paid_invoices,
    COUNT(*) FILTER (WHERE payment_date > due_date) AS late_invoices,
    ROUND(
        100.0 * COUNT(*) FILTER (WHERE payment_date > due_date) / NULLIF(COUNT(*), 0),
        2
    ) AS late_payment_rate_pct,
    ROUND(
        AVG(payment_date - due_date) FILTER (WHERE payment_date > due_date),
        1
    ) AS avg_days_late,
    COALESCE(MAX(payment_date - due_date) FILTER (WHERE payment_date > due_date), 0) AS max_days_late,
    COALESCE(SUM(payment_amount) FILTER (WHERE payment_date > due_date), 0) AS late_paid_amount
FROM vendor_payments
WHERE payment_status = 'Paid'
GROUP BY vendor_id, vendor_name
ORDER BY late_invoices DESC, avg_days_late DESC NULLS LAST;

-- Query 5: Vendors ranked by highest number of transactions, along with distinct invoice count.
SELECT
    vendor_id,
    vendor_name,
    COUNT(*) AS transaction_count,
    COUNT(DISTINCT invoice_number) AS distinct_invoices,
    COUNT(*) - COUNT(DISTINCT invoice_number) AS extra_duplicate_rows,
    SUM(payment_amount) AS total_amount
FROM vendor_payments
GROUP BY vendor_id, vendor_name
ORDER BY transaction_count DESC, total_amount DESC;

-- Query 6: Average payment amount by vendor alongside min, max, and median values.
SELECT
    vendor_id,
    vendor_name,
    COUNT(*) AS transaction_count,
    ROUND(AVG(payment_amount), 2) AS avg_payment_amount,
    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY payment_amount)::NUMERIC(12, 2) AS median_payment_amount,
    MIN(payment_amount) AS min_payment_amount,
    MAX(payment_amount) AS max_payment_amount
FROM vendor_payments
GROUP BY vendor_id, vendor_name
ORDER BY avg_payment_amount DESC;

-- Query 7: Payments grouped by payment status showing volume, total value, average, and share of total.
SELECT
    payment_status,
    COUNT(*) AS transaction_count,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_transactions,
    SUM(payment_amount) AS total_amount,
    ROUND(100.0 * SUM(payment_amount) / SUM(SUM(payment_amount)) OVER (), 2) AS pct_of_amount,
    ROUND(AVG(payment_amount), 2) AS avg_amount,
    COUNT(*) FILTER (WHERE payment_method IS NULL) AS missing_method_count
FROM vendor_payments
GROUP BY payment_status
ORDER BY total_amount DESC;

-- Query 8: Vendors with unusually high payment amounts (exceeding dataset mean + 2 standard deviations).
WITH stats AS (
    SELECT
        AVG(payment_amount) AS mean_amount,
        STDDEV_SAMP(payment_amount) AS stddev_amount
    FROM vendor_payments
),
outliers AS (
    SELECT
        vp.payment_id,
        vp.vendor_id,
        vp.vendor_name,
        vp.invoice_number,
        vp.invoice_date,
        vp.payment_amount,
        vp.payment_status,
        ROUND(s.mean_amount + 2 * s.stddev_amount, 2) AS outlier_threshold,
        ROUND((vp.payment_amount - s.mean_amount) / NULLIF(s.stddev_amount, 0), 2) AS z_score
    FROM vendor_payments vp
    CROSS JOIN stats s
    WHERE vp.payment_amount > s.mean_amount + 2 * s.stddev_amount
)
SELECT
    vendor_id,
    vendor_name,
    payment_id,
    invoice_number,
    invoice_date,
    payment_amount,
    payment_status,
    outlier_threshold,
    z_score
FROM outliers
ORDER BY payment_amount DESC;

-- Query 9: Unpaid, overdue, or failed invoices with aging relative to reference date 2026-11-25.
SELECT
    payment_id,
    vendor_id,
    vendor_name,
    invoice_number,
    invoice_date,
    due_date,
    payment_amount,
    payment_status,
    COALESCE(payment_method, 'Not Specified') AS payment_method,
    (DATE '2026-11-25' - due_date) AS days_past_due,
    CASE
        WHEN DATE '2026-11-25' > due_date THEN 'Past Due'
        ELSE 'Not Yet Due'
    END AS due_flag
FROM vendor_payments
WHERE payment_status IN ('Pending', 'Overdue', 'Failed')
ORDER BY days_past_due DESC, payment_amount DESC;

-- Query 10: Vendor monthly payment trends using window functions (cumulative spend, prior-month spend, and MoM change).
WITH vendor_monthly AS (
    SELECT
        vendor_id,
        vendor_name,
        DATE_TRUNC('month', invoice_date)::DATE AS invoice_month,
        COUNT(*) AS monthly_transactions,
        SUM(payment_amount) AS monthly_amount
    FROM vendor_payments
    GROUP BY vendor_id, vendor_name, DATE_TRUNC('month', invoice_date)::DATE
)
SELECT
    vendor_id,
    vendor_name,
    TO_CHAR(invoice_month, 'YYYY-MM') AS invoice_month,
    monthly_transactions,
    monthly_amount,
    LAG(monthly_amount) OVER (
        PARTITION BY vendor_id
        ORDER BY invoice_month
    ) AS prev_month_amount,
    monthly_amount - LAG(monthly_amount) OVER (
        PARTITION BY vendor_id
        ORDER BY invoice_month
    ) AS mom_change,
    SUM(monthly_amount) OVER (
        PARTITION BY vendor_id
        ORDER BY invoice_month
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS cumulative_vendor_spend
FROM vendor_monthly
ORDER BY vendor_id, invoice_month;
