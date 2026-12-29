-- Load synthetic vendor-payments CSV data into PostgreSQL.
-- Run this script from the Day3 directory:
--   psql -d trustguard_opspilot -f sql/load_data.sql

TRUNCATE TABLE vendor_payments;

\copy vendor_payments (payment_id, vendor_id, vendor_name, invoice_number, invoice_date, due_date, payment_date, payment_amount, payment_status, payment_method) FROM 'data/vendor_payments.csv' WITH (FORMAT csv, HEADER true, NULL '');

-- Refresh planner statistics after bulk load.
ANALYZE vendor_payments;

-- Verify row count and NULL handling.
SELECT
    COUNT(*) AS total_rows,
    COUNT(*) FILTER (WHERE payment_date IS NULL) AS null_payment_dates,
    COUNT(*) FILTER (WHERE payment_method IS NULL) AS null_payment_methods,
    MIN(invoice_date) AS earliest_invoice,
    MAX(invoice_date) AS latest_invoice
FROM vendor_payments;
