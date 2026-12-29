-- Indexing and EXPLAIN analysis for vendor_payments
-- Demonstrates planner behavior before and after creating a B-tree index on vendor_id
-- and a composite index on (vendor_id, invoice_number).

-- Ensure any previous test indexes are removed before baseline measurement.
DROP INDEX IF EXISTS idx_vendor_payments_vendor_id;
DROP INDEX IF EXISTS idx_vendor_payments_vendor_invoice;
ANALYZE vendor_payments;

\echo '=== BEFORE INDEX: Filter by vendor_id ==='
EXPLAIN (ANALYZE, BUFFERS)
SELECT payment_id, vendor_name, invoice_number, payment_amount, payment_status
FROM vendor_payments
WHERE vendor_id = 'VND-002';

\echo '=== BEFORE INDEX: Lookup by vendor_id + invoice_number ==='
EXPLAIN (ANALYZE, BUFFERS)
SELECT payment_id, vendor_name, invoice_number, payment_amount, payment_status
FROM vendor_payments
WHERE vendor_id = 'VND-002' AND invoice_number = 'INV-2026-1027';

-- Create B-tree indexes.
CREATE INDEX idx_vendor_payments_vendor_id
    ON vendor_payments (vendor_id);

CREATE INDEX idx_vendor_payments_vendor_invoice
    ON vendor_payments (vendor_id, invoice_number);

ANALYZE vendor_payments;

\echo '=== AFTER INDEX (default planner): Filter by vendor_id ==='
EXPLAIN (ANALYZE, BUFFERS)
SELECT payment_id, vendor_name, invoice_number, payment_amount, payment_status
FROM vendor_payments
WHERE vendor_id = 'VND-002';

\echo '=== AFTER INDEX (default planner): Lookup by vendor_id + invoice_number ==='
EXPLAIN (ANALYZE, BUFFERS)
SELECT payment_id, vendor_name, invoice_number, payment_amount, payment_status
FROM vendor_payments
WHERE vendor_id = 'VND-002' AND invoice_number = 'INV-2026-1027';

-- Educational check: force index usage to verify the indexes are valid and inspect their plan shape.
-- Note: This is NOT default planner behavior on a small 184-row table.
BEGIN;
SET LOCAL enable_seqscan = off;

\echo '=== AFTER INDEX (enable_seqscan = off): Filter by vendor_id ==='
EXPLAIN (ANALYZE, BUFFERS)
SELECT payment_id, vendor_name, invoice_number, payment_amount, payment_status
FROM vendor_payments
WHERE vendor_id = 'VND-002';

\echo '=== AFTER INDEX (enable_seqscan = off): Lookup by vendor_id + invoice_number ==='
EXPLAIN (ANALYZE, BUFFERS)
SELECT payment_id, vendor_name, invoice_number, payment_amount, payment_status
FROM vendor_payments
WHERE vendor_id = 'VND-002' AND invoice_number = 'INV-2026-1027';

ROLLBACK;
