-- Schema definition for the TrustGuard / OpsPilot vendor_payments table
-- Target RDBMS: PostgreSQL 15+ (tested on PostgreSQL 18.4)

DROP TABLE IF EXISTS vendor_payments;

CREATE TABLE vendor_payments (
    payment_id      VARCHAR(20)     PRIMARY KEY,
    vendor_id       VARCHAR(20)     NOT NULL,
    vendor_name     VARCHAR(120)    NOT NULL,
    invoice_number  VARCHAR(30)     NOT NULL,
    invoice_date    DATE            NOT NULL,
    due_date        DATE            NOT NULL,
    payment_date    DATE,
    payment_amount  NUMERIC(12, 2)  NOT NULL CHECK (payment_amount > 0),
    payment_status  VARCHAR(20)     NOT NULL CHECK (payment_status IN ('Paid', 'Pending', 'Overdue', 'Failed')),
    payment_method  VARCHAR(30),
    CONSTRAINT chk_due_date_after_invoice CHECK (due_date >= invoice_date),
    CONSTRAINT chk_paid_has_date CHECK (
        (payment_status = 'Paid' AND payment_date IS NOT NULL)
        OR (payment_status <> 'Paid' AND payment_date IS NULL)
    )
);
