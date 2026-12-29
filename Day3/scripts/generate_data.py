"""Generate a deterministic, purely synthetic vendor-payments CSV dataset.

All vendor names, invoices, dates, and payment amounts are fictional and
created solely for the L&T Internship TrustGuard / OpsPilot Day 3 SQL assignment.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 42
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "vendor_payments.csv"

VENDORS = [
    ("VND-001", "Bharat Valve Works", 30, (180_000, 480_000), 18),
    ("VND-002", "Kaveri Steel Fabricators", 45, (220_000, 560_000), 20),
    ("VND-003", "Deccan Electricals", 30, (110_000, 320_000), 19),
    ("VND-004", "Zenith Logistics Pvt Ltd", 15, (45_000, 145_000), 22),
    ("VND-005", "Horizon IT Services", 30, (90_000, 260_000), 16),
    ("VND-006", "Sahyadri Precision Tools", 30, (75_000, 210_000), 15),
    ("VND-007", "Vindhya Civil Contractors", 60, (250_000, 620_000), 13),
    ("VND-008", "Narmada Industrial Gases", 15, (35_000, 95_000), 14),
    ("VND-009", "Konkan Marine Supplies", 45, (85_000, 240_000), 10),
    ("VND-010", "Indus Automation Systems", 30, (140_000, 390_000), 12),
    ("VND-011", "Surya Packaging Solutions", 15, (28_000, 78_000), 8),
    ("VND-012", "Aravalli Safety Gear", 30, (32_000, 88_000), 7),
]

# Monthly weights (Jan–Nov 2026): March fiscal year-end and Oct–Nov project surge.
MONTH_WEIGHTS = {
    1: 0.9,
    2: 0.95,
    3: 1.55,
    4: 0.85,
    5: 0.9,
    6: 1.1,
    7: 0.95,
    8: 1.0,
    9: 1.05,
    10: 1.35,
    11: 1.25,
}

PAYMENT_METHODS = ["NEFT", "RTGS", "Wire Transfer", "Cheque", "Corporate Card"]
METHOD_WEIGHTS = [0.42, 0.25, 0.13, 0.12, 0.08]

REFERENCE_DATE = date(2026, 11, 25)


def pick_month(rng: random.Random) -> int:
    months = list(MONTH_WEIGHTS.keys())
    weights = list(MONTH_WEIGHTS.values())
    return rng.choices(months, weights=weights, k=1)[0]


def random_day_in_month(rng: random.Random, year: int, month: int) -> date:
    if month == 11:
        max_day = 24
    elif month == 2:
        max_day = 28
    elif month in (4, 6, 9):
        max_day = 30
    else:
        max_day = 31
    return date(year, month, rng.randint(1, max_day))


def choose_method(rng: random.Random, amount: float) -> str:
    if amount >= 500_000:
        return rng.choices(["RTGS", "Wire Transfer", "NEFT"], weights=[0.6, 0.25, 0.15], k=1)[0]
    return rng.choices(PAYMENT_METHODS, weights=METHOD_WEIGHTS, k=1)[0]


def generate_records() -> list[dict[str, str]]:
    rng = random.Random(SEED)
    records: list[dict[str, str]] = []
    invoice_seq = 1001
    base_rows: list[dict[str, str]] = []

    for vendor_id, vendor_name, terms_days, (low, high), count in VENDORS:
        for _ in range(count):
            month = pick_month(rng)
            invoice_date = random_day_in_month(rng, 2026, month)
            due_date = invoice_date + timedelta(days=terms_days)

            # Slight seasonal bump in March and Oct-Nov
            seasonal_factor = 1.15 if month in (3, 10, 11) else 1.0
            amount = round(rng.uniform(low, high) * seasonal_factor, 2)
            invoice_number = f"INV-2026-{invoice_seq}"
            invoice_seq += 1

            # Determine realistic payment status and payment_date relative to REFERENCE_DATE
            if due_date > REFERENCE_DATE:
                # Not yet due: mostly Pending, some Paid early/on time
                status = rng.choices(["Pending", "Paid"], weights=[0.78, 0.22], k=1)[0]
            else:
                roll = rng.random()
                if roll < 0.80:
                    status = "Paid"
                elif roll < 0.90:
                    status = "Overdue"
                elif roll < 0.96:
                    status = "Pending"
                else:
                    status = "Failed"

            if status == "Paid":
                # Certain vendors experience higher late-payment rates
                late_prob = 0.45 if vendor_id in ("VND-002", "VND-007", "VND-009") else 0.20
                if rng.random() < late_prob:
                    payment_date_obj = due_date + timedelta(days=rng.randint(3, 34))
                    if payment_date_obj > REFERENCE_DATE:
                        payment_date_obj = REFERENCE_DATE
                        if payment_date_obj <= due_date:
                            payment_date_obj = due_date - timedelta(days=rng.randint(0, 4))
                else:
                    delta = rng.randint(0, min(terms_days, 14))
                    payment_date_obj = due_date - timedelta(days=delta)
                payment_date = payment_date_obj.isoformat()
                payment_method = choose_method(rng, amount)
            else:
                payment_date = ""
                # Leave a few payment_method values empty for uninitiated unpaid invoices
                if status in ("Pending", "Overdue") and rng.random() < 0.15:
                    payment_method = ""
                else:
                    payment_method = choose_method(rng, amount)

            base_rows.append(
                {
                    "vendor_id": vendor_id,
                    "vendor_name": vendor_name,
                    "invoice_number": invoice_number,
                    "invoice_date": invoice_date.isoformat(),
                    "due_date": due_date.isoformat(),
                    "payment_date": payment_date,
                    "payment_amount": f"{amount:.2f}",
                    "payment_status": status,
                    "payment_method": payment_method,
                }
            )

    # Inject 4 deliberate unusually high outlier payments (realistic large milestone bills)
    outliers = [
        {
            "vendor_id": "VND-002",
            "vendor_name": "Kaveri Steel Fabricators",
            "invoice_number": f"INV-2026-{invoice_seq}",
            "invoice_date": "2026-03-18",
            "due_date": "2026-05-02",
            "payment_date": "2026-05-14",
            "payment_amount": "1950000.00",
            "payment_status": "Paid",
            "payment_method": "RTGS",
        },
        {
            "vendor_id": "VND-007",
            "vendor_name": "Vindhya Civil Contractors",
            "invoice_number": f"INV-2026-{invoice_seq + 1}",
            "invoice_date": "2026-10-08",
            "due_date": "2026-12-07",
            "payment_date": "",
            "payment_amount": "2480000.00",
            "payment_status": "Pending",
            "payment_method": "RTGS",
        },
        {
            "vendor_id": "VND-001",
            "vendor_name": "Bharat Valve Works",
            "invoice_number": f"INV-2026-{invoice_seq + 2}",
            "invoice_date": "2026-06-11",
            "due_date": "2026-07-11",
            "payment_date": "2026-07-09",
            "payment_amount": "1625000.00",
            "payment_status": "Paid",
            "payment_method": "Wire Transfer",
        },
        {
            "vendor_id": "VND-010",
            "vendor_name": "Indus Automation Systems",
            "invoice_number": f"INV-2026-{invoice_seq + 3}",
            "invoice_date": "2026-09-22",
            "due_date": "2026-10-22",
            "payment_date": "2026-11-08",
            "payment_amount": "1380000.00",
            "payment_status": "Paid",
            "payment_method": "RTGS",
        },
    ]
    base_rows.extend(outliers)

    # Inject 6 deliberate duplicate invoice entries (5 exact double-entries + 1 triple-billed scenario?
    # Actually 4 paid-paid duplicates, 1 paid-pending duplicate, and 1 paid-overdue duplicate = 6 dup rows)
    paid_rows = [r for r in base_rows if r["payment_status"] == "Paid"]
    dup_targets = [
        (paid_rows[4], "Paid", "2026-03-29"),
        (paid_rows[18], "Paid", None),
        (paid_rows[32], "Pending", ""),
        (paid_rows[51], "Paid", None),
        (paid_rows[74], "Overdue", ""),
        (paid_rows[96], "Paid", None),
    ]
    for src, dup_status, override_pay_date in dup_targets:
        dup = dict(src)
        dup["payment_status"] = dup_status
        if override_pay_date is not None:
            dup["payment_date"] = override_pay_date
        else:
            # Duplicate processed 2-6 days after the original payment
            orig_dt = date.fromisoformat(src["payment_date"])
            dup_dt = min(orig_dt + timedelta(days=rng.randint(2, 6)), REFERENCE_DATE)
            dup["payment_date"] = dup_dt.isoformat()
        if dup_status in ("Pending", "Overdue"):
            dup["payment_date"] = ""
        base_rows.append(dup)

    # Sort chronologically by invoice_date then invoice_number for realistic payment_id ordering
    base_rows.sort(key=lambda r: (r["invoice_date"], r["invoice_number"], r["payment_date"] or "9999-99-99"))

    for idx, row in enumerate(base_rows, start=1001):
        ordered = {"payment_id": f"PAY-{idx}"}
        ordered.update(row)
        records.append(ordered)

    return records


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    records = generate_records()
    fieldnames = [
        "payment_id",
        "vendor_id",
        "vendor_name",
        "invoice_number",
        "invoice_date",
        "due_date",
        "payment_date",
        "payment_amount",
        "payment_status",
        "payment_method",
    ]
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"Generated {len(records)} synthetic records at {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
