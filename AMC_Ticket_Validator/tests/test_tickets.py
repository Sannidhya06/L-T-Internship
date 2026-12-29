
import pytest
from pydantic import ValidationError

from src.tickets.models import Ticket
from src.tickets.loader import load_tickets


# Test 1: Valid ticket
def test_valid_ticket(tmp_path):
    csv_file = tmp_path / "tickets.csv"

    csv_file.write_text(
        "ticket_id,customer_name,service_date,issue_description,status\n"
        "101,Rahul,2026-12-05,AC not cooling,OPEN\n",
        encoding="utf-8"
    )

    valid, invalid = load_tickets(csv_file)

    assert len(valid) == 1
    assert len(invalid) == 0


# Test 2: Missing required field
def test_missing_field():
    with pytest.raises(ValidationError):
        Ticket(
            customer_name="Rahul",
            service_date="2026-12-05",
            issue_description="AC not cooling",
            status="OPEN"
        )


# Test 3: Invalid date
def test_bad_date():
    with pytest.raises(ValidationError):
        Ticket(
            ticket_id=101,
            customer_name="Rahul",
            service_date="not-a-date",
            issue_description="AC not cooling",
            status="OPEN"
        )


# Test 4: Invalid enum/status
def test_bad_enum():
    with pytest.raises(ValidationError):
        Ticket(
            ticket_id=101,
            customer_name="Rahul",
            service_date="2026-12-05",
            issue_description="AC not cooling",
            status="WRONG_STATUS"
        )


# Test 5: Empty CSV file
def test_empty_file(tmp_path):
    csv_file = tmp_path / "empty.csv"
    csv_file.write_text("", encoding="utf-8")

    valid, invalid = load_tickets(csv_file)

    assert len(valid) == 0
    assert len(invalid) == 0
