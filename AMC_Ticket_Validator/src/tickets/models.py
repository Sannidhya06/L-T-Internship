
from datetime import date
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class TicketStatus(str, Enum):
    OPEN = "OPEN"
    IN_PROGRESS = "IN_PROGRESS"
    CLOSED = "CLOSED"


class Ticket(BaseModel):
    ticket_id: int = Field(gt=0)
    customer_name: str
    service_date: date
    issue_description: str
    status: TicketStatus

    @field_validator("customer_name", "issue_description")
    @classmethod
    def check_not_empty(cls, value):
        if not value.strip():
            raise ValueError("This field cannot be empty")
        return value.strip()
