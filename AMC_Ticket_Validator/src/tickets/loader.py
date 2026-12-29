
import csv
import logging
from pathlib import Path

from pydantic import ValidationError

from .models import Ticket

logger = logging.getLogger(__name__)


def load_tickets(file_path: str | Path):
    valid_tickets = []
    invalid_rows = []

    logger.info("Starting CSV validation: %s", file_path)

    with open(file_path, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row_number, row in enumerate(reader, start=2):
            try:
                if None in row:
                    raise ValueError("Unexpected extra CSV columns")

                ticket = Ticket(**row)
                valid_tickets.append(ticket)

                logger.info("Row %s: Valid ticket", row_number)

            except (ValidationError, ValueError) as error:
                invalid_rows.append({
                    "row": row_number,
                    "data": row,
                    "error": str(error)
                })

                logger.error("Row %s: Invalid - %s", row_number, error)

    logger.info(
        "Completed. Valid: %s, Invalid: %s",
        len(valid_tickets),
        len(invalid_rows)
    )

    return valid_tickets, invalid_rows
