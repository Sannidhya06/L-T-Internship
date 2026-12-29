
import logging

from src.tickets.loader import load_tickets

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

valid, invalid = load_tickets("data/tickets.csv")

print("\nVALID TICKETS:", len(valid))
print("INVALID TICKETS:", len(invalid))

for ticket in valid:
    print(ticket)

for row in invalid:
    print("Invalid row:", row)
