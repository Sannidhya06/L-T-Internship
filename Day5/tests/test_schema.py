"""Unit tests for the Day 5 TriageTicket Pydantic schema."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

DAY5_DIR = Path(__file__).resolve().parent.parent
if str(DAY5_DIR) not in sys.path:
    sys.path.insert(0, str(DAY5_DIR))

from schemas import ALLOWED_URGENCY_VALUES, TriageTicket, build_triage_tool_definition  # noqa: E402


def test_valid_ticket_and_exact_four_json_fields():
    ticket = TriageTicket(
        equipment="MRI machine",
        urgency="CRITICAL",
        hospital="City Care Hospital",
        next_action="Arrange immediate technical inspection and escalate the outage.",
    )
    assert ticket.urgency == "critical"
    dumped = ticket.to_output_dict()
    assert set(dumped.keys()) == {"equipment", "urgency", "hospital", "next_action"}
    parsed_json = json.loads(ticket.to_json())
    assert parsed_json == dumped


def test_missing_hospital_and_equipment_normalized_to_none():
    for raw_missing in (None, "", "   ", "null", "None", "N/A", "unknown"):
        ticket = TriageTicket(
            equipment=raw_missing,
            urgency="medium",
            hospital=raw_missing,
            next_action="Request additional ticket details and inspect the device.",
        )
        assert ticket.equipment is None
        assert ticket.hospital is None


@pytest.mark.parametrize("urgency", ALLOWED_URGENCY_VALUES)
def test_all_allowed_urgency_levels_accepted(urgency: str):
    ticket = TriageTicket(
        equipment="ventilator",
        urgency=urgency,
        hospital="Mercy Heart Hospital",
        next_action="Inspect the unit according to urgency tier.",
    )
    assert ticket.urgency == urgency


def test_invalid_urgency_rejected():
    with pytest.raises(ValidationError):
        TriageTicket(
            equipment="MRI machine",
            urgency="super-urgent",
            hospital="City Care Hospital",
            next_action="Inspect immediately.",
        )


def test_extra_unexpected_fields_rejected():
    with pytest.raises(ValidationError):
        TriageTicket.model_validate(
            {
                "equipment": "CT scanner",
                "urgency": "high",
                "hospital": "Apollo Clinic",
                "next_action": "Escalate service inspection.",
                "explanation": "Should not be allowed.",
            }
        )


def test_short_or_missing_next_action_rejected():
    with pytest.raises(ValidationError):
        TriageTicket(
            equipment="X-ray machine",
            urgency="low",
            hospital=None,
            next_action="OK",
        )


def test_tool_definition_matches_schema():
    tool = build_triage_tool_definition()
    assert tool["name"] == "submit_triage_ticket"
    schema = tool["input_schema"]
    assert isinstance(schema, dict)
    assert schema["additionalProperties"] is False
    assert set(schema["properties"].keys()) == {"equipment", "urgency", "hospital", "next_action"}
