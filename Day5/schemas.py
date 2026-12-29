"""Pydantic schema and validation rules for the Day 5 Ticket Triager."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

UrgencyLevel = Literal["low", "medium", "high", "critical"]

URGENCY_DEFINITIONS: dict[str, str] = {
    "critical": (
        "Complete failure of life-support, emergency, or core diagnostic equipment, "
        "active patient safety hazard, or urgent clinical services fully halted."
    ),
    "high": (
        "Severe degradation or major malfunction significantly delaying care, "
        "affecting multiple patients, or leaving critical workflow with limited backup."
    ),
    "medium": (
        "Partial or intermittent malfunction that disrupts normal operations "
        "but has a workaround and poses no immediate patient safety risk."
    ),
    "low": (
        "Minor cosmetic issue, routine preventive maintenance request, "
        "accessory wear, or non-urgent inquiry with no clinical impact."
    ),
}

ALLOWED_URGENCY_VALUES = ("low", "medium", "high", "critical")


class TriageTicket(BaseModel):
    """Structured output schema for triaging hospital equipment complaints."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    equipment: str | None = Field(
        default=None,
        description="Equipment name or category mentioned in the complaint, or null if not identifiable.",
    )
    urgency: UrgencyLevel = Field(
        description="Severity classification: one of 'low', 'medium', 'high', or 'critical'.",
    )
    hospital: str | None = Field(
        default=None,
        description="Explicit hospital name mentioned in the complaint, or null if absent.",
    )
    next_action: str = Field(
        min_length=5,
        max_length=240,
        description="Short, practical next step without inventing ticket IDs, names, or external facts.",
    )

    @field_validator("equipment", "hospital", mode="before")
    @classmethod
    def normalize_optional_text(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, str):
            return value
        cleaned = value.strip()
        if not cleaned or cleaned.lower() in {"null", "none", "n/a", "unknown"}:
            return None
        return cleaned

    @field_validator("urgency", mode="before")
    @classmethod
    def normalize_urgency(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    def to_output_dict(self) -> dict[str, str | None]:
        """Return only the four required structured fields using Pydantic v2 model_dump()."""
        return self.model_dump(mode="json")

    def to_json(self, indent: int = 2) -> str:
        """Serialize validated output to formatted JSON."""
        return self.model_dump_json(indent=indent)


def build_triage_tool_definition() -> dict[str, object]:
    """Return an Anthropic tool definition matching the TriageTicket schema."""
    schema = TriageTicket.model_json_schema()
    schema["additionalProperties"] = False
    return {
        "name": "submit_triage_ticket",
        "description": (
            "Submit the structured triage record extracted from a hospital equipment complaint. "
            "Include only the required fields: equipment, urgency, hospital, and next_action."
        ),
        "input_schema": schema,
    }
