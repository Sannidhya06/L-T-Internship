"""Evaluate Ticket Triager prompt versions (v1 vs v2) on 20 synthetic complaints.

Computes field-level accuracy (equipment, urgency, hospital, next_action) and
exact-record accuracy, writing transparent results to:
- results/accuracy.csv
- results/evaluation_details.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Callable

import anthropic

from schemas import TriageTicket
from triager import TriageValidationError, format_api_error, load_environment, require_api_key, triage_complaint

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
COMPLAINTS_PATH = DATA_DIR / "complaints.csv"
GROUND_TRUTH_PATH = DATA_DIR / "ground_truth.csv"
ACCURACY_PATH = RESULTS_DIR / "accuracy.csv"
DETAILS_PATH = RESULTS_DIR / "evaluation_details.csv"

ACCURACY_COLUMNS = [
    "prompt_version",
    "total_samples",
    "equipment_accuracy",
    "urgency_accuracy",
    "hospital_accuracy",
    "next_action_accuracy",
    "exact_record_accuracy",
]

DETAILS_COLUMNS = [
    "prompt_version",
    "sample_id",
    "expected_equipment",
    "predicted_equipment",
    "equipment_match",
    "expected_urgency",
    "predicted_urgency",
    "urgency_match",
    "expected_hospital",
    "predicted_hospital",
    "hospital_match",
    "expected_next_action",
    "predicted_next_action",
    "next_action_match",
    "exact_match",
    "error",
]

STOPWORDS = {
    "a", "an", "the", "to", "for", "of", "in", "on", "at", "and", "or", "is", "are",
    "be", "with", "from", "by", "this", "that", "it", "as", "next", "before", "during",
}

FABRICATED_ID_PATTERN = re.compile(r"\b(?:TKT|INC|REQ|SR|WO)-\d{3,}\b|#\d{4,}", re.IGNORECASE)

URGENCY_ACTION_HINTS: dict[str, set[str]] = {
    "critical": {"immediate", "immediately", "urgent", "urgently", "escalate", "emergency", "remove", "unplug", "isolate", "quarantine", "backup", "dispatch", "service"},
    "high": {"prioritize", "priority", "escalate", "inspect", "repair", "calibration", "pause", "isolate", "service", "restore", "replace"},
    "medium": {"schedule", "inspect", "troubleshoot", "troubleshooting", "identify", "clarify", "monitor", "replace", "repair", "tighten", "collect"},
    "low": {"log", "schedule", "routine", "maintenance", "preventive", "review", "check"},
}


def normalize_text(value: str | None) -> str | None:
    """Normalize optional string fields for fair comparison."""
    if value is None:
        return None
    cleaned = re.sub(r"[^a-z0-9\s#]", " ", value.strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or cleaned in {"null", "none", "n a", "unknown"}:
        return None
    # Remove leading articles for equipment/hospital comparison
    cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned)
    return cleaned


def _stem_word(word: str) -> str:
    for suffix in ("ing", "tion", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def score_next_action(expected: str, predicted: str, expected_urgency: str) -> bool:
    """Score next_action deterministically.

    A predicted action passes when:
    1. It is concise and non-empty (at least 3 words).
    2. It does not invent ticket/incident IDs absent from the expected action.
    3. It either shares >= 2 meaningful content stems with the expected action, OR
       shares >= 1 content stem AND uses an urgency-appropriate action verb.
    """
    pred_clean = predicted.strip()
    if len(pred_clean.split()) < 3:
        return False
    if FABRICATED_ID_PATTERN.search(pred_clean) and not FABRICATED_ID_PATTERN.search(expected):
        return False

    exp_tokens = {
        _stem_word(w)
        for w in re.findall(r"[a-z0-9]+", expected.lower())
        if w not in STOPWORDS and len(w) > 2
    }
    pred_words_raw = set(re.findall(r"[a-z0-9]+", pred_clean.lower()))
    pred_tokens = {_stem_word(w) for w in pred_words_raw if w not in STOPWORDS and len(w) > 2}

    overlap = len(exp_tokens & pred_tokens)
    has_urgency_verb = bool(pred_words_raw & URGENCY_ACTION_HINTS.get(expected_urgency, set()))
    return overlap >= 2 or (overlap >= 1 and has_urgency_verb)


def load_dataset(
    complaints_path: Path = COMPLAINTS_PATH,
    ground_truth_path: Path = GROUND_TRUTH_PATH,
) -> list[dict[str, str | None]]:
    """Join complaints.csv and ground_truth.csv by sample_id."""
    with complaints_path.open("r", encoding="utf-8", newline="") as fh:
        complaints = {row["sample_id"]: row["complaint"] for row in csv.DictReader(fh)}

    dataset: list[dict[str, str | None]] = []
    with ground_truth_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            sid = row["sample_id"]
            if sid not in complaints:
                raise ValueError(f"Missing complaint text for sample_id {sid!r}.")
            dataset.append(
                {
                    "sample_id": sid,
                    "complaint": complaints[sid],
                    "equipment": row["equipment"] or None,
                    "urgency": row["urgency"],
                    "hospital": row["hospital"] or None,
                    "next_action": row["next_action"],
                }
            )
    return dataset


def _write_csv_replacing_version(path: Path, columns: list[str], prompt_version: str, new_rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kept_rows: list[dict[str, object]] = []
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("prompt_version") != prompt_version:
                    kept_rows.append(row)

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(kept_rows)
        writer.writerows(new_rows)


def evaluate_prompt_version(
    prompt_version: str,
    *,
    dataset: list[dict[str, str | None]] | None = None,
    predict_fn: Callable[[str, str], TriageTicket] | None = None,
    accuracy_path: Path = ACCURACY_PATH,
    details_path: Path = DETAILS_PATH,
    client: anthropic.Anthropic | None = None,
) -> dict[str, object]:
    """Run one prompt version across the evaluation dataset and persist CSV results."""
    rows = dataset if dataset is not None else load_dataset()
    total = len(rows)
    if total == 0:
        raise ValueError("Evaluation dataset is empty.")

    if predict_fn is None:
        def _default_predict(complaint_text: str, version: str) -> TriageTicket:
            return triage_complaint(complaint_text, prompt_version=version, client=client)
        predict_fn = _default_predict

    detail_rows: list[dict[str, object]] = []
    eq_hits = urg_hits = hosp_hits = act_hits = exact_hits = 0

    for item in rows:
        sid = str(item["sample_id"])
        exp_eq = item["equipment"]
        exp_urg = str(item["urgency"]).strip().lower()
        exp_hosp = item["hospital"]
        exp_act = str(item["next_action"])

        pred_eq = pred_urg = pred_hosp = pred_act = ""
        err_msg = ""
        eq_ok = urg_ok = hosp_ok = act_ok = False

        try:
            ticket = predict_fn(str(item["complaint"]), prompt_version)
            pred_eq = ticket.equipment or ""
            pred_urg = ticket.urgency
            pred_hosp = ticket.hospital or ""
            pred_act = ticket.next_action

            eq_ok = normalize_text(exp_eq) == normalize_text(ticket.equipment)
            urg_ok = exp_urg == ticket.urgency
            hosp_ok = normalize_text(exp_hosp) == normalize_text(ticket.hospital)
            act_ok = score_next_action(exp_act, ticket.next_action, exp_urg)
        except (ValueError, TriageValidationError, anthropic.APIError) as exc:
            err_msg = format_api_error(exc)

        exact_ok = eq_ok and urg_ok and hosp_ok and act_ok
        eq_hits += int(eq_ok)
        urg_hits += int(urg_ok)
        hosp_hits += int(hosp_ok)
        act_hits += int(act_ok)
        exact_hits += int(exact_ok)

        detail_rows.append(
            {
                "prompt_version": prompt_version,
                "sample_id": sid,
                "expected_equipment": exp_eq or "",
                "predicted_equipment": pred_eq,
                "equipment_match": eq_ok,
                "expected_urgency": exp_urg,
                "predicted_urgency": pred_urg,
                "urgency_match": urg_ok,
                "expected_hospital": exp_hosp or "",
                "predicted_hospital": pred_hosp,
                "hospital_match": hosp_ok,
                "expected_next_action": exp_act,
                "predicted_next_action": pred_act,
                "next_action_match": act_ok,
                "exact_match": exact_ok,
                "error": err_msg,
            }
        )

    summary = {
        "prompt_version": prompt_version,
        "total_samples": total,
        "equipment_accuracy": round(eq_hits / total * 100, 2),
        "urgency_accuracy": round(urg_hits / total * 100, 2),
        "hospital_accuracy": round(hosp_hits / total * 100, 2),
        "next_action_accuracy": round(act_hits / total * 100, 2),
        "exact_record_accuracy": round(exact_hits / total * 100, 2),
    }

    _write_csv_replacing_version(accuracy_path, ACCURACY_COLUMNS, prompt_version, [summary])
    _write_csv_replacing_version(details_path, DETAILS_COLUMNS, prompt_version, detail_rows)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Ticket Triager prompts on 20 samples.")
    parser.add_argument("--version", choices=["v1", "v2", "both"], default="both")
    args = parser.parse_args(argv)

    load_environment()
    try:
        api_key = require_api_key()
        client = anthropic.Anthropic(api_key=api_key)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    versions = ["v1", "v2"] if args.version == "both" else [args.version]
    for ver in versions:
        summary = evaluate_prompt_version(ver, client=client)
        print(
            f"[{ver}] Samples={summary['total_samples']} | "
            f"Equipment={summary['equipment_accuracy']:.2f}% | "
            f"Urgency={summary['urgency_accuracy']:.2f}% | "
            f"Hospital={summary['hospital_accuracy']:.2f}% | "
            f"NextAction={summary['next_action_accuracy']:.2f}% | "
            f"Exact={summary['exact_record_accuracy']:.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
