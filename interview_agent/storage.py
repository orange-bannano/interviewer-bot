"""Filesystem, logging, and resume parsing helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import PyPDF2

from .config import Settings


def save_json(path: Path, payload: Any) -> None:
    """Persist a JSON-serializable payload to disk."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def load_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON file if it exists."""

    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def transcript_path(settings: Settings, domain: str) -> Path:
    """Return the transcript artifact path for a domain run."""

    return settings.state_dir / f"{domain}_transcript.json"


def hr_report_path(settings: Settings, domain: str) -> Path:
    """Return the HR report artifact path for a domain run."""

    return settings.state_dir / f"{domain}_hr_report.json"


def feedback_path(settings: Settings, domain: str) -> Path:
    """Return the candidate feedback artifact path for a domain run."""

    return settings.state_dir / f"{domain}_candidate_feedback.json"


def report_pdf_path(settings: Settings, domain: str, label: str) -> Path:
    """Return the report attachment path for a named PDF artifact."""

    return settings.report_dir / f"{domain}_{label}.pdf"


def log_event(settings: Settings, stage: str, data: Any) -> None:
    """Append a structured workflow event to the local JSONL log."""

    path = settings.log_dir / "events.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"stage": stage, "data": data}, ensure_ascii=False) + "\n")


def extract_resume_from_pdf(file_path: str) -> str:
    """Extract text content from a candidate resume PDF."""

    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        return "[SYSTEM ERROR] Resume file not found."

    try:
        extracted_pages: list[str] = []
        with path.open("rb") as handle:
            reader = PyPDF2.PdfReader(handle)
            for page in reader.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    extracted_pages.append(page_text)
        extracted = "\n".join(extracted_pages).strip()
        return extracted if extracted else "[SYSTEM ERROR] No extractable text found in PDF."
    except Exception as exc:
        return f"[SYSTEM ERROR] Failed to parse PDF: {exc}"


def write_interview_state(
    settings: Settings,
    domain: str,
    benchmark: dict[str, Any],
    question_bank: dict[str, Any],
    transcript: Any,
) -> None:
    """Persist the full interview handoff payload shared by later stages."""

    save_json(
        transcript_path(settings, domain),
        {
            "domain": domain,
            "benchmark": benchmark,
            "question_bank": question_bank,
            "transcript": transcript,
        },
    )
