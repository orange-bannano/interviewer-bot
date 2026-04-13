"""PDF formatting and SMTP delivery helpers."""

from __future__ import annotations

import json
import mimetypes
import smtplib
from email.message import EmailMessage
from html import escape
from pathlib import Path
from typing import Any

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from .config import Settings
from .models import AgentStatus
from .storage import report_pdf_path
from .transforms import build_candidate_feedback_body, extract_json_object


def section_lines(title: str, items: list[str]) -> list[str]:
    """Render a titled bullet-list section into plain text lines."""

    lines = [title]
    if not items:
        lines.append("- None noted")
        return lines
    lines.extend(f"- {item}" for item in items if str(item).strip())
    return lines


def structured_report_lines(title: str, payload: Any) -> list[str]:
    """Render known report payloads into readable line-based sections."""

    if isinstance(payload, dict) and payload.get("status") == AgentStatus.HR_EVAL_COMPLETE.value:
        lines = [
            title,
            "",
            f"Domain: {payload.get('domain', 'unknown')}",
            f"Benchmark: {payload.get('benchmark_name', 'unknown')}",
            f"Final score: {payload.get('final_score', 'n/a')}",
            f"Hire recommendation: {payload.get('hire_recommendation', 'n/a')}",
            "",
            "Executive summary",
            str(payload.get("executive_summary", "")),
            "",
        ]
        lines.extend(section_lines("Candidate strengths", payload.get("candidate_strengths", [])))
        lines.append("")
        lines.extend(section_lines("Candidate weaknesses", payload.get("candidate_weaknesses", [])))
        lines.append("")
        lines.append("Rubric scores")
        rubric_scores = payload.get("rubric_scores", {}) if isinstance(payload.get("rubric_scores"), dict) else {}
        if rubric_scores:
            lines.extend(f"- {name}: {score}" for name, score in rubric_scores.items())
        else:
            lines.append("- No rubric scores available")
        lines.append("")
        lines.extend(section_lines("Resume alignment", payload.get("resume_alignment", [])))
        lines.append("")
        lines.extend(section_lines("Risk flags", payload.get("risk_flags", [])))
        lines.append("")
        lines.extend(section_lines("Reasoning", payload.get("reasoning", [])))
        lines.append("")
        lines.append(f"Next HR action: {payload.get('next_step_for_hr', 'Review with hiring team')}")
        return lines

    if isinstance(payload, dict) and payload.get("status") == AgentStatus.FEEDBACK_COMPLETE.value:
        normalized = dict(payload)
        normalized["sanitized_body"] = payload.get("sanitized_body") or build_candidate_feedback_body(normalized)
        lines = [
            title,
            "",
            f"Subject: {normalized.get('subject_line', 'Interview Feedback and Next Steps')}",
            "",
        ]
        lines.extend(normalized["sanitized_body"].splitlines())
        return lines

    if isinstance(payload, dict) and payload.get("status") == AgentStatus.INTERVIEW_COMPLETE.value:
        lines = [
            title,
            "",
            f"Domain: {payload.get('domain', 'unknown')}",
            f"Final score: {payload.get('final_score', 'n/a')}",
            "",
            f"Summary: {payload.get('executive_summary', '')}",
            "",
        ]
        lines.extend(section_lines("Candidate strengths", payload.get("candidate_strengths", [])))
        lines.append("")
        lines.extend(section_lines("Candidate weaknesses", payload.get("candidate_weaknesses", [])))
        lines.append("")
        lines.append("Criterion reasoning")
        reasoning = payload.get("reasoning", {}) if isinstance(payload.get("reasoning"), dict) else {}
        if reasoning:
            lines.extend(f"- {name}: {text}" for name, text in reasoning.items())
        else:
            lines.append("- No reasoning available")
        return lines

    if isinstance(payload, (dict, list)):
        body = json.dumps(payload, indent=2, ensure_ascii=False)
    else:
        body = str(payload)
    return [title, "", *body.splitlines()]


def generate_pdf_report(output_path: Path, title: str, payload: Any) -> Path:
    """Generate a readable PDF report, or a `.txt` fallback if PDF fails."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered_lines = structured_report_lines(title, payload)
    try:
        doc = SimpleDocTemplate(str(output_path), pagesize=A4, title=title)
        styles = getSampleStyleSheet()
        story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]

        if isinstance(payload, dict) and payload.get("status") == AgentStatus.FEEDBACK_COMPLETE.value:
            body_text = payload.get("sanitized_body", "")
            subject_line = payload.get("subject_line", "")
            story.append(Paragraph(f"<b>Subject:</b> {escape(subject_line)}", styles["BodyText"]))
            story.append(Spacer(1, 8))
            for line in body_text.splitlines():
                story.append(Paragraph(escape(line), styles["BodyText"]))
                story.append(Spacer(1, 4))
        else:
            for line in rendered_lines:
                if line.strip():
                    story.append(Paragraph(escape(line), styles["BodyText"]))
                else:
                    story.append(Spacer(1, 6))

        doc.build(story)
        return output_path
    except Exception:
        fallback_path = output_path.with_suffix(".txt")
        fallback_path.write_text("\n".join(rendered_lines), encoding="utf-8")
        return fallback_path


async def send_feedback_email(
    settings: Settings,
    recipient_email: str,
    subject: str,
    body: str,
    attachment_path: Path | None = None,
) -> str:
    """Send an email with an optional attachment through the configured SMTP server."""

    if not settings.smtp_email or not settings.smtp_password:
        return f"Simulated email send to {recipient_email} with subject '{subject}'."

    message = EmailMessage()
    message["From"] = settings.smtp_email
    message["To"] = recipient_email
    message["Subject"] = subject
    message.set_content(body)

    if attachment_path and attachment_path.exists():
        attachment_bytes = attachment_path.read_bytes()
        mime_type, _ = mimetypes.guess_type(attachment_path.name)
        maintype, subtype = mime_type.split("/", 1) if mime_type else ("application", "octet-stream")
        message.add_attachment(
            attachment_bytes,
            maintype=maintype,
            subtype=subtype,
            filename=attachment_path.name,
        )

    try:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port) as server:
            server.starttls()
            server.login(settings.smtp_email, settings.smtp_password)
            server.send_message(message)
        return f"Success: emailed {recipient_email}"
    except Exception as exc:
        return f"Failed to send email to {recipient_email}: {exc}"


async def send_hr_report(settings: Settings, hr_email: str, report: str) -> str:
    """Generate and deliver the internal HR report attachment."""

    parsed = extract_json_object(report)
    pdf_file = report_pdf_path(settings, "internal", "hr_report")
    attachment_path = generate_pdf_report(
        pdf_file,
        "Internal Interview Evaluation Report",
        parsed if isinstance(parsed, dict) else report,
    )
    body = "\n".join(structured_report_lines("Internal Interview Evaluation Report", parsed)) if isinstance(parsed, dict) else report
    return await send_feedback_email(
        settings=settings,
        recipient_email=hr_email,
        subject="Internal Interview Evaluation Report",
        body=body,
        attachment_path=attachment_path,
    )


async def send_candidate_feedback(settings: Settings, candidate_email: str, feedback: str) -> str:
    """Generate and deliver the candidate-safe feedback attachment."""

    parsed = extract_json_object(feedback)
    pdf_file = report_pdf_path(settings, "internal", "candidate_feedback")
    attachment_path = generate_pdf_report(
        pdf_file,
        "Candidate Interview Feedback",
        parsed if isinstance(parsed, dict) else feedback,
    )
    body = parsed.get("sanitized_body", build_candidate_feedback_body(parsed)) if isinstance(parsed, dict) else feedback
    subject = parsed.get("subject_line", "Interview Feedback and Next Steps") if isinstance(parsed, dict) else "Interview Feedback and Next Steps"
    return await send_feedback_email(
        settings=settings,
        recipient_email=candidate_email,
        subject=subject,
        body=body,
        attachment_path=attachment_path,
    )
