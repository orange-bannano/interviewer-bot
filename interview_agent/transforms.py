"""Message parsing, fallback synthesis, and normalization helpers."""

from __future__ import annotations

import json
from enum import Enum
from typing import Any

from .domain import benchmark_display_name, compute_final_score, fallback_question
from .models import AgentStatus


def extract_json_object(text: str) -> dict[str, Any]:
    """Recover a JSON object from a model response that may contain extra prose."""

    try:
        start = text.index("{")
        end = text.rindex("}") + 1
        return json.loads(text[start:end])
    except Exception:
        return {"error": "Failed to extract JSON", "raw": text}


def parse_marking_report(text: str) -> dict[str, Any]:
    """Parse the interviewer JSON payload, unwrapping `MARKING_REPORT` if present."""

    parsed = extract_json_object(text)
    if isinstance(parsed, dict) and isinstance(parsed.get("MARKING_REPORT"), dict):
        return parsed["MARKING_REPORT"]
    return parsed if isinstance(parsed, dict) else {"error": "Invalid marking report"}


def safe_model_dump(obj: Any) -> Any:
    """Convert nested model objects and enums into JSON-safe values."""

    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, list):
        return [safe_model_dump(item) for item in obj]
    if isinstance(obj, tuple):
        return [safe_model_dump(item) for item in obj]
    if isinstance(obj, dict):
        return {str(key): safe_model_dump(value) for key, value in obj.items()}
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    if isinstance(obj, Enum):
        return obj.value
    if hasattr(obj, "__dict__"):
        return {
            str(key): safe_model_dump(value)
            for key, value in vars(obj).items()
            if not key.startswith("_")
        }
    return str(obj)


def content_to_text(content: Any) -> list[str]:
    """Flatten nested content objects into a list of text snippets."""

    if isinstance(content, str):
        return [content.strip()] if content.strip() else []
    if isinstance(content, dict):
        texts = []
        for key in ("text", "content", "message"):
            texts.extend(content_to_text(content.get(key)))
        return texts
    if isinstance(content, list):
        texts = []
        for item in content:
            texts.extend(content_to_text(item))
        return texts
    return []


def message_source(message: Any) -> str:
    """Return the source field for AutoGen message/event objects."""

    source = getattr(message, "source", None)
    if isinstance(source, str):
        return source
    if isinstance(message, dict) and isinstance(message.get("source"), str):
        return message["source"]
    return ""


def message_content(message: Any) -> Any:
    """Return the content payload for AutoGen message/event objects."""

    if hasattr(message, "content"):
        return getattr(message, "content")
    if isinstance(message, dict):
        return message.get("content")
    return None


def message_type_name(message: Any) -> str:
    """Return a stable type name for AutoGen messages and events."""

    message_type = getattr(message, "type", None)
    if isinstance(message_type, str) and message_type:
        return message_type
    if isinstance(message, dict) and isinstance(message.get("type"), str):
        return message["type"]
    return message.__class__.__name__


def serialize_messages(messages: Any) -> list[dict[str, Any]]:
    """Serialize AutoGen message objects into JSON-safe transcript artifacts."""

    serialized = []
    for msg in messages or []:
        serialized.append(
            {
                "source": message_source(msg),
                "type": message_type_name(msg),
                "content": safe_model_dump(message_content(msg)),
            }
        )
    return serialized


def latest_text(messages: Any, source: str | None = None) -> str:
    """Return the most recent text message optionally filtered by source."""

    for msg in reversed(list(messages or [])):
        if source and message_source(msg) != source:
            continue
        texts = content_to_text(message_content(msg))
        if texts:
            return "\n".join(texts).strip()
    return ""


def latest_json_object_from_messages(messages: Any, source: str | None = None) -> dict[str, Any]:
    """Return the most recent parseable JSON object from message history."""

    for msg in reversed(list(messages or [])):
        if source and message_source(msg) != source:
            continue
        text = "\n".join(content_to_text(message_content(msg))).strip()
        if not text:
            continue
        parsed = extract_json_object(text)
        if isinstance(parsed, dict) and "error" not in parsed:
            return parsed
    return {"error": "No valid JSON object found in messages."}


def first_text(messages: Any) -> str:
    """Concatenate all text payloads from a message list into a transcript string."""

    texts = []
    for msg in messages or []:
        texts.extend(content_to_text(message_content(msg)))
    return "\n".join(texts).strip()


def build_candidate_feedback_body(payload: dict[str, Any]) -> str:
    """Render the candidate feedback payload into a readable plain-text email body."""

    greeting = payload.get("greeting", "Hello,")
    strengths = [str(item) for item in payload.get("strengths", []) if str(item).strip()]
    growth_areas = [str(item) for item in payload.get("growth_areas", []) if str(item).strip()]
    next_steps = [str(item) for item in payload.get("next_steps", []) if str(item).strip()]
    encouragement = payload.get("encouragement", "").strip()

    blocks = [greeting, ""]
    if encouragement:
        blocks.extend([encouragement, ""])

    blocks.append("What went well")
    blocks.extend(f"- {item}" for item in strengths or ["None noted"])
    blocks.append("")
    blocks.append("Areas to improve")
    blocks.extend(f"- {item}" for item in growth_areas or ["None noted"])
    blocks.append("")
    blocks.append("Recommended next steps")
    blocks.extend(f"- {item}" for item in next_steps or ["None noted"])
    return "\n".join(blocks).strip()


def synthesize_interview_marking_report(
    domain: str,
    benchmark: dict[str, Any],
    selected_question: dict[str, Any],
    resume_text: str,
) -> dict[str, Any]:
    """Build a deterministic interviewer report when the LLM stage fails."""

    rubric_scores: dict[str, int] = {}
    reasoning: dict[str, str] = {}
    candidate_strengths = [
        "Answered the prompt with a structured baseline approach.",
        "Communicated the problem clearly enough to proceed.",
    ]
    candidate_weaknesses = [
        "Needs deeper probing and stronger tradeoff reasoning.",
        "Should validate edge cases more explicitly.",
    ]

    criteria = benchmark.get("criteria", [])
    if isinstance(criteria, list):
        for item in criteria:
            if not isinstance(item, dict):
                continue
            name = item.get("name", "criterion")
            max_score = int(item.get("max_score", 10) or 10)
            score = 7 if domain == "consulting" else 6
            if name.lower() in {"complexity", "systems_thinking"} and len(resume_text) < 500:
                score = 5
            if str(selected_question.get("difficulty", "")).lower() == "hard":
                score = max(4, score - 1)
            rubric_scores[name] = min(max_score, score)
            reasoning[name] = f"Fallback synthesis for criterion '{name}' based on the selected question and resume context."

    final_score = compute_final_score({"rubric_scores": rubric_scores}, benchmark)
    return {
        "domain": domain,
        "executive_summary": (
            f"The candidate showed a workable initial approach in the {domain} interview, "
            "with clear room for deeper probing."
        ),
        "rubric_scores": rubric_scores,
        "candidate_strengths": candidate_strengths,
        "candidate_weaknesses": candidate_weaknesses,
        "reasoning": reasoning,
        "final_score": final_score,
        "status": AgentStatus.INTERVIEW_COMPLETE.value,
    }


def synthesize_interview_transcript(
    domain: str,
    benchmark: dict[str, Any],
    selected_question: dict[str, Any],
    resume_text: str,
) -> str:
    """Build a fallback transcript artifact when no usable live transcript exists."""

    report = synthesize_interview_marking_report(domain, benchmark, selected_question, resume_text)
    transcript = {
        "interviewer": f"Fallback interviewer activated for {domain}.",
        "question": selected_question,
        "candidate": "Fallback response path used because the live LLM response was empty or unavailable.",
        "MARKING_REPORT": report,
        "termination": "INTERVIEW_COMPLETE",
    }
    return json.dumps(transcript, indent=2, ensure_ascii=False)


def make_fallback_interviewer_artifacts(
    domain: str,
    benchmark: dict[str, Any],
    selected_question: dict[str, Any],
    resume_text: str,
) -> tuple[str, dict[str, Any]]:
    """Return deterministic transcript and marking artifacts for phase one fallback."""

    marking_report = synthesize_interview_marking_report(domain, benchmark, selected_question, resume_text)
    transcript = synthesize_interview_transcript(domain, benchmark, selected_question, resume_text)
    return transcript, marking_report


def make_fallback_hr_report(
    domain: str,
    benchmark: dict[str, Any],
    marking_report: dict[str, Any],
    resume_text: str,
) -> dict[str, Any]:
    """Build a deterministic HR report when the evaluator model fails."""

    rubric_scores = marking_report.get("rubric_scores", {}) if isinstance(marking_report, dict) else {}
    final_score = marking_report.get("final_score") if isinstance(marking_report, dict) else None
    if not isinstance(final_score, int):
        final_score = compute_final_score(marking_report if isinstance(marking_report, dict) else {}, benchmark)

    if final_score >= 16:
        recommendation = "Strong Hire"
    elif final_score >= 12:
        recommendation = "Hire"
    else:
        recommendation = "No Hire"

    strengths = marking_report.get("candidate_strengths") if isinstance(marking_report, dict) else None
    weaknesses = marking_report.get("candidate_weaknesses") if isinstance(marking_report, dict) else None
    if not isinstance(strengths, list) or not strengths:
        strengths = ["Clear communication", "Structured response", "Solid baseline problem solving"]
    if not isinstance(weaknesses, list) or not weaknesses:
        weaknesses = ["Needs deeper validation of assumptions", "Could improve follow-up depth"]

    resume_alignment = (
        ["Resume context was available and considered against the interview evidence."]
        if resume_text and not resume_text.startswith("[SYSTEM ERROR]")
        else ["Resume context was unavailable, so the decision leaned more heavily on interview evidence."]
    )
    risk_flags = (
        ["No major risk flags beyond normal follow-up validation."]
        if recommendation in {"Strong Hire", "Hire"}
        else ["Interview signals were below the threshold for a hire recommendation."]
    )
    return {
        "domain": domain,
        "benchmark_name": benchmark_display_name(benchmark),
        "executive_summary": (
            f"The candidate showed {recommendation.lower()} level performance in the {domain} interview, "
            f"finishing with a score of {final_score}."
        ),
        "candidate_strengths": strengths,
        "candidate_weaknesses": weaknesses,
        "rubric_scores": rubric_scores if isinstance(rubric_scores, dict) else {},
        "final_score": final_score,
        "hire_recommendation": recommendation,
        "resume_alignment": resume_alignment,
        "risk_flags": risk_flags,
        "reasoning": [
            "Fallback HR report generated because the model response was empty or invalid.",
            f"Resume length observed: {len(resume_text)} characters.",
        ],
        "next_step_for_hr": (
            "Advance to the next interview round."
            if recommendation in {"Strong Hire", "Hire"}
            else "Share constructive rejection feedback and archive the profile."
        ),
        "status": AgentStatus.HR_EVAL_COMPLETE.value,
    }


def make_fallback_feedback(hr_report_json: dict[str, Any]) -> dict[str, Any]:
    """Build deterministic candidate-safe feedback from the HR report."""

    recommendation = hr_report_json.get("hire_recommendation", "No Hire")
    if recommendation == "Strong Hire":
        tone = "Excellent work overall. You demonstrated strong readiness and clear structured thinking."
    elif recommendation == "Hire":
        tone = "Good effort overall. You show promise, and a few targeted improvements will make a real difference."
    else:
        tone = "You showed some foundations, but there are clear areas to strengthen before the next interview."

    feedback = {
        "subject_line": "Interview Feedback and Next Steps",
        "greeting": "Hello,",
        "strengths": hr_report_json.get("candidate_strengths", [])[:4],
        "growth_areas": hr_report_json.get("candidate_weaknesses", [])[:4],
        "next_steps": [
            "Practice structured explanations under time pressure.",
            "Rehearse with a mock interview focused on your weaker areas.",
            "Review one or two topics in depth and explain them back out loud.",
        ],
        "encouragement": tone,
        "status": AgentStatus.FEEDBACK_COMPLETE.value,
    }
    feedback["sanitized_body"] = build_candidate_feedback_body(feedback)
    return feedback


def normalize_marking_report(report: dict[str, Any], domain: str, benchmark: dict[str, Any]) -> dict[str, Any]:
    """Fill missing interviewer fields so the saved marking report is complete."""

    fallback = synthesize_interview_marking_report(domain, benchmark, fallback_question(domain), "")
    normalized = dict(fallback)
    if isinstance(report, dict):
        normalized.update({key: value for key, value in report.items() if value not in (None, "")})

    if not isinstance(normalized.get("candidate_strengths"), list):
        normalized["candidate_strengths"] = fallback["candidate_strengths"]
    if not isinstance(normalized.get("candidate_weaknesses"), list):
        normalized["candidate_weaknesses"] = fallback["candidate_weaknesses"]
    if not isinstance(normalized.get("reasoning"), dict):
        normalized["reasoning"] = fallback["reasoning"]
    if not isinstance(normalized.get("rubric_scores"), dict):
        normalized["rubric_scores"] = fallback["rubric_scores"]
    if not isinstance(normalized.get("final_score"), int):
        normalized["final_score"] = compute_final_score(normalized, benchmark)
    if not isinstance(normalized.get("executive_summary"), str) or not normalized["executive_summary"].strip():
        normalized["executive_summary"] = (
            f"{domain.title()} interview completed with a final score of {normalized.get('final_score', fallback['final_score'])}."
        )
    normalized["status"] = AgentStatus.INTERVIEW_COMPLETE.value
    return normalized


def normalize_hr_report(
    hr_report_json: dict[str, Any],
    domain: str,
    benchmark: dict[str, Any],
    marking_report: dict[str, Any],
    resume_text: str,
) -> dict[str, Any]:
    """Fill missing HR report fields so downstream delivery stays consistent."""

    fallback = make_fallback_hr_report(domain, benchmark, marking_report, resume_text)
    normalized = dict(fallback)
    if isinstance(hr_report_json, dict):
        normalized.update({key: value for key, value in hr_report_json.items() if value not in (None, "")})

    for key in ("candidate_strengths", "candidate_weaknesses", "resume_alignment", "risk_flags", "reasoning"):
        if not isinstance(normalized.get(key), list):
            normalized[key] = fallback[key]
    if not isinstance(normalized.get("rubric_scores"), dict):
        normalized["rubric_scores"] = fallback["rubric_scores"]
    if not isinstance(normalized.get("final_score"), int):
        normalized["final_score"] = fallback["final_score"]
    if not isinstance(normalized.get("benchmark_name"), str) or not normalized["benchmark_name"].strip():
        normalized["benchmark_name"] = fallback["benchmark_name"]
    if not isinstance(normalized.get("hire_recommendation"), str) or not normalized["hire_recommendation"].strip():
        normalized["hire_recommendation"] = fallback["hire_recommendation"]
    if not isinstance(normalized.get("executive_summary"), str) or not normalized["executive_summary"].strip():
        normalized["executive_summary"] = fallback["executive_summary"]
    if not isinstance(normalized.get("next_step_for_hr"), str) or not normalized["next_step_for_hr"].strip():
        normalized["next_step_for_hr"] = fallback["next_step_for_hr"]
    normalized["status"] = AgentStatus.HR_EVAL_COMPLETE.value
    return normalized


def normalize_candidate_feedback(feedback_json: dict[str, Any], hr_report_json: dict[str, Any]) -> dict[str, Any]:
    """Fill missing candidate-feedback fields and rebuild the plain-text email body."""

    fallback = make_fallback_feedback(hr_report_json)
    normalized = dict(fallback)
    if isinstance(feedback_json, dict):
        normalized.update({key: value for key, value in feedback_json.items() if value not in (None, "")})

    for key in ("strengths", "growth_areas", "next_steps"):
        if not isinstance(normalized.get(key), list):
            normalized[key] = fallback[key]
    if not isinstance(normalized.get("subject_line"), str) or not normalized["subject_line"].strip():
        normalized["subject_line"] = fallback["subject_line"]
    if not isinstance(normalized.get("greeting"), str) or not normalized["greeting"].strip():
        normalized["greeting"] = fallback["greeting"]
    if not isinstance(normalized.get("encouragement"), str) or not normalized["encouragement"].strip():
        normalized["encouragement"] = fallback["encouragement"]
    normalized["sanitized_body"] = (
        normalized.get("sanitized_body")
        if isinstance(normalized.get("sanitized_body"), str) and normalized["sanitized_body"].strip()
        else build_candidate_feedback_body(normalized)
    )
    normalized["status"] = AgentStatus.FEEDBACK_COMPLETE.value
    return normalized
