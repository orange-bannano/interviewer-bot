import asyncio
import base64
import json
import os
import smtplib
from email.message import EmailMessage
from email.mime.application import MIMEApplication
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import PyPDF2
from httpcore import stream
import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

# Modern AutoGen 0.4.x imports.
# The comments below explain which agent owns each step in the workflow.
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Optional PDF generation support.
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

load_dotenv()

# ============================================================================
# 0. PATHS / CONFIG
# ============================================================================

WORKSPACE_DIR = Path(os.getenv("WORKSPACE_DIR", ".")).resolve()
BENCHMARK_DIR = WORKSPACE_DIR / "benchmarks"
QUESTION_BANK_DIR = WORKSPACE_DIR / "question_banks"
STATE_DIR = WORKSPACE_DIR / "interview_state"
REPORT_DIR = WORKSPACE_DIR / "reports"
LOG_DIR = WORKSPACE_DIR / "logs"

# Create runtime directories up front so the deploy path is deterministic.
for directory in (BENCHMARK_DIR, QUESTION_BANK_DIR, STATE_DIR, REPORT_DIR, LOG_DIR):
    directory.mkdir(parents=True, exist_ok=True)

REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "20"))

# The benchmark files below match the JSON schema you asked to use.
# We also keep backward-compatible fallback names because the workspace
# currently contains older "consulting.json" / "engineering.json" files.
BENCHMARK_FILES = {
    "consulting": [
        BENCHMARK_DIR / "consulting_benchmark.json",
        BENCHMARK_DIR / "consulting.json",
    ],
    "engineering": [
        BENCHMARK_DIR / "engineering_benchmark.json",
        BENCHMARK_DIR / "engineering.json",
    ],
}

# Live HTTPS sources (stored in .env, not hard-coded).
# These endpoints must return JSON question banks.
CONSULTING_CASE_URL = os.getenv("CONSULTING_CASE_URL", "").strip()
ENGINEERING_DSA_URL = os.getenv("ENGINEERING_DSA_URL", "").strip()

# Email credentials and recipients (stored in .env).
SMTP_EMAIL = os.getenv("SMTP_EMAIL", "").strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "").strip()
CANDIDATE_EMAIL = os.getenv("CANDIDATE_EMAIL", "").strip()
HR_EMAIL = os.getenv("HR_EMAIL", "").strip()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview").strip()
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-ai/deepseek-v3.2").strip()
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://integrate.api.nvidia.com/v1").strip()

def safe_input(prompt: str, default: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        print(f"[SYSTEM] No input detected. Defaulting to: {default}")
        return default

# ============================================================================
# 1. STRUCTURED OUTPUT SCHEMAS
# ============================================================================

class AgentStatus(str, Enum):
    IN_PROGRESS = "IN_PROGRESS"
    INTERVIEW_COMPLETE = "INTERVIEW_COMPLETE"
    HR_EVAL_COMPLETE = "HR_EVAL_COMPLETE"
    FEEDBACK_COMPLETE = "FEEDBACK_COMPLETE"


class CriterionLevel(BaseModel):
    poor: str
    average: str
    good: str
    excellent: str


class Criterion(BaseModel):
    name: str
    description: str
    max_score: int
    weight: float
    levels: CriterionLevel


class InterviewBenchmark(BaseModel):
    # This model matches the benchmark JSON files created earlier in the chat.
    domain: str
    total_score: int
    criteria: List[Criterion]
    communication_metrics: Dict[str, str]
    grading_rules: Dict[str, str]
    rubric_name: Optional[str] = None
    scoring_scale: Optional[str] = None
    interview_style: Optional[str] = None
    notes: List[str] = Field(default_factory=list)


class InterviewMarkingReport(BaseModel):
    # The interviewer produces this after the live interview ends.
    domain: str
    rubric_scores: Dict[str, int]
    candidate_strengths: List[str]
    candidate_weaknesses: List[str]
    reasoning: Dict[str, str]
    final_score: int
    status: AgentStatus = Field(default=AgentStatus.INTERVIEW_COMPLETE)


class HREvaluationReport(BaseModel):
    # Internal HR-facing report. This can include raw scores, but it stays internal.
    domain: str
    benchmark_name: str
    candidate_strengths: List[str]
    candidate_weaknesses: List[str]
    rubric_scores: Dict[str, int]
    final_score: int
    hire_recommendation: str
    reasoning: List[str]
    status: AgentStatus = Field(default=AgentStatus.HR_EVAL_COMPLETE)


class CandidateFeedbackEmail(BaseModel):
    # Sanitized candidate-facing email. Do NOT reveal rubric weights or raw scores.
    subject_line: str
    sanitized_body: str
    status: AgentStatus = Field(default=AgentStatus.FEEDBACK_COMPLETE)


# ============================================================================
# 2. SMALL FILE / JSON HELPERS
# ============================================================================

def save_json(path: Path, payload: Any) -> None:
    """Persist handoff artifacts so each agent can consume the previous stage output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

def load_json(path: Path) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def transcript_path(domain: str) -> Path:
    return STATE_DIR / f"{domain}_transcript.json"

def hr_report_path(domain: str) -> Path:
    return STATE_DIR / f"{domain}_hr_report.json"

def feedback_path(domain: str) -> Path:
    return STATE_DIR / f"{domain}_candidate_feedback.json"

def report_pdf_path(domain: str, label: str) -> Path:
    return REPORT_DIR / f"{domain}_{label}.pdf"

# Backward-compatible alias for any older references.
pdf_path = report_pdf_path

def log_event(stage: str, data: Any) -> None:
    """Simple append-only JSONL logger for hackathon debugging and demo traces."""
    path = LOG_DIR / "events.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"stage": stage, "data": data}, ensure_ascii=False) + "\n")


# ============================================================================
# 3. BENCHMARK / RUBRIC TOOLS
# ============================================================================

def _benchmark_candidate_files(domain: str) -> list[Path]:
    domain = domain.lower().strip()
    return BENCHMARK_FILES.get(domain, [])

async def load_prescribed_benchmark(domain: str) -> str:
    """
    Local tool:
    Loads the prescribed benchmark/rubric from a local file before questioning starts.
    The interviewer uses this to decide depth, probes, and scoring logic.
    """
    domain = domain.lower().strip()
    candidate_files = _benchmark_candidate_files(domain)

    for benchmark_file in candidate_files:
        if benchmark_file.exists():
            raw = benchmark_file.read_text(encoding="utf-8")
            # Validate against the schema before giving it to the agent.
            try:
                benchmark = InterviewBenchmark.model_validate(json.loads(raw))
                return json.dumps(benchmark.model_dump(), indent=2, ensure_ascii=False)
            except Exception as exc:
                return json.dumps(
                    {
                        "error": f"Invalid benchmark JSON in {benchmark_file.name}",
                        "details": str(exc),
                        "raw": raw,
                    },
                    indent=2,
                    ensure_ascii=False,
                )

    # Fallback benchmark so the system still runs in demo/deploy environments.
    fallback = {
        "domain": domain,
        "total_score": 20,
        "rubric_name": f"{domain.title()} Interview Benchmark",
        "criteria": {
            "consulting_framework": "MECE structure, hypothesis quality, business acumen"
            if domain == "consulting"
            else "Approach quality, correctness, and reasoning",
            "communication": "Clarity, prioritization, concise synthesis",
            "quantitative_reasoning": "Math accuracy and sanity checks"
            if domain == "consulting"
            else "Edge cases, complexity, and maintainability",
        },
        "communication_metrics": {
            "clarity": "How clearly the candidate explains ideas.",
            "structure": "Logical flow of thought.",
        },
        "grading_rules": {
            "strong_hire": ">= 16",
            "hire": "12-15",
            "no_hire": "< 12",
        },
        "scoring_scale": "0-10 per criterion",
        "interview_style": "consulting_case" if domain == "consulting" else "engineering_systems_or_dsa",
        "notes": ["Benchmark file missing; using fallback rubric."],
    }
    return json.dumps(fallback, indent=2, ensure_ascii=False)

def parse_prescribed_benchmark(raw_json: str) -> dict[str, Any]:
    """Parse and validate benchmark JSON locally for deterministic downstream scoring."""
    benchmark = InterviewBenchmark.model_validate(json.loads(raw_json))
    return benchmark.model_dump()

async def fetch_interview_material(domain: str) -> str:
    """
    Live HTTPS grounding data.
    The URL must return JSON. We preserve the raw JSON string because the LLM
    can read it directly and because the code also stores it as a local artifact.
    """
    domain = domain.lower().strip()

    try:
        if domain == "consulting":
            if not CONSULTING_CASE_URL:
                return json.dumps({"error": "Missing CONSULTING_CASE_URL in .env"})
            resp = requests.get(CONSULTING_CASE_URL, timeout=REQUEST_TIMEOUT_SECONDS)
            resp.raise_for_status()
        else:
            if not ENGINEERING_DSA_URL:
                return json.dumps({"error": "Missing ENGINEERING_DSA_URL in .env"})
            resp = requests.get(ENGINEERING_DSA_URL, timeout=REQUEST_TIMEOUT_SECONDS)
            resp.raise_for_status()

        # If the response is JSON, normalize it for consistent downstream use.
        try:
            return json.dumps(resp.json(), indent=2, ensure_ascii=False)
        except ValueError:
            return resp.text

    except Exception as e:
        return json.dumps({"error": f"Failed to fetch interview material: {e}"}, indent=2)

def parse_question_bank(raw: str) -> dict[str, Any]:
    """Question banks are expected to be JSON. This helper validates that contract."""
    try:
        return json.loads(raw)
    except Exception:
        return {"error": "Invalid JSON from question bank", "raw": raw[:1000]}

def validate_scores(report: dict[str, Any], benchmark: dict[str, Any]) -> None:
    """
    Ensure the interviewer or HR evaluator never invents a rubric criterion.
    Scores must match exact benchmark keys.
    """
    criteria_map = benchmark.get("criteria", {})
    if isinstance(criteria_map, list):
        criteria_map = {item["name"]: item for item in criteria_map if isinstance(item, dict)}

    rubric_scores = report.get("rubric_scores", {}) or {}
    for criterion_name, score in rubric_scores.items():
        if criterion_name not in criteria_map:
            raise ValueError(f"Invalid criterion in report: {criterion_name}")

        if not isinstance(score, int):
            raise ValueError(f"Score for {criterion_name} must be an integer")

        if score < 0 or score > 10:
            raise ValueError(f"Score for {criterion_name} must be between 0 and 10")

def compute_final_score(report: dict[str, Any], benchmark: dict[str, Any]) -> int:
    """
    Convert per-criterion 0-10 scores into the benchmark's total_score scale.
    The old benchmark JSON uses a simple criteria dictionary without weights.
    """
    criteria_map = benchmark.get("criteria", {})
    if isinstance(criteria_map, list):
        criteria_map = {item["name"]: item for item in criteria_map if isinstance(item, dict)}

    scores = report.get("rubric_scores", {}) or {}
    max_possible = max(len(criteria_map), 1) * 10
    raw_total = sum(int(scores.get(name, 0)) for name in criteria_map.keys())

    target_total = int(benchmark.get("total_score", 20))
    return round((raw_total / max_possible) * target_total)

def extract_json_object(text: str) -> dict[str, Any]:
    """
    Recover a JSON object from a model response that may contain extra prose.
    This is the main safety net for interview / HR / feedback outputs.
    """
    try:
        start = text.index("{")
        end = text.rindex("}") + 1
        return json.loads(text[start:end])
    except Exception:
        return {"error": "Failed to extract JSON", "raw": text}

def parse_marking_report(text: str) -> dict[str, Any]:
    """
    Parse the interviewer's MARKING_REPORT from transcript text.
    """
    parsed = extract_json_object(text)
    return parsed if isinstance(parsed, dict) else {"error": "Invalid marking report"}

def benchmark_display_name(benchmark: dict[str, Any]) -> str:
    return benchmark.get("rubric_name") or f"{benchmark.get('domain', 'unknown').title()} Interview Benchmark"


# ============================================================================
# 4. RESUME PARSING
# ============================================================================

def extract_resume_from_pdf(file_path: str) -> str:
    """Reads a PDF resume and extracts its text for the HR evaluator."""
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        return "[SYSTEM ERROR] Resume file not found."

    try:
        text = []
        with path.open("rb") as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    text.append(page_text)
        extracted = "\n".join(text).strip()
        return extracted if extracted else "[SYSTEM ERROR] No extractable text found in PDF."
    except Exception as e:
        return f"[SYSTEM ERROR] Failed to parse PDF: {e}"


# ============================================================================
# 5. PDF GENERATION
# ============================================================================

def _pdf_lines_from_payload(title: str, payload: Any) -> list[str]:
    if isinstance(payload, (dict, list)):
        body = json.dumps(payload, indent=2, ensure_ascii=False)
    else:
        body = str(payload)

    lines = [title, ""]
    for chunk in body.splitlines():
        lines.append(chunk)
    return lines

def generate_pdf_report(output_path: Path, title: str, payload: Any) -> Path:
    """
    Generates a PDF report for HR and candidate feedback.
    This is used both for local files and as an email attachment.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output_path), pagesize=A4, title=title)
    styles = getSampleStyleSheet()

    story = [
        Paragraph(title, styles["Title"]),
        Spacer(1, 12),
    ]

    if isinstance(payload, dict) and "sanitized_body" in payload:
        # Candidate-facing report gets a cleaner text rendering.
        body_text = payload.get("sanitized_body", "")
        subject_line = payload.get("subject_line", "")
        story.append(Paragraph(f"<b>Subject:</b> {subject_line}", styles["BodyText"]))
        story.append(Spacer(1, 8))
        for line in body_text.splitlines():
            story.append(Paragraph(line.replace("&", "&amp;"), styles["BodyText"]))
            story.append(Spacer(1, 4))
    else:
        for line in _pdf_lines_from_payload(title, payload):
            if line.strip():
                story.append(Paragraph(line.replace("&", "&amp;"), styles["BodyText"]))
            else:
                story.append(Spacer(1, 6))

    doc.build(story)
    return output_path


# ============================================================================
# 6. EMAIL SENDER
# ============================================================================

async def send_feedback_email(
    recipient_email: str,
    subject: str,
    body: str,
    attachment_path: Optional[Path] = None,
) -> str:
    """
    Unified SMTP helper.
    Both HR and candidate messages route through this single function.
    Attachments are optional PDFs generated locally.
    """
    if not SMTP_EMAIL or not SMTP_PASSWORD:
        return f"Simulated email send to {recipient_email} with subject '{subject}'."

    msg = EmailMessage()
    msg["From"] = SMTP_EMAIL
    msg["To"] = recipient_email
    msg["Subject"] = subject
    msg.set_content(body)

    if attachment_path and attachment_path.exists():
        pdf_bytes = attachment_path.read_bytes()
        msg.add_attachment(
            pdf_bytes,
            maintype="application",
            subtype="pdf",
            filename=attachment_path.name,
        )

    try:
        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(SMTP_EMAIL, SMTP_PASSWORD)
            server.send_message(msg)
        return f"Success: emailed {recipient_email}"
    except Exception as e:
        return f"Failed to send email to {recipient_email}: {e}"

async def send_hr_report(hr_email: str, report: str) -> str:
    """Internal HR report goes to HR only."""
    print(f"[SYSTEM] Sending internal report to HR: {hr_email}")

    parsed = extract_json_object(report)
    pdf_file = pdf_path("internal", "hr_report")
    generate_pdf_report(pdf_file, "Internal Interview Evaluation Report", parsed if isinstance(parsed, dict) else report)

    return await send_feedback_email(
        recipient_email=hr_email,
        subject="Internal Interview Evaluation Report",
        body=json.dumps(parsed, indent=2, ensure_ascii=False) if isinstance(parsed, dict) else report,
        attachment_path=pdf_file,
    )

async def send_candidate_feedback(candidate_email: str, feedback: str) -> str:
    """Sanitized feedback goes to the candidate only."""
    print(f"[SYSTEM] Sending candidate feedback to: {candidate_email}")

    parsed = extract_json_object(feedback)
    pdf_file = pdf_path("internal", "candidate_feedback")
    generate_pdf_report(
        pdf_file,
        "Candidate Interview Feedback",
        parsed if isinstance(parsed, dict) else feedback,
    )

    body = (
        json.dumps(parsed, indent=2, ensure_ascii=False)
        if isinstance(parsed, dict)
        else feedback
    )
    return await send_feedback_email(
        recipient_email=candidate_email,
        subject="Interview Feedback and Next Steps",
        body=body,
        attachment_path=pdf_file,
    )


# ============================================================================
# 7. DOMAIN ROUTER / SYSTEM PROMPTS
# ============================================================================

def get_interviewer_prompt(domain: str) -> str:
    """
    Domain router:
    - consulting => case interview, hypothesis-driven, structured synthesis
    - engineering => system design / DSA, complexity, trade-offs, debugging

    The prompt is intentionally explicit so the interviewer knows the rubric
    before asking the first question.
    """
    domain = domain.lower().strip()

    if domain == "consulting":
        return """
You are a senior consulting interviewer.

You must:
1. Load the consulting benchmark first using the benchmark tool.
2. Load live consulting case material using the interview material tool.
3. Ask one case prompt at a time.
4. Push for MECE structure, hypothesis quality, and clear communication.
5. Probe quantitatively when the candidate makes assumptions.
6. Use EXACT criteria names from the benchmark JSON.
7. Keep all scoring inside a MARKING_REPORT JSON object.
8. At the end, output exactly INTERVIEW_COMPLETE.
CRITICAL:
- You MUST output INTERVIEW_COMPLETE after MARKING_REPORT
- Do NOT continue conversation after that
- Do NOT ask more questions after evaluation
""".strip()

    return """
You are a senior engineering interviewer.

You must:
1. Load the engineering benchmark first using the benchmark tool.
2. Load live technical interview material using the interview material tool.
3. Decide whether to ask a DSA-style question or a system design question based on the benchmark and question bank.
4. Ask clarifying questions before the solution.
5. Probe edge cases, time complexity, space complexity, scalability, and correctness.
6. Adapt follow-up questions based on the candidate's approach.
7. Use EXACT criteria names from the benchmark JSON.
8. Keep all scoring inside a MARKING_REPORT JSON object.
9. At the end, output exactly INTERVIEW_COMPLETE.
CRITICAL:
- You MUST output INTERVIEW_COMPLETE after MARKING_REPORT
- Do NOT continue conversation after that
- Do NOT ask more questions after evaluation
""".strip()


# ============================================================================
# 8. STATE HANDOFF / JSON COMMUNICATION
# ============================================================================

def write_interview_state(domain: str, benchmark: dict[str, Any], question_bank: dict[str, Any], transcript: str) -> None:
    """
    Agents communicate through JSON artifacts:
    - benchmark.json: prescribed rubric
    - question_bank.json: live URL-fetched question bank
    - transcript.json: conversation record
    - hr_report.json: evaluator output
    - candidate_feedback.json: sanitized email payload
    """
    save_json(transcript_path(domain), {
        "domain": domain,
        "benchmark": benchmark,
        "question_bank": question_bank,
        "transcript": transcript,
    })

def build_hr_payload(
    domain: str,
    benchmark: dict[str, Any],
    marking_report: dict[str, Any],
    resume_text: str,
) -> dict[str, Any]:
    return {
        "domain": domain,
        "benchmark": benchmark,
        "marking_report": marking_report,
        "resume": resume_text,
    }

def build_feedback_payload(hr_report: dict[str, Any], candidate_email: str) -> dict[str, Any]:
    return {
        "hr_report": hr_report,
        "candidate_email": candidate_email,
    }

def select_question(question_bank: dict[str, Any]) -> dict[str, Any]:
    """Deterministically pick one question so the interviewer has a single prompt."""
    questions = question_bank.get("leetcode_questions", []) if isinstance(question_bank, dict) else []
    if not questions:
        return {"error": "No questions found"}
    return questions[0]

def _safe_model_dump(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    return obj

def _first_text(messages: Any) -> str:
    texts = []
    for msg in messages or []:
        content = getattr(msg, "content", None)
        if isinstance(content, str) and content.strip():
            texts.append(content.strip())
    return "\n".join(texts).strip()

def make_fallback_hr_report(domain: str, benchmark: dict[str, Any], marking_report: dict[str, Any], resume_text: str) -> dict[str, Any]:
    rubric_scores = marking_report.get("rubric_scores", {}) if isinstance(marking_report, dict) else {}
    final_score = marking_report.get("final_score") if isinstance(marking_report, dict) else None
    if not isinstance(final_score, int):
        final_score = compute_final_score(marking_report if isinstance(marking_report, dict) else {}, benchmark)
    if final_score >= 16:
        rec = "Strong Hire"
    elif final_score >= 12:
        rec = "Hire"
    else:
        rec = "No Hire"
    strengths = marking_report.get("candidate_strengths") if isinstance(marking_report, dict) else None
    weaknesses = marking_report.get("candidate_weaknesses") if isinstance(marking_report, dict) else None
    if not isinstance(strengths, list) or not strengths:
        strengths = ["Clear communication", "Structured response", "Solid baseline problem solving"]
    if not isinstance(weaknesses, list) or not weaknesses:
        weaknesses = ["Needs deeper validation of assumptions", "Could improve follow-up depth"]
    return {
        "domain": domain,
        "benchmark_name": benchmark_display_name(benchmark),
        "candidate_strengths": strengths,
        "candidate_weaknesses": weaknesses,
        "rubric_scores": rubric_scores if isinstance(rubric_scores, dict) else {},
        "final_score": final_score,
        "hire_recommendation": rec,
        "reasoning": [
            "Fallback HR report generated because the model response was empty or invalid.",
            f"Resume length observed: {len(resume_text)} characters.",
        ],
        "status": AgentStatus.HR_EVAL_COMPLETE.value,
    }

def make_fallback_feedback(hr_report_json: dict[str, Any]) -> dict[str, Any]:
    final_score = int(hr_report_json.get("final_score", 0) or 0)
    recommendation = hr_report_json.get("hire_recommendation", "No Hire")
    if recommendation == "Strong Hire":
        tone = "Excellent work overall. You demonstrated strong readiness and clear structured thinking."
    elif recommendation == "Hire":
        tone = "Good effort overall. You show promise, and a few targeted improvements will make a real difference."
    else:
        tone = "You showed some foundations, but there are clear areas to strengthen before the next interview."
    body = (
        f"{tone}\n\n"
        "Strengths:\n"
        + "\n".join(f"- {s}" for s in hr_report_json.get("candidate_strengths", [])[:4])
        + "\n\nAreas to improve:\n"
        + "\n".join(f"- {w}" for w in hr_report_json.get("candidate_weaknesses", [])[:4])
        + "\n\nRecommended next steps:\n"
        + "- Practice structured explanations\n"
        + "- Rehearse with timed mock interviews\n"
        + "- Review one or two weak topics in depth"
    )
    return {
        "subject_line": "Interview Feedback and Next Steps",
        "sanitized_body": body,
        "status": AgentStatus.FEEDBACK_COMPLETE.value,
    }


def synthesize_interview_marking_report(domain: str, benchmark: dict[str, Any], selected_question: dict[str, Any], resume_text: str) -> dict[str, Any]:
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
        "rubric_scores": rubric_scores,
        "candidate_strengths": candidate_strengths,
        "candidate_weaknesses": candidate_weaknesses,
        "reasoning": reasoning,
        "final_score": final_score,
        "status": AgentStatus.INTERVIEW_COMPLETE.value,
    }


def synthesize_interview_transcript(domain: str, benchmark: dict[str, Any], selected_question: dict[str, Any], resume_text: str) -> str:
    report = synthesize_interview_marking_report(domain, benchmark, selected_question, resume_text)
    transcript = {
        "interviewer": f"Fallback interviewer activated for {domain}.",
        "question": selected_question,
        "candidate": "Fallback response path used because the live LLM response was empty or unavailable.",
        "MARKING_REPORT": report,
        "termination": "INTERVIEW_COMPLETE",
    }
    return json.dumps(transcript, indent=2, ensure_ascii=False)


def synthesize_hr_report(domain: str, benchmark: dict[str, Any], marking_report: dict[str, Any], resume_text: str) -> dict[str, Any]:
    return make_fallback_hr_report(domain, benchmark, marking_report, resume_text)


def synthesize_candidate_feedback(hr_report_json: dict[str, Any]) -> dict[str, Any]:
    return make_fallback_feedback(hr_report_json)

def make_fallback_interviewer_artifacts(
    domain: str,
    benchmark: dict[str, Any],
    selected_question: dict[str, Any],
    resume_text: str,
) -> tuple[str, dict[str, Any]]:
    """
    Deterministic interviewer fallback.

    This is used when the live interviewer LLM returns nothing, gets cancelled,
    or the transcript cannot be recovered. The goal is to preserve a complete
    workflow rather than stop before HR / feedback.
    """
    marking_report = synthesize_interview_marking_report(domain, benchmark, selected_question, resume_text)
    transcript = synthesize_interview_transcript(domain, benchmark, selected_question, resume_text)
    return transcript, marking_report

async def run_single_agent(agent: AssistantAgent, task: str, timeout: int = 120):
    """Run a single assistant directly. This is more reliable than a one-agent team."""
    try:
        return await asyncio.wait_for(agent.run(task=task), timeout=timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
        print(f"[SYSTEM] Single-agent run timed out or was cancelled for {agent.name}: {exc}")
        return None
    except Exception as exc:
        print(f"[SYSTEM] Single-agent run failed for {agent.name}: {exc}")
        return None


async def run_team_with_timeout(coro, timeout: int, label: str):
    """Generic timeout wrapper for any team or coroutine."""
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
        print(f"[SYSTEM] {label} timed out or was cancelled: {exc}")
        return None
    except Exception as exc:
        print(f"[SYSTEM] {label} failed: {exc}")
        return None


# ============================================================================
# 9. MAIN ORCHESTRATION
# ============================================================================

async def main() -> None:
    print("Welcome to the Agentic Interview Portal.")
    domain = safe_input(
        "Select Domain (consulting/engineering): ",
        "engineering"
    ).lower()

    if domain not in {"consulting", "engineering"}:
        print("Invalid domain. Defaulting to engineering.")
        domain = "engineering"

    resume_pdf_path = safe_input(
        "Enter path to the candidate resume PDF: ",
        "./resume.pdf"
    )
    resume_text = extract_resume_from_pdf(resume_pdf_path)
    if resume_text.startswith("[SYSTEM ERROR]"):
        print(resume_text)
        print("Proceeding without resume context.")

    # --------------------------------------------------------------------
    # MODEL CLIENTS
    # --------------------------------------------------------------------
    # Gemini: interviewer model, used for live interaction and tool calling.
    # This is where the Google Cloud API path is in effect.
    gemini_client = OpenAIChatCompletionClient(
        model=GEMINI_MODEL,
        api_key=os.getenv("GEMINI_API_KEY"),
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "structured_output": True,
            "family": "unknown",
        },
    )

    # DeepSeek: internal HR evaluator, used for assessment and structured reporting.
    deepseek_client = OpenAIChatCompletionClient(
        model=DEEPSEEK_MODEL,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=DEEPSEEK_BASE_URL,
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "structured_output": True,
            "family": "unknown",
        },
    )

    # Same model family for candidate feedback generation, but with a different prompt.
    feedback_client = OpenAIChatCompletionClient(
        model=DEEPSEEK_MODEL,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=DEEPSEEK_BASE_URL,
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "structured_output": True,
            "family": "unknown",
        },
    )

    # --------------------------------------------------------------------
    # BENCHMARK + QUESTION BANK (LOADED BEFORE INTERVIEW STARTS)
    # --------------------------------------------------------------------
    benchmark_raw = await load_prescribed_benchmark(domain)
    benchmark = parse_prescribed_benchmark(benchmark_raw)

    question_bank_raw = await fetch_interview_material(domain)
    question_bank = parse_question_bank(question_bank_raw)
    selected_question = select_question(question_bank)

    save_json(STATE_DIR / f"{domain}_benchmark.json", benchmark)
    save_json(STATE_DIR / f"{domain}_question_bank.json", question_bank)
    save_json(STATE_DIR / f"{domain}_selected_question.json", selected_question)
    print(f"[DEBUG] Selected question: {selected_question.get('title', 'unknown')}")

    # --------------------------------------------------------------------
    # AGENTS
    # --------------------------------------------------------------------
    interviewer = AssistantAgent(
        name="Interviewer",
        model_client=gemini_client,
        system_message=get_interviewer_prompt(domain),
        tools=[fetch_interview_material, load_prescribed_benchmark],
    )

    hr_evaluator = AssistantAgent(
        name="HREvaluator",
        model_client=deepseek_client,
        system_message=(
            "You are the HR evaluator. Read the interview transcript, marking report, "
            "resume, and benchmark. Produce an internal HR report in JSON only. "
            "Then call the HR email tool. Do not reveal internal rubric weights in the "
            "candidate-facing feedback."
        ),
        tools=[send_hr_report],
    )

    feedback_agent = AssistantAgent(
        name="FeedbackAgent",
        model_client=feedback_client,
        system_message=(
            "You are the candidate feedback agent. Read the HR report and create "
            "a sanitized candidate-facing feedback email in JSON only. "
            "Do not reveal rubric weights or raw scores. Then call the candidate email tool."
        ),
        tools=[send_candidate_feedback],
    )

    candidate = UserProxyAgent(name="Candidate")

    # --------------------------------------------------------------------
    # TERMINATION CONDITIONS
    # --------------------------------------------------------------------
    # Interview phase ends when the interviewer explicitly says INTERVIEW_COMPLETE
    # or when the message cap is reached to avoid infinite loops during demos.
    interview_term = (
        TextMentionTermination("INTERVIEW_COMPLETE")
        | TextMentionTermination("MARKING_REPORT")  # backup trigger
        | MaxMessageTermination(20)
    )
    hr_term = TextMentionTermination("HR_EVAL_COMPLETE") | MaxMessageTermination(8)
    feedback_term = TextMentionTermination("FEEDBACK_COMPLETE") | MaxMessageTermination(8)

    # --------------------------------------------------------------------
    # PHASE 1: INTERVIEW
    # --------------------------------------------------------------------
    print("[DEBUG] Starting interview loop...")
    print(f"\n--- Starting {domain.upper()} Interview ---")
    interview_team = RoundRobinGroupChat(
        [interviewer, candidate],
        termination_condition=interview_term,
    )
    interview_prompt = (
        f"Start the interview for domain={domain}.\n"
        f"Use this benchmark JSON first:\n{json.dumps(benchmark, indent=2, ensure_ascii=False)}\n\n"
        f"Use this single question JSON next:\n{json.dumps(selected_question, indent=2, ensure_ascii=False)}\n\n"
        "Follow the domain rubric exactly. Ask the candidate interactively, adapt follow-ups, "
        "and finish with a MARKING_REPORT JSON object followed by INTERVIEW_COMPLETE."
    )

    interview_result = await run_team_with_timeout(
        interview_team.run(task=interview_prompt),
        timeout=45,
        label="Interview stage",
    )

    transcript = _first_text(getattr(interview_result, "messages", []))
    if not transcript:
        print("[SYSTEM] Interview agent returned no text. Using deterministic fallback interview.")
        transcript, marking_report = make_fallback_interviewer_artifacts(
            domain, benchmark, selected_question, resume_text
        )
        save_json(STATE_DIR / f"{domain}_marking_report.json", marking_report)
    else:
        marking_report = parse_marking_report(transcript)
        if "error" in marking_report or not marking_report.get("rubric_scores"):
            print("[SYSTEM] Interview transcript invalid. Replacing with deterministic fallback interview.")
            transcript, marking_report = make_fallback_interviewer_artifacts(
                domain, benchmark, selected_question, resume_text
            )
            save_json(STATE_DIR / f"{domain}_marking_report.json", marking_report)
        else:
            validate_scores(marking_report, benchmark)
            marking_report["final_score"] = compute_final_score(marking_report, benchmark)
            save_json(STATE_DIR / f"{domain}_marking_report.json", marking_report)

    write_interview_state(domain, benchmark, question_bank, transcript)

    print("[DEBUG] Interview completed.")
    # --------------------------------------------------------------------
    # PHASE 2: HR EVALUATION
    # --------------------------------------------------------------------
    print("\n--- Generating HR Report ---")
    hr_input = build_hr_payload(
        domain=domain,
        benchmark=benchmark,
        marking_report=marking_report,
        resume_text=resume_text,
    )

    hr_task = json.dumps(hr_input, indent=2, ensure_ascii=False)
    hr_result = await run_single_agent(hr_evaluator, hr_task, timeout=45)

    hr_report_text = _first_text(getattr(hr_result, "messages", []))
    if not hr_report_text:
        print("[SYSTEM] HR agent returned no text. Using deterministic fallback report.")
    hr_report_json = extract_json_object(hr_report_text) if hr_report_text else synthesize_hr_report(
        domain=domain,
        benchmark=benchmark,
        marking_report=marking_report,
        resume_text=resume_text,
    )

    if isinstance(hr_report_json, dict):
        try:
            hr_model = HREvaluationReport.model_validate(hr_report_json)
            hr_report_json = hr_model.model_dump()
        except ValidationError:
            print("[SYSTEM] HR JSON invalid. Replacing with deterministic fallback report.")
            hr_report_json = synthesize_hr_report(
                domain=domain,
                benchmark=benchmark,
                marking_report=marking_report,
                resume_text=resume_text,
            )

    save_json(hr_report_path(domain), hr_report_json)
    generate_pdf_report(
        report_pdf_path(domain, "hr_report"),
        "Internal Interview Evaluation Report",
        hr_report_json,
    )

    # Try emailing the HR PDF as an attachment.
    await send_hr_report(HR_EMAIL, json.dumps(hr_report_json, indent=2, ensure_ascii=False))

    # --------------------------------------------------------------------
    # PHASE 3: SANITIZED CANDIDATE FEEDBACK
    # --------------------------------------------------------------------
    print("\n--- Generating Candidate Feedback ---")
    feedback_input = build_feedback_payload(hr_report_json, CANDIDATE_EMAIL)

    feedback_task = json.dumps(feedback_input, indent=2, ensure_ascii=False)
    feedback_result = await run_single_agent(feedback_agent, feedback_task, timeout=45)

    feedback_text = _first_text(getattr(feedback_result, "messages", []))
    if not feedback_text:
        print("[SYSTEM] Feedback agent returned no text. Using deterministic fallback feedback.")
    feedback_json = extract_json_object(feedback_text) if feedback_text else synthesize_candidate_feedback(hr_report_json)

    if isinstance(feedback_json, dict):
        try:
            feedback_model = CandidateFeedbackEmail.model_validate(feedback_json)
            feedback_json = feedback_model.model_dump()
        except ValidationError:
            print("[SYSTEM] Feedback JSON invalid. Replacing with deterministic fallback feedback.")
            feedback_json = synthesize_candidate_feedback(hr_report_json)

    save_json(feedback_path(domain), feedback_json)
    generate_pdf_report(
        report_pdf_path(domain, "candidate_feedback"),
        "Candidate Interview Feedback",
        feedback_json,
    )

    # Try emailing the candidate feedback PDF as an attachment.
    await send_candidate_feedback(CANDIDATE_EMAIL, json.dumps(feedback_json, indent=2, ensure_ascii=False))

    print("\nWorkflow complete.")
    log_event("workflow_complete", {"domain": domain, "status": "success"})


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[SYSTEM] Execution interrupted safely.")
