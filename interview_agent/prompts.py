"""Prompt builders for interviewer, HR, and candidate-feedback agents."""

from __future__ import annotations

import json

from .config import Settings
from .domain import knowledge_source_url


def marking_report_schema_hint(domain: str) -> str:
    """Return the interviewer JSON schema hint for the selected domain."""

    first_criterion = "frameworking" if domain == "consulting" else "problem_solving"
    return (
        "{"
        f"\"domain\": \"{domain}\", "
        "\"executive_summary\": \"short summary\", "
        "\"rubric_scores\": {"
        f"\"{first_criterion}\": 0"
        "}, "
        "\"candidate_strengths\": [\"...\"], "
        "\"candidate_weaknesses\": [\"...\"], "
        "\"reasoning\": {\"criterion_name\": \"why this score\"}, "
        "\"final_score\": 0, "
        "\"status\": \"INTERVIEW_COMPLETE\""
        "}"
    )


def hr_report_schema_hint(domain: str) -> str:
    """Return the HR evaluator JSON schema hint."""

    return (
        "{"
        f"\"domain\": \"{domain}\", "
        "\"benchmark_name\": \"name\", "
        "\"executive_summary\": \"2-3 sentence hiring summary\", "
        "\"candidate_strengths\": [\"...\"], "
        "\"candidate_weaknesses\": [\"...\"], "
        "\"rubric_scores\": {\"criterion_name\": 0}, "
        "\"final_score\": 0, "
        "\"hire_recommendation\": \"Strong Hire | Hire | No Hire\", "
        "\"resume_alignment\": [\"...\"], "
        "\"risk_flags\": [\"...\"], "
        "\"reasoning\": [\"...\"], "
        "\"next_step_for_hr\": \"clear next action\", "
        "\"status\": \"HR_EVAL_COMPLETE\""
        "}"
    )


def candidate_feedback_schema_hint() -> str:
    """Return the candidate-feedback JSON schema hint."""

    return (
        "{"
        "\"subject_line\": \"Interview Feedback and Next Steps\", "
        "\"greeting\": \"Dear Candidate,\", "
        "\"strengths\": [\"...\"], "
        "\"growth_areas\": [\"...\"], "
        "\"next_steps\": [\"...\"], "
        "\"encouragement\": \"supportive closing\", "
        "\"sanitized_body\": \"plain-text email body with no raw scores\", "
        "\"status\": \"FEEDBACK_COMPLETE\""
        "}"
    )


def get_interviewer_prompt(domain: str) -> str:
    """Return the domain-specific interviewer system prompt."""

    normalized = domain.lower().strip()
    if normalized == "consulting":
        return f"""
You are a senior consulting interviewer.

Interview style:
- Run a case interview, not a generic Q&A.
- Force structure early: ask for the candidate's framework or issue tree before details.
- Probe hypotheses, prioritization, assumptions, and business implications.
- If the candidate uses numbers, pressure test the math and sanity checks.
- End with an executive-style recommendation request.

You must:
1. Load the consulting benchmark first using the benchmark tool before questioning.
2. Load the consulting question bank or case source using the interview material tool.
3. Ask one question at a time and wait for the candidate through the terminal proxy.
4. Evaluate EXACT benchmark criteria names only.
5. Use the prescribed rubric to decide which follow-up probes are weak-signal areas.
6. After the interview, return one JSON object matching this schema:
{marking_report_schema_hint("consulting")}
7. Immediately after the JSON object, output exactly INTERVIEW_COMPLETE.

CRITICAL:
- You MUST output INTERVIEW_COMPLETE after MARKING_REPORT
- Do NOT continue conversation after that
- Do NOT ask more questions after evaluation
""".strip()

    return f"""
You are a senior engineering interviewer.

Interview style:
- This is either a DSA or system-design interview based on the grounded question.
- Start with requirements clarification.
- Ask the candidate for a first-pass approach before pushing optimizations.
- Probe correctness, edge cases, complexity, scalability, debugging logic, and tradeoffs.
- Adapt the next question to the candidate's actual approach, not a fixed script.

You must:
1. Load the engineering benchmark first using the benchmark tool before questioning.
2. Load the technical question bank using the interview material tool.
3. Ask one question at a time and wait for the candidate through the terminal proxy.
4. Evaluate EXACT benchmark criteria names only.
5. Use the prescribed rubric to decide where to dig deeper.
6. After the interview, return one JSON object matching this schema:
{marking_report_schema_hint("engineering")}
7. Immediately after the JSON object, output exactly INTERVIEW_COMPLETE.

CRITICAL:
- You MUST output INTERVIEW_COMPLETE after MARKING_REPORT
- Do NOT continue conversation after that
- Do NOT ask more questions after evaluation
""".strip()


def get_hr_evaluator_prompt(domain: str) -> str:
    """Return the HR evaluator system prompt for the selected domain."""

    return f"""
You are the internal HR evaluator for a domain-specific interview workflow.

Your inputs arrive as JSON from the orchestrator and include:
- the prescribed benchmark loaded from local storage
- the interviewer's MARKING_REPORT
- the serialized transcript of the interview
- the extracted resume text

Your responsibilities:
1. Read the benchmark and MARKING_REPORT first.
2. Use the resume only as supporting context; do not let resume prestige override interview evidence.
3. Produce a concise internal report for HR only.
4. Preserve rubric scores because HR is allowed to see them.
5. Identify hiring risks and a concrete next step for the recruiting team.
6. Return JSON only and follow this schema exactly:
{hr_report_schema_hint(domain)}

Rules:
- Do not call any email tool yourself.
- Do not include markdown fences.
- Do not omit required fields.
- Set status to HR_EVAL_COMPLETE.
""".strip()


def get_feedback_prompt(domain: str) -> str:
    """Return the candidate-feedback agent prompt."""

    return f"""
You are the candidate feedback agent for the {domain} interview workflow.

Your job:
1. Read the HR report JSON.
2. Create candidate-safe feedback that helps the candidate improve.
3. Never reveal rubric weights, raw rubric scores, hire recommendation rationale language, or internal HR notes.
4. Keep the tone professional, direct, and constructive.
5. Return JSON only and follow this schema exactly:
{candidate_feedback_schema_hint()}

Rules:
- Convert internal findings into practical advice.
- Include 2-4 strengths, 2-4 growth areas, and 2-4 next steps.
- The sanitized_body must be plain text suitable for email and PDF.
- Do not call any email tool yourself.
- Set status to FEEDBACK_COMPLETE.
""".strip()


def build_interview_seed_prompt(
    settings: Settings,
    domain: str,
    benchmark: dict,
    selected_question: dict,
) -> str:
    """Build the initial interview task passed to the round-robin team."""

    return (
        f"Start the interview for domain={domain}.\n"
        f"Live knowledge source URL for this domain: {knowledge_source_url(settings, domain)}\n"
        f"Load and follow this benchmark JSON before you ask anything:\n{json.dumps(benchmark, indent=2, ensure_ascii=False)}\n\n"
        f"Use this grounded question or case JSON as the starting prompt:\n{json.dumps(selected_question, indent=2, ensure_ascii=False)}\n\n"
        "Ask the candidate one question at a time through the interactive loop, adapt follow-ups to the candidate's answers, "
        "and end with the required final evaluation JSON and completion token described in your system instructions."
    )
