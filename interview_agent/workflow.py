"""Main orchestration flow for the domain-specific interview agent."""

from __future__ import annotations

import asyncio
import json
from functools import partial
from typing import Any

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient
from pydantic import ValidationError

from .cli import DemoInputManager, candidate_input, normalize_domain, parse_cli_args, safe_input
from .config import load_settings
from .domain import (
    build_feedback_payload,
    build_hr_payload,
    compute_final_score,
    fetch_interview_material,
    load_prescribed_benchmark,
    parse_prescribed_benchmark,
    parse_question_bank,
    select_question,
    validate_scores,
)
from .models import CandidateFeedbackEmail, HREvaluationReport
from .prompts import build_interview_seed_prompt, get_feedback_prompt, get_hr_evaluator_prompt, get_interviewer_prompt
from .reports import generate_pdf_report, send_candidate_feedback, send_hr_report
from .runtime import run_single_agent, run_team_in_console
from .storage import (
    extract_resume_from_pdf,
    feedback_path,
    hr_report_path,
    log_event,
    report_pdf_path,
    save_json,
    write_interview_state,
)
from .transforms import (
    extract_json_object,
    first_text,
    latest_json_object_from_messages,
    latest_text,
    make_fallback_interviewer_artifacts,
    make_fallback_feedback,
    make_fallback_hr_report,
    normalize_candidate_feedback,
    normalize_hr_report,
    normalize_marking_report,
    parse_marking_report,
    serialize_messages,
)


def build_model_clients(settings: Any) -> tuple[OpenAIChatCompletionClient, OpenAIChatCompletionClient, OpenAIChatCompletionClient]:
    """Create the Gemini and DeepSeek-backed model clients used by the workflow."""

    gemini_client = OpenAIChatCompletionClient(
        model=settings.gemini_model,
        api_key=settings.gemini_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "structured_output": True,
            "family": "unknown",
        },
    )
    deepseek_client = OpenAIChatCompletionClient(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "structured_output": True,
            "family": "unknown",
        },
    )
    feedback_client = OpenAIChatCompletionClient(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "structured_output": True,
            "family": "unknown",
        },
    )
    return gemini_client, deepseek_client, feedback_client


async def main() -> None:
    """Run the full interview, evaluation, and delivery workflow."""

    settings = load_settings()
    print("Welcome to the Agentic Interview Portal.")
    args = parse_cli_args()

    domain = normalize_domain(args.domain or safe_input("Select Domain (consulting/engineering): ", "engineering"))
    if domain not in {"consulting", "engineering"}:
        print("Invalid domain. Defaulting to engineering.")
        domain = "engineering"

    demo_inputs = DemoInputManager()
    if args.non_interactive_demo:
        demo_inputs.load(domain)
        print(f"[SYSTEM] Non-interactive demo mode enabled for domain={domain}.")

    resume_pdf_path = args.resume or safe_input("Enter path to the candidate resume PDF: ", "./resume.pdf")
    resume_text = extract_resume_from_pdf(resume_pdf_path)
    if resume_text.startswith("[SYSTEM ERROR]"):
        print(resume_text)
        print("Proceeding without resume context.")

    gemini_client, deepseek_client, feedback_client = build_model_clients(settings)

    benchmark_raw = await load_prescribed_benchmark(settings, domain)
    benchmark = parse_prescribed_benchmark(benchmark_raw)
    question_bank_raw = await fetch_interview_material(settings, domain)
    question_bank = parse_question_bank(question_bank_raw)
    selected_question = select_question(domain, question_bank)

    save_json(settings.state_dir / f"{domain}_benchmark.json", benchmark)
    save_json(settings.state_dir / f"{domain}_question_bank.json", question_bank)
    save_json(settings.state_dir / f"{domain}_selected_question.json", selected_question)
    print(f"[DEBUG] Selected question: {selected_question.get('title', 'unknown')}")

    async def load_benchmark_tool(domain_name: str) -> str:
        """Tool wrapper exposing benchmark loading to the interviewer agent."""

        return await load_prescribed_benchmark(settings, domain_name)

    async def fetch_material_tool(domain_name: str) -> str:
        """Tool wrapper exposing live interview material to the interviewer agent."""

        return await fetch_interview_material(settings, domain_name)

    interviewer = AssistantAgent(
        name="Interviewer",
        model_client=gemini_client,
        system_message=get_interviewer_prompt(domain),
        tools=[load_benchmark_tool, fetch_material_tool],
    )
    hr_evaluator = AssistantAgent(
        name="HREvaluator",
        model_client=deepseek_client,
        system_message=get_hr_evaluator_prompt(domain),
    )
    feedback_agent = AssistantAgent(
        name="FeedbackAgent",
        model_client=feedback_client,
        system_message=get_feedback_prompt(domain),
    )
    candidate = UserProxyAgent(name="Candidate", input_func=partial(candidate_input, demo_inputs=demo_inputs))

    interview_term = (
        TextMentionTermination("INTERVIEW_COMPLETE", sources=["Interviewer"])
        | MaxMessageTermination(settings.max_interview_messages)
    )
    interview_team = RoundRobinGroupChat([interviewer, candidate], termination_condition=interview_term)
    interview_prompt = build_interview_seed_prompt(settings, domain, benchmark, selected_question)

    print("[DEBUG] Starting interview loop...")
    print(f"\n--- Starting {domain.upper()} Interview ---")
    interview_result = await run_team_in_console(
        interview_team,
        task=interview_prompt,
        timeout=settings.interview_stage_timeout_seconds,
        label="Interview stage",
    )

    interview_messages = getattr(interview_result, "messages", []) if interview_result else []
    transcript_payload: Any = serialize_messages(interview_messages)
    transcript = first_text(interview_messages)
    if not transcript:
        print("[SYSTEM] Interview agent returned no text. Using deterministic fallback interview.")
        transcript, marking_report = make_fallback_interviewer_artifacts(domain, benchmark, selected_question, resume_text)
        transcript_payload = transcript
    else:
        interviewer_report_text = latest_text(interview_messages, source="Interviewer")
        interviewer_report_json = latest_json_object_from_messages(interview_messages, source="Interviewer")
        if "error" not in interviewer_report_json:
            marking_report = (
                interviewer_report_json.get("MARKING_REPORT")
                if isinstance(interviewer_report_json.get("MARKING_REPORT"), dict)
                else interviewer_report_json
            )
        else:
            marking_report = parse_marking_report(interviewer_report_text or transcript)

        if "error" in marking_report or not marking_report.get("rubric_scores"):
            print("[SYSTEM] Interview transcript invalid. Replacing with deterministic fallback interview.")
            transcript, marking_report = make_fallback_interviewer_artifacts(domain, benchmark, selected_question, resume_text)
            transcript_payload = transcript
        else:
            validate_scores(marking_report, benchmark)
            marking_report["final_score"] = compute_final_score(marking_report, benchmark)

    marking_report = normalize_marking_report(marking_report, domain, benchmark)
    save_json(settings.state_dir / f"{domain}_marking_report.json", marking_report)
    write_interview_state(settings, domain, benchmark, question_bank, transcript_payload)

    print("[DEBUG] Interview completed.")
    print("\n--- Generating HR Report ---")
    hr_input = build_hr_payload(domain, benchmark, marking_report, resume_text, transcript_payload)
    hr_result = await run_single_agent(
        hr_evaluator,
        json.dumps(hr_input, indent=2, ensure_ascii=False),
        timeout=settings.evaluation_stage_timeout_seconds,
    )
    hr_messages = getattr(hr_result, "messages", []) if hr_result else []
    hr_report_text = latest_text(hr_messages, source="HREvaluator")
    hr_report_json = latest_json_object_from_messages(hr_messages, source="HREvaluator")
    if not hr_report_text:
        print("[SYSTEM] HR agent returned no text. Using deterministic fallback report.")
    if "error" in hr_report_json:
        hr_report_json = extract_json_object(hr_report_text) if hr_report_text else make_fallback_hr_report(
            domain,
            benchmark,
            marking_report,
            resume_text,
        )
    if "error" in hr_report_json:
        hr_report_json = make_fallback_hr_report(domain, benchmark, marking_report, resume_text)

    hr_report_json = normalize_hr_report(hr_report_json, domain, benchmark, marking_report, resume_text)
    try:
        hr_report_json = HREvaluationReport.model_validate(hr_report_json).model_dump()
    except ValidationError:
        print("[SYSTEM] HR JSON invalid. Replacing with deterministic fallback report.")
        hr_report_json = make_fallback_hr_report(domain, benchmark, marking_report, resume_text)

    save_json(hr_report_path(settings, domain), hr_report_json)
    generate_pdf_report(report_pdf_path(settings, domain, "hr_report"), "Internal Interview Evaluation Report", hr_report_json)
    await send_hr_report(settings, settings.hr_email, json.dumps(hr_report_json, indent=2, ensure_ascii=False))

    print("\n--- Generating Candidate Feedback ---")
    feedback_input = build_feedback_payload(hr_report_json, settings.candidate_email)
    feedback_result = await run_single_agent(
        feedback_agent,
        json.dumps(feedback_input, indent=2, ensure_ascii=False),
        timeout=settings.evaluation_stage_timeout_seconds,
    )
    feedback_messages = getattr(feedback_result, "messages", []) if feedback_result else []
    feedback_text = latest_text(feedback_messages, source="FeedbackAgent")
    feedback_json = latest_json_object_from_messages(feedback_messages, source="FeedbackAgent")
    if not feedback_text:
        print("[SYSTEM] Feedback agent returned no text. Using deterministic fallback feedback.")
    if "error" in feedback_json:
        feedback_json = extract_json_object(feedback_text) if feedback_text else make_fallback_feedback(hr_report_json)
    if "error" in feedback_json:
        feedback_json = make_fallback_feedback(hr_report_json)

    feedback_json = normalize_candidate_feedback(feedback_json, hr_report_json)
    try:
        feedback_json = CandidateFeedbackEmail.model_validate(feedback_json).model_dump()
    except ValidationError:
        print("[SYSTEM] Feedback JSON invalid. Replacing with deterministic fallback feedback.")
        feedback_json = make_fallback_feedback(hr_report_json)

    save_json(feedback_path(settings, domain), feedback_json)
    generate_pdf_report(report_pdf_path(settings, domain, "candidate_feedback"), "Candidate Interview Feedback", feedback_json)
    await send_candidate_feedback(settings, settings.candidate_email, json.dumps(feedback_json, indent=2, ensure_ascii=False))

    print("\nWorkflow complete.")
    log_event(settings, "workflow_complete", {"domain": domain, "status": "success"})


def run() -> None:
    """Sync entrypoint used by the top-level launcher script."""

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[SYSTEM] Execution interrupted safely.")
