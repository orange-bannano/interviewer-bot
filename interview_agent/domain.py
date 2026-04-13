"""Domain data loading, benchmark utilities, and scoring helpers."""

from __future__ import annotations

import json
from typing import Any

import requests

from .config import Settings
from .models import InterviewBenchmark


def benchmark_candidate_files(settings: Settings, domain: str) -> list:
    """Return possible benchmark files for the requested domain."""

    normalized = domain.lower().strip()
    if normalized == "consulting":
        return [
            settings.benchmark_dir / "consulting_benchmark.json",
            settings.benchmark_dir / "consulting.json",
        ]
    return [
        settings.benchmark_dir / "engineering_benchmark.json",
        settings.benchmark_dir / "engineering.json",
    ]


def build_fallback_benchmark(domain: str) -> dict[str, Any]:
    """Build a valid benchmark when local benchmark files are missing or invalid."""

    normalized = domain.lower().strip()
    if normalized == "consulting":
        criteria = [
            {
                "name": "frameworking",
                "description": "MECE structure, decomposition, and issue trees",
                "max_score": 10,
                "weight": 0.3,
                "levels": {
                    "poor": "No clear structure, random ideas.",
                    "average": "Basic structure but overlapping or missing components.",
                    "good": "Mostly MECE with minor gaps.",
                    "excellent": "Clean, logical, fully MECE breakdown.",
                },
            },
            {
                "name": "hypothesis_quality",
                "description": "Clear, testable, business-relevant hypotheses",
                "max_score": 10,
                "weight": 0.3,
                "levels": {
                    "poor": "No useful hypothesis.",
                    "average": "Generic or weak hypotheses.",
                    "good": "Relevant hypotheses with some depth.",
                    "excellent": "Sharp, testable, and business-relevant.",
                },
            },
            {
                "name": "quantitative_reasoning",
                "description": "Math accuracy, estimation, and sanity checks",
                "max_score": 10,
                "weight": 0.2,
                "levels": {
                    "poor": "Incorrect math or no attempt.",
                    "average": "Some correct steps but errors present.",
                    "good": "Mostly accurate calculations.",
                    "excellent": "Accurate, fast, and clearly explained.",
                },
            },
            {
                "name": "communication",
                "description": "Concise synthesis and executive presence",
                "max_score": 10,
                "weight": 0.2,
                "levels": {
                    "poor": "Unclear or disorganized.",
                    "average": "Understandable but rough.",
                    "good": "Clear and coherent.",
                    "excellent": "Excellent executive-style communication.",
                },
            },
        ]
        communication_metrics = {
            "clarity": "How clearly the candidate explains ideas.",
            "structure": "Logical flow of thought.",
            "confidence": "Professional tone and assertiveness.",
        }
        interview_style = "consulting_case"
    else:
        criteria = [
            {
                "name": "problem_solving",
                "description": "Correctness, algorithm choice, and approach quality",
                "max_score": 10,
                "weight": 0.3,
                "levels": {
                    "poor": "No clear approach.",
                    "average": "Brute force solution only.",
                    "good": "Optimized solution with minor inefficiencies.",
                    "excellent": "Optimal solution with clear reasoning.",
                },
            },
            {
                "name": "edge_cases",
                "description": "Completeness of boundary conditions and failure modes",
                "max_score": 10,
                "weight": 0.3,
                "levels": {
                    "poor": "Misses edge cases.",
                    "average": "Identifies few edge cases.",
                    "good": "Covers most edge cases.",
                    "excellent": "Thorough and proactive edge case handling.",
                },
            },
            {
                "name": "complexity",
                "description": "Time / space complexity and tradeoffs",
                "max_score": 10,
                "weight": 0.2,
                "levels": {
                    "poor": "Incorrect or missing complexity analysis.",
                    "average": "Partial analysis with errors.",
                    "good": "Mostly correct analysis.",
                    "excellent": "Accurate and well-explained.",
                },
            },
            {
                "name": "systems_thinking",
                "description": "Scaling, maintainability, bottlenecks, and design tradeoffs",
                "max_score": 10,
                "weight": 0.2,
                "levels": {
                    "poor": "Does not consider real-world tradeoffs.",
                    "average": "Basic system considerations only.",
                    "good": "Reasonable design and tradeoff awareness.",
                    "excellent": "Strong architecture and scalability reasoning.",
                },
            },
        ]
        communication_metrics = {
            "clarity": "Explains logic step-by-step.",
            "debugging": "Ability to identify and fix issues.",
            "tradeoffs": "Explains design decisions.",
        }
        interview_style = "engineering_systems_or_dsa"

    return {
        "domain": normalized,
        "total_score": 20,
        "rubric_name": f"{normalized.title()} Interview Benchmark",
        "criteria": criteria,
        "communication_metrics": communication_metrics,
        "grading_rules": {
            "strong_hire": ">= 16",
            "hire": "12-15",
            "no_hire": "< 12",
        },
        "scoring_scale": "0-max_score per criterion",
        "interview_style": interview_style,
        "notes": ["Benchmark file missing or invalid; using fallback rubric."],
    }


async def load_prescribed_benchmark(settings: Settings, domain: str) -> str:
    """Load and validate the local benchmark JSON used before the interview starts."""

    normalized = domain.lower().strip()
    load_errors: list[str] = []

    for benchmark_file in benchmark_candidate_files(settings, normalized):
        if benchmark_file.exists():
            raw = benchmark_file.read_text(encoding="utf-8")
            try:
                benchmark = InterviewBenchmark.model_validate(json.loads(raw))
                return json.dumps(benchmark.model_dump(), indent=2, ensure_ascii=False)
            except Exception as exc:
                load_errors.append(f"{benchmark_file.name}: {exc}")

    fallback = build_fallback_benchmark(normalized)
    fallback["notes"].extend(load_errors)
    return json.dumps(fallback, indent=2, ensure_ascii=False)


def parse_prescribed_benchmark(raw_json: str) -> dict[str, Any]:
    """Parse benchmark JSON into a normalized dict, falling back when needed."""

    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError:
        payload = {}

    domain = str(payload.get("domain", "engineering")).lower().strip() or "engineering"
    try:
        benchmark = InterviewBenchmark.model_validate(payload)
        return benchmark.model_dump()
    except Exception:
        fallback = build_fallback_benchmark(domain)
        fallback["notes"].append("Benchmark payload could not be parsed locally; fallback rubric used.")
        return fallback


async def fetch_interview_material(settings: Settings, domain: str) -> str:
    """Fetch live JSON question-bank material from the configured domain URL."""

    normalized = domain.lower().strip()
    try:
        if normalized == "consulting":
            if not settings.consulting_case_url:
                return json.dumps({"error": "Missing CONSULTING_CASE_URL in .env"})
            response = requests.get(settings.consulting_case_url, timeout=settings.request_timeout_seconds)
        else:
            if not settings.engineering_dsa_url:
                return json.dumps({"error": "Missing ENGINEERING_DSA_URL in .env"})
            response = requests.get(settings.engineering_dsa_url, timeout=settings.request_timeout_seconds)

        response.raise_for_status()
        try:
            return json.dumps(response.json(), indent=2, ensure_ascii=False)
        except ValueError:
            return response.text
    except Exception as exc:
        return json.dumps({"error": f"Failed to fetch interview material: {exc}"}, indent=2)


def parse_question_bank(raw: str) -> dict[str, Any]:
    """Parse the fetched question-bank JSON or surface a structured error."""

    try:
        return json.loads(raw)
    except Exception:
        return {"error": "Invalid JSON from question bank", "raw": raw[:1000]}


def question_candidates(node: Any) -> list[dict[str, Any]]:
    """Recursively discover question objects across common JSON shapes."""

    if isinstance(node, dict):
        for key in ("leetcode_questions", "case_questions", "questions", "problems", "items"):
            value = node.get(key)
            if isinstance(value, list):
                candidates = [item for item in value if isinstance(item, dict)]
                if candidates:
                    return candidates

        if any(key in node for key in ("title", "question", "prompt", "case_prompt", "description")):
            return [node]

        for value in node.values():
            candidates = question_candidates(value)
            if candidates:
                return candidates

    if isinstance(node, list):
        candidates = []
        for item in node:
            if isinstance(item, dict):
                candidates.append(item)
            elif isinstance(item, list):
                nested = question_candidates(item)
                if nested:
                    return nested
        if candidates:
            return candidates

    return []


def fallback_question(domain: str) -> dict[str, Any]:
    """Return a deterministic question when no grounded question is available."""

    if domain == "consulting":
        return {
            "title": "Fallback consulting case",
            "prompt": "A mid-sized consumer brand has seen profits fall over the last 12 months. Structure the problem, identify key drivers, and propose a recommendation.",
            "difficulty": "medium",
        }
    return {
        "title": "Fallback engineering problem",
        "prompt": "Design and explain an approach for processing a high-volume stream of events while supporting deduplication, retries, and observability.",
        "difficulty": "medium",
    }


def select_question(domain: str, question_bank: dict[str, Any]) -> dict[str, Any]:
    """Select the first grounded question from the fetched question bank."""

    questions = question_candidates(question_bank)
    if not questions:
        return fallback_question(domain)
    return questions[0]


def criteria_lookup(benchmark: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize benchmark criteria into a criterion-name lookup table."""

    criteria = benchmark.get("criteria", {})
    if isinstance(criteria, list):
        return {
            item["name"]: item
            for item in criteria
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        }
    if isinstance(criteria, dict):
        return {
            name: {"name": name, "description": description, "max_score": 10}
            for name, description in criteria.items()
        }
    return {}


def criterion_max_score(criterion: dict[str, Any]) -> int:
    """Read the max score for a criterion with a safe fallback."""

    try:
        return max(1, int(criterion.get("max_score", 10) or 10))
    except (TypeError, ValueError, AttributeError):
        return 10


def validate_scores(report: dict[str, Any], benchmark: dict[str, Any]) -> None:
    """Verify that rubric scores align exactly with the benchmark criteria."""

    criteria_map = criteria_lookup(benchmark)
    rubric_scores = report.get("rubric_scores", {}) or {}
    for criterion_name, score in rubric_scores.items():
        if criterion_name not in criteria_map:
            raise ValueError(f"Invalid criterion in report: {criterion_name}")
        if not isinstance(score, int):
            raise ValueError(f"Score for {criterion_name} must be an integer")

        max_score = criterion_max_score(criteria_map[criterion_name])
        if score < 0 or score > max_score:
            raise ValueError(f"Score for {criterion_name} must be between 0 and {max_score}")


def compute_final_score(report: dict[str, Any], benchmark: dict[str, Any]) -> int:
    """Scale rubric scores into the benchmark total-score range."""

    criteria_map = criteria_lookup(benchmark)
    scores = report.get("rubric_scores", {}) or {}
    if criteria_map:
        max_possible = sum(criterion_max_score(item) for item in criteria_map.values())
        raw_total = sum(
            max(0, min(int(scores.get(name, 0) or 0), criterion_max_score(item)))
            for name, item in criteria_map.items()
        )
    else:
        max_possible = max(len(scores), 1) * 10
        raw_total = sum(max(0, int(value or 0)) for value in scores.values())

    target_total = int(benchmark.get("total_score", 20))
    return round((raw_total / max_possible) * target_total)


def benchmark_display_name(benchmark: dict[str, Any]) -> str:
    """Return a readable benchmark name for HR-facing reports."""

    return benchmark.get("rubric_name") or f"{benchmark.get('domain', 'unknown').title()} Interview Benchmark"


def build_hr_payload(
    domain: str,
    benchmark: dict[str, Any],
    marking_report: dict[str, Any],
    resume_text: str,
    transcript: Any,
) -> dict[str, Any]:
    """Build the evaluator input payload for phase two."""

    return {
        "domain": domain,
        "benchmark": benchmark,
        "marking_report": marking_report,
        "resume": resume_text,
        "transcript": transcript,
    }


def build_feedback_payload(hr_report: dict[str, Any], candidate_email: str) -> dict[str, Any]:
    """Build the candidate-feedback agent input payload for phase three."""

    return {
        "hr_report": hr_report,
        "candidate_email": candidate_email,
    }


def knowledge_source_url(settings: Settings, domain: str) -> str:
    """Return the configured public grounding URL for the selected domain."""

    normalized = domain.lower().strip()
    if normalized == "consulting":
        return settings.consulting_case_url or "consulting URL not configured"
    return settings.engineering_dsa_url or "engineering URL not configured"
