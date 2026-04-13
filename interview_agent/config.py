"""Environment-backed configuration for the interview agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(slots=True)
class Settings:
    """Runtime settings loaded from `.env` and derived workspace paths."""

    workspace_dir: Path
    benchmark_dir: Path
    question_bank_dir: Path
    state_dir: Path
    report_dir: Path
    log_dir: Path
    request_timeout_seconds: int
    interview_stage_timeout_seconds: int
    evaluation_stage_timeout_seconds: int
    max_interview_messages: int
    consulting_case_url: str
    engineering_dsa_url: str
    smtp_email: str
    smtp_password: str
    smtp_host: str
    smtp_port: int
    candidate_email: str
    hr_email: str
    gemini_api_key: str
    deepseek_api_key: str
    openrouter_api_key: str
    openrouter_model: str
    openrouter_base_url: str
    gemini_model: str
    gemini_base_url: str
    deepseek_model: str
    deepseek_base_url: str


def _env_int(name: str, default: int) -> int:
    """Read an integer environment variable with a safe fallback."""

    raw = os.getenv(name, str(default)).strip()
    try:
        return int(raw)
    except ValueError:
        return default


def load_settings() -> Settings:
    """Load all configurable settings and ensure runtime directories exist."""

    workspace_dir = Path(os.getenv("WORKSPACE_DIR", ".")).resolve()
    settings = Settings(
        workspace_dir=workspace_dir,
        benchmark_dir=workspace_dir / "benchmarks",
        question_bank_dir=workspace_dir / "question_banks",
        state_dir=workspace_dir / "interview_state",
        report_dir=workspace_dir / "reports",
        log_dir=workspace_dir / "logs",
        request_timeout_seconds=_env_int("REQUEST_TIMEOUT_SECONDS", 20),
        interview_stage_timeout_seconds=_env_int("INTERVIEW_STAGE_TIMEOUT_SECONDS", 180),
        evaluation_stage_timeout_seconds=_env_int("EVALUATION_STAGE_TIMEOUT_SECONDS", 60),
        max_interview_messages=_env_int("MAX_INTERVIEW_MESSAGES", 20),
        consulting_case_url=os.getenv("CONSULTING_CASE_URL", "").strip(),
        engineering_dsa_url=os.getenv("ENGINEERING_DSA_URL", "").strip(),
        smtp_email=os.getenv("SMTP_EMAIL", "").strip(),
        smtp_password=os.getenv("SMTP_PASSWORD", "").strip(),
        smtp_host=os.getenv("SMTP_HOST", "smtp.gmail.com").strip(),
        smtp_port=_env_int("SMTP_PORT", 587),
        candidate_email=os.getenv("CANDIDATE_EMAIL", "").strip(),
        hr_email=os.getenv("HR_EMAIL", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        openrouter_model=os.getenv("GEMMA_4_31B_MODEL", "").strip(),
        openrouter_base_url=os.getenv("OPENROUTER_BASE_URL", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3-flash-preview").strip(),
        gemini_base_url=os.getenv("GEMINI_BASE_URL", "").strip(),
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-ai/deepseek-v3.2").strip(),
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://integrate.api.nvidia.com/v1").strip(),
    )

    for directory in (
        settings.benchmark_dir,
        settings.question_bank_dir,
        settings.state_dir,
        settings.report_dir,
        settings.log_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    return settings
