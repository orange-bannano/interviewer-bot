"""Pydantic models used across the interview workflow."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List

from pydantic import BaseModel, Field


class AgentStatus(str, Enum):
    """Lifecycle markers emitted by different agent stages."""

    IN_PROGRESS = "IN_PROGRESS"
    INTERVIEW_COMPLETE = "INTERVIEW_COMPLETE"
    HR_EVAL_COMPLETE = "HR_EVAL_COMPLETE"
    FEEDBACK_COMPLETE = "FEEDBACK_COMPLETE"


class CriterionLevel(BaseModel):
    """Performance descriptors for one rubric criterion."""

    poor: str
    average: str
    good: str
    excellent: str


class Criterion(BaseModel):
    """Weighted scoring criterion used inside a benchmark."""

    name: str
    description: str
    max_score: int
    weight: float
    levels: CriterionLevel


class InterviewBenchmark(BaseModel):
    """Domain-specific benchmark loaded from local benchmark files."""

    domain: str
    total_score: int
    criteria: List[Criterion]
    communication_metrics: Dict[str, str]
    grading_rules: Dict[str, str]
    rubric_name: str | None = None
    scoring_scale: str | None = None
    interview_style: str | None = None
    notes: List[str] = Field(default_factory=list)


class InterviewMarkingReport(BaseModel):
    """Interviewer-produced structured evaluation after phase one."""

    domain: str
    executive_summary: str
    rubric_scores: Dict[str, int]
    candidate_strengths: List[str]
    candidate_weaknesses: List[str]
    reasoning: Dict[str, str]
    final_score: int
    status: AgentStatus = Field(default=AgentStatus.INTERVIEW_COMPLETE)


class HREvaluationReport(BaseModel):
    """Internal HR-facing report used for downstream hiring review."""

    domain: str
    benchmark_name: str
    executive_summary: str
    candidate_strengths: List[str]
    candidate_weaknesses: List[str]
    rubric_scores: Dict[str, int]
    final_score: int
    hire_recommendation: str
    resume_alignment: List[str] = Field(default_factory=list)
    risk_flags: List[str] = Field(default_factory=list)
    reasoning: List[str]
    next_step_for_hr: str = ""
    status: AgentStatus = Field(default=AgentStatus.HR_EVAL_COMPLETE)


class CandidateFeedbackEmail(BaseModel):
    """Candidate-safe feedback payload used for email and PDF delivery."""

    subject_line: str
    greeting: str
    strengths: List[str] = Field(default_factory=list)
    growth_areas: List[str] = Field(default_factory=list)
    next_steps: List[str] = Field(default_factory=list)
    encouragement: str = ""
    sanitized_body: str
    status: AgentStatus = Field(default=AgentStatus.FEEDBACK_COMPLETE)
