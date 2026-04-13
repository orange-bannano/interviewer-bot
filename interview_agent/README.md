# Interview Agent Package

This package contains the modularized implementation of the domain-specific interview agent.

## Module map

- `config.py`
  Loads `.env` configuration, derives workspace paths, and creates runtime directories.
- `models.py`
  Defines all shared Pydantic models used by the workflow.
- `cli.py`
  Handles CLI flags, domain normalization, terminal input, and non-interactive demo answers.
- `storage.py`
  Manages JSON artifact persistence, logging, report paths, and resume PDF extraction.
- `domain.py`
  Loads benchmarks, fetches grounded interview material, selects questions, and computes scores.
- `prompts.py`
  Builds system prompts and schema hints for the interviewer, HR evaluator, and feedback agent.
- `transforms.py`
  Parses model JSON, serializes messages, normalizes outputs, and builds deterministic fallback artifacts.
- `reports.py`
  Formats structured reports, generates PDF or text output, and sends email attachments.
- `runtime.py`
  Wraps AutoGen execution and filters console output for cleaner interview demos.
- `workflow.py`
  Orchestrates the complete interview, HR evaluation, feedback, and delivery pipeline.

## Entry point

`fixed_interview_agent_final_v7.py` is now a thin launcher that delegates to `interview_agent.workflow.run()`.
