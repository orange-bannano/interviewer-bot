"""Runtime wrappers around AutoGen AgentChat APIs."""

from __future__ import annotations

import asyncio
from typing import Any

from autogen_agentchat.base import TaskResult

from .transforms import content_to_text, message_content, message_source, message_type_name


async def run_single_agent(agent: Any, task: str, timeout: int) -> TaskResult | None:
    """Run a single assistant agent with compatibility across AgentChat versions."""

    try:
        try:
            coro = agent.run(task=task, output_task_messages=False)
        except TypeError:
            coro = agent.run(task=task)
        return await asyncio.wait_for(coro, timeout=timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
        print(f"[SYSTEM] Single-agent run timed out or was cancelled for {agent.name}: {exc}")
        return None
    except Exception as exc:
        print(f"[SYSTEM] Single-agent run failed for {agent.name}: {exc}")
        return None


def print_stream_message(source: str, content: str) -> None:
    """Print a single cleaned interview turn."""

    cleaned = content.strip()
    if not cleaned:
        return
    print(f"---------- {source} ----------")
    print(cleaned)


def tool_names_from_event(event: Any) -> list[str]:
    """Extract tool names from a tool-call request event."""

    content = message_content(event)
    names: list[str] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                names.append(item["name"])
            else:
                name = getattr(item, "name", None)
                if isinstance(name, str):
                    names.append(name)
    return names


def is_seed_task_message(event: Any) -> bool:
    """Detect the initial seed task so it can be omitted from console output."""

    source = message_source(event)
    if source.lower() != "user":
        return False
    texts = content_to_text(message_content(event))
    return any(text.startswith("Start the interview for domain=") for text in texts)


async def run_team_with_filtered_output(team: Any, task: str, timeout: int, label: str) -> TaskResult | None:
    """Stream the interview while suppressing verbose tool payload dumps."""

    try:
        try:
            stream = team.run_stream(task=task, output_task_messages=False)
        except TypeError:
            stream = team.run_stream(task=task)

        task_result = None
        tool_notice_printed = False
        async with asyncio.timeout(timeout):
            async for event in stream:
                if isinstance(event, TaskResult) or (hasattr(event, "messages") and hasattr(event, "stop_reason")):
                    task_result = event
                    continue

                event_type = message_type_name(event)
                source = message_source(event) or event_type

                if is_seed_task_message(event):
                    continue

                if event_type == "ToolCallRequestEvent":
                    tool_names = tool_names_from_event(event)
                    if not tool_notice_printed:
                        notice = ", ".join(tool_names) if tool_names else "grounding tools"
                        print(f"[SYSTEM] {source} is calling tools: {notice}")
                        tool_notice_printed = True
                    continue

                if event_type in {"ToolCallExecutionEvent", "ToolCallSummaryMessage"}:
                    continue

                if event_type == "TextMessage":
                    text = "\n".join(content_to_text(message_content(event))).strip()
                    print_stream_message(source, text)
                    continue

                if event_type == "GroupChatTermination":
                    reason = "\n".join(content_to_text(message_content(event))).strip()
                    if reason:
                        print(f"[SYSTEM] Interview finished: {reason}")
                    continue

        return task_result
    except (TimeoutError, asyncio.TimeoutError, asyncio.CancelledError) as exc:
        print(f"[SYSTEM] {label} timed out or was cancelled: {exc}")
        return None
    except Exception as exc:
        print(f"[SYSTEM] {label} failed: {exc}")
        return None


async def run_team_in_console(team: Any, task: str, timeout: int, label: str) -> TaskResult | None:
    """Run phase one with filtered console output."""

    return await run_team_with_filtered_output(team, task, timeout, label)
