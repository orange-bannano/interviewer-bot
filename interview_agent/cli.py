"""CLI parsing and candidate input helpers."""

from __future__ import annotations

import argparse
from collections import deque

DEMO_ANSWER_BANK = {
    "engineering": [
        "I would first clarify whether we need any one valid pair or all valid pairs, and whether returning indices in any order is acceptable.",
        "For Two Sum I would use a hash map keyed by value, storing the earliest index seen so far. For each number, I check whether target minus current is already in the map before inserting the current value.",
        "This handles duplicates like [3, 3] because when I reach the second 3, the first 3 is already stored, so I can return those two indices.",
        "The time complexity is O(n) and the extra space is O(n). If memory were constrained, I could sort first and use two pointers for O(n log n) time, but then I would need extra care to preserve original indices.",
        "To productionize it, I would add tests for duplicates, negative numbers, no-solution cases, and large arrays near the constraint boundary.",
    ],
    "consulting": [
        "I would start with a MECE structure around revenue, costs, and any one-off operational changes, then prioritize the branch most likely to explain the profit drop.",
        "My initial hypothesis is that either contribution margin fell because of pricing or mix changes, or fixed costs rose faster than sales growth.",
        "To test that, I would ask for the trend by product line, channel, geography, and customer segment, then compare margin and volume changes over time.",
        "If we found the decline was concentrated in one channel, I would quantify the impact, evaluate whether it is strategic or temporary, and recommend corrective actions tied to economics.",
        "I would close with a clear recommendation, key risks, and the one or two analyses I would do next to confirm the decision.",
    ],
}


class DemoInputManager:
    """Manage optional canned candidate answers for non-interactive demos."""

    def __init__(self) -> None:
        self._answers: deque[str] = deque()

    def load(self, domain: str) -> None:
        """Load canned answers for the selected domain."""

        self._answers = deque(DEMO_ANSWER_BANK.get(domain, []))

    def next_answer(self) -> str | None:
        """Return the next canned answer if demo mode is active."""

        if self._answers:
            return self._answers.popleft()
        return None


def parse_cli_args() -> argparse.Namespace:
    """Parse command-line flags for normal and demo execution modes."""

    parser = argparse.ArgumentParser(description="Domain-specific interview agent")
    parser.add_argument("--domain", choices=["consulting", "engineering"], help="Preselect the interview domain.")
    parser.add_argument("--resume", help="Path to the candidate resume PDF.")
    parser.add_argument(
        "--non-interactive-demo",
        action="store_true",
        help="Run the interview with canned candidate answers for hackathon demos.",
    )
    return parser.parse_args()


def safe_input(prompt: str, default: str) -> str:
    """Read terminal input and fall back to a default on EOF."""

    try:
        return input(prompt).replace("\ufeff", "").strip()
    except EOFError:
        print(f"[SYSTEM] No input detected. Defaulting to: {default}")
        return default


def candidate_input(prompt: str, demo_inputs: DemoInputManager) -> str:
    """Read human candidate input or consume a canned demo answer."""

    demo_answer = demo_inputs.next_answer()
    if demo_answer is not None:
        print(f"\n[DEMO CANDIDATE] {demo_answer}")
        return demo_answer

    try:
        return input(prompt).replace("\ufeff", "").strip()
    except EOFError:
        fallback = (
            "[SYSTEM] No further candidate input is available. "
            "Please conclude the interview using the evidence collected so far."
        )
        print(f"\n{fallback}")
        return fallback


def normalize_domain(raw_domain: str) -> str:
    """Normalize loose domain input into the supported canonical values."""

    cleaned = (raw_domain or "").replace("\ufeff", "").strip().lower()
    if "consult" in cleaned:
        return "consulting"
    if "engineer" in cleaned or "tech" in cleaned:
        return "engineering"
    return cleaned
