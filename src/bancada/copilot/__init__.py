"""Copiloto de projeto: do pedido em linguagem natural a candidatos comparados."""

from bancada.copilot.propose import ClaudeProposer, CopilotError, RecordedProposer
from bancada.copilot.run import (
    Candidate,
    CopilotResult,
    comparison,
    parse_proposal,
    run_copilot,
    write_result,
)

__all__ = [
    "Candidate",
    "ClaudeProposer",
    "CopilotError",
    "CopilotResult",
    "RecordedProposer",
    "comparison",
    "parse_proposal",
    "run_copilot",
    "write_result",
]
