"""Prompt templates module."""
from prompts.reasoning_prompt import (
    construct_reasoning_prompt,
    get_system_prompt as get_reasoning_system_prompt
)
from prompts.reporting_prompt import (
    construct_report_prompt,
    get_system_prompt as get_reporting_system_prompt
)

__all__ = [
    "construct_reasoning_prompt",
    "get_reasoning_system_prompt",
    "construct_report_prompt",
    "get_reporting_system_prompt"
]

