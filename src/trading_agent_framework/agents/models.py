"""Model-specific parsers: recover a tool call a model wrote as text instead of using the tool-calling channel.

`parse_pseudo_tool_call` reads the JSON form any local model may write; `parse_glm_tool_call` reads the GLM
template, tried only for a model `is_glm_model` recognizes. Pure functions, no LangChain import: the repair
middleware that uses them lives in `manager.py`.
"""

from __future__ import annotations

import json
import re
from typing import Any


def parse_pseudo_tool_call(content: Any, valid_names: set[str]) -> tuple[str, dict[str, Any]] | None:
    """Recover a `{"name": ..., "arguments": {...}}` call a model wrote as plain text instead of a real one.

    Observed with local models under long contexts (many tool round trips, large tool results): instead
    of using the API's structured tool-calling channel for its next step, the model writes out what
    should have been the call as JSON in the message content, sometimes with trailing junk -- a stray
    `</tool_call>` tag, an extra `}`. `raw_decode` reads just the first complete JSON object at `start`
    and ignores anything after it, so that junk doesn't stop the parse. Only a `name` naming a tool this
    agent actually has is accepted, so ordinary prose that happens to contain a `{` (or JSON naming
    something else entirely) is left alone.
    """
    if not isinstance(content, str):
        return None
    start = content.find("{")
    if start == -1:
        return None
    try:
        parsed, _ = json.JSONDecoder().raw_decode(content, start)
    except json.JSONDecodeError, ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    name, arguments = parsed.get("name"), parsed.get("arguments")
    if not isinstance(name, str) or name not in valid_names or not isinstance(arguments, dict):
        return None
    return name, arguments


_GLM_ARG_KEY = "<arg_key>"
_GLM_TOOL_NAME = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)\s*$")
_GLM_ARGUMENT = re.compile(r"\s*<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)


def is_glm_model(model_name: str | None) -> bool:
    """Whether the model name belongs to the GLM family."""
    return bool(model_name) and "glm" in model_name.lower()  # ty: ignore[unresolved-attribute]


def parse_glm_tool_call(content: Any, valid_names: set[str]) -> tuple[str, dict[str, Any]] | None:
    """Recover a call a GLM model wrote in its own template instead of a real one.

    glm-4.7-flash was observed writing `name<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>`
    into the content, often glued straight onto prose (the opening `<tool_call>` usually missing). The
    tool name must sit right before the first `<arg_key>` and name a tool this agent has, and at least
    one complete key/value pair must follow; anything else (e.g. a call cut off before its name) is left
    alone. Values stay strings: the tool's own argument schema coerces them (`"44"` to a float quantity).
    """
    if not isinstance(content, str):
        return None
    first = content.find(_GLM_ARG_KEY)
    if first == -1:
        return None
    name_match = _GLM_TOOL_NAME.search(content[:first])
    if name_match is None or name_match.group(1) not in valid_names:
        return None
    arguments: dict[str, Any] = {}
    position = first
    while (pair := _GLM_ARGUMENT.match(content, position)) is not None:
        arguments[pair.group(1).strip()] = pair.group(2).strip()
        position = pair.end()
    if not arguments:
        return None
    return name_match.group(1), arguments
