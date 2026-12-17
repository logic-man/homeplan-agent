from __future__ import annotations

import json
import re
from typing import Any


def extract_json_block(raw: str) -> str:
    """Extract a JSON object or array from LLM output that may contain markdown fences.

    Handles:
    - ```json ... ```
    - ``` ... ```
    - Raw JSON text
    - JSON embedded in explanatory text
    """
    # Try to find a markdown JSON fence
    fence_pattern = r"```(?:json)?\s*\n?(.*?)\n?```"
    matches = re.findall(fence_pattern, raw, re.DOTALL)
    if matches:
        # Use the longest match (most likely the actual output)
        return max(matches, key=len).strip()

    # Try to find a JSON object directly
    brace_start = raw.find("{")
    bracket_start = raw.find("[")
    if brace_start == -1 and bracket_start == -1:
        raise ValueError("No JSON object or array found in LLM output.")

    if brace_start != -1 and (bracket_start == -1 or brace_start < bracket_start):
        return _extract_balanced(raw, brace_start, "{", "}")
    return _extract_balanced(raw, bracket_start, "[", "]")


def _extract_balanced(text: str, start_idx: int, open_char: str, close_char: str) -> str:
    """Extract a balanced bracket/brace expression from text."""
    depth = 0
    i = start_idx
    while i < len(text):
        if text[i] == open_char:
            depth += 1
        elif text[i] == close_char:
            depth -= 1
            if depth == 0:
                return text[start_idx : i + 1]
        i += 1
    raise ValueError(f"Unbalanced {open_char}{close_char} in LLM output.")


def parse_llm_json(raw: str) -> dict[str, Any]:
    """Parse JSON from LLM output with error recovery.

    Attempts to:
    1. Extract a JSON block from the raw text
    2. Parse it as JSON
    3. If that fails, try common fixes (trailing commas, etc.)
    """
    errors = []

    # Attempt 1: direct extraction and parse
    try:
        block = extract_json_block(raw)
        return json.loads(block)
    except (ValueError, json.JSONDecodeError) as e:
        errors.append(str(e))

    # Attempt 2: try to fix common JSON issues
    try:
        block = extract_json_block(raw)
        # Remove trailing commas before ] or }
        block = re.sub(r",\s*([}\]])", r"\1", block)
        # Fix single quotes
        # (be careful with this - only do it if the JSON appears to use single quotes)
        return json.loads(block)
    except (ValueError, json.JSONDecodeError) as e:
        errors.append(str(e))

    # Attempt 3: find any {...} in the raw text
    try:
        match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", raw, re.DOTALL)
        if match:
            cleaned = re.sub(r",\s*([}\]])", r"\1", match.group())
            return json.loads(cleaned)
    except (ValueError, json.JSONDecodeError) as e:
        errors.append(str(e))

    raise ValueError(
        f"Failed to parse JSON from LLM output. Errors: {'; '.join(errors)}\n"
        f"Raw output (first 500 chars): {raw[:500]}"
    )
