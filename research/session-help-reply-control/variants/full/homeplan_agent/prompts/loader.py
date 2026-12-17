from __future__ import annotations

from pathlib import Path

_PROMPTS_DIR = Path(__file__).resolve().parent

# Cache loaded prompts
_prompt_cache: dict[str, str] = {}


def load_prompt(name: str) -> str:
    """Load a prompt template by name (without .md extension)."""
    if name not in _prompt_cache:
        prompt_path = _PROMPTS_DIR / f"{name}.md"
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        _prompt_cache[name] = prompt_path.read_text(encoding="utf-8")
    return _prompt_cache[name]


def format_prompt(name: str, **kwargs) -> str:
    """Load and format a prompt template with keyword arguments."""
    template = load_prompt(name)
    return template.format(**kwargs)
