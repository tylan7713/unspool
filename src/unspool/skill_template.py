"""Backwards-compatible re-exports of the canonical bundled SKILL.md and prompt."""

from __future__ import annotations

from .agents import AGENT_PROMPT, load_skill_md

SKILL_MD = load_skill_md()

__all__ = ["AGENT_PROMPT", "SKILL_MD", "load_skill_md"]
