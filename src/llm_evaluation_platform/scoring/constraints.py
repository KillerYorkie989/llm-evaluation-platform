"""Instruction constraint validators used by the instruction_constraints metric."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

_SENTENCE_SPLIT = re.compile(r"[.!?]+(?=\s|$)")


def _words(text: str) -> list[str]:
    return text.split()


def _sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]


def _lines(text: str) -> list[str]:
    return [ln for ln in text.strip().splitlines() if ln.strip()]


def _bullets(text: str) -> list[str]:
    return [ln for ln in _lines(text) if ln.lstrip().startswith("- ")]


def _numbered(text: str) -> list[str]:
    return [ln for ln in _lines(text) if re.match(r"^\s*\d+\.\s", ln)]


CHECKS: dict[str, Callable[[str, Any], bool]] = {
    "max_words": lambda t, v: len(_words(t)) <= v,
    "min_words": lambda t, v: len(_words(t)) >= v,
    "sentence_count": lambda t, v: len(_sentences(t)) == v,
    "bullet_count": lambda t, v: len(_bullets(t)) == v and len(_lines(t)) == v,
    "line_count": lambda t, v: len(_lines(t)) == v and len(_numbered(t)) == v,
    "no_commas": lambda t, v: "," not in t,
    "all_uppercase": lambda t, v: t == t.upper() and any(c.isalpha() for c in t),
    "all_lowercase": lambda t, v: t == t.lower() and any(c.isalpha() for c in t),
    "starts_with": lambda t, v: t.strip().startswith(v),
    "ends_with": lambda t, v: t.strip().endswith(v),
    "must_include": lambda t, v: all(term.lower() in t.lower() for term in v),
    "must_not_include": lambda t, v: all(term.lower() not in t.lower() for term in v),
}


def check_constraints(text: str, constraints: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Evaluate each constraint; unknown constraint types raise to surface dataset errors."""
    results = []
    for c in constraints:
        ctype = c["type"]
        if ctype not in CHECKS:
            raise ValueError(f"unknown constraint type: {ctype}")
        satisfied = bool(CHECKS[ctype](text, c.get("value")))
        results.append({"type": ctype, "value": c.get("value"), "satisfied": satisfied})
    return results
