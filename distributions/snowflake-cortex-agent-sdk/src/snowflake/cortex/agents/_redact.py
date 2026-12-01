"""Redact echoed credentials when rendering errors; keep raw error bodies intact."""

from __future__ import annotations

import re

_REDACTIONS = [
    (
        re.compile(r'(Snowflake\s+Token=)"(?:\\.|[^"\\])*"', re.IGNORECASE),
        r'\1"[REDACTED]"',
    ),
    (
        re.compile(r"(\bAuthorization\s*[:=]\s*)((?:Bearer|Basic)\s+)?[^\s,\n}]+", re.IGNORECASE),
        r"\1\2[REDACTED]",
    ),
    (
        re.compile(
            r'("?(?:access[_-]?token|refresh[_-]?token|session[_-]?token|token|password|'
            r'secret|credential|authorization)"?\s*[:=]\s*)("(?:\\.|[^"\\])*"|[^\s,}&]+)',
            re.IGNORECASE,
        ),
        r'\1"[REDACTED]"',
    ),
]


def redact_string(value: str) -> str:
    for pattern, replacement in _REDACTIONS:
        value = pattern.sub(replacement, value)
    return value


def redacted_excerpt(value: str) -> str:
    return redact_string(value)[:200]
