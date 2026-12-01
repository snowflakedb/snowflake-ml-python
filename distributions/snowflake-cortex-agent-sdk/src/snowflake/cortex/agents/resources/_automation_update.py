"""Partial AGENT TASK updates, preserving the server's stored specification."""

from __future__ import annotations

import json
import re
from typing import Any

from ..errors import CortexAgentError

_LITERAL = r"\$\$[\s\S]*?\$\$|'(?:[^']|'')*'"
_AGENT_ARG = re.compile(rf"^\s*SELECT\s+SYSTEM\$CORTEX_DATA_AGENT_RUN_V2\s*\(\s*({_LITERAL})\s*,", re.I)


def _unquote(value: str) -> str:
    if value.startswith("$$"):
        return value[2:-2]
    return value[1:-1].replace("''", "'").replace("\\\\", "\\")


def validate_patch(
    prompt: str | None, schedule: str | None, model: str | None, display_name: str | None
) -> dict[str, Any]:
    if all(value is None for value in (prompt, schedule, model, display_name)):
        raise CortexAgentError("update must change at least one field.")
    for label, value in (("prompt", prompt), ("model", model), ("display_name", display_name)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise CortexAgentError(f"{label} must be a nonempty string.")
    body: dict[str, Any] = {}
    if display_name is not None:
        if len(display_name.strip()) > 500 or "$$" in display_name:
            raise CortexAgentError("display_name must be at most 500 characters and cannot contain $$.")
        body["comment"] = display_name.strip()
    if schedule is not None:
        if not isinstance(schedule, str):
            raise CortexAgentError("schedule must be a Snowflake interval or USING CRON string.")
        minutes = re.fullmatch(r"(\d+)\s+MINUTES?", schedule.strip(), re.I)
        cron = re.fullmatch(r"USING\s+CRON\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", schedule.strip(), re.I)
        if minutes and 60 <= int(minutes[1]) <= 9007199254740991:
            body["schedule"] = {"schedule_type": "MINUTES_TYPE", "minutes": int(minutes[1])}
        elif cron:
            body["schedule"] = {
                "schedule_type": "CRON_TYPE",
                "cron_expr": " ".join(cron.groups()[:5]),
                "timezone": cron[6],
            }
        else:
            raise CortexAgentError("schedule must be at least 60 MINUTES or a USING CRON expression with a time zone.")
    return body


def _stored_spec(snapshot: dict[str, Any]) -> dict[str, Any]:
    definition = snapshot.get("definition") or ""
    stored = snapshot.get("specification")
    if stored is None or (isinstance(stored, str) and not stored.strip()):
        stored = definition
    if not isinstance(stored, str) or not isinstance(definition, str):
        raise CortexAgentError("Stored automation specification must be a string.")
    if stored.strip().startswith("{"):
        candidate = stored.strip()
    else:
        candidate = next(
            (
                _unquote(m[0]).strip()
                for m in re.finditer(_LITERAL, stored)
                if _unquote(m[0]).strip().startswith("{") and '"messages"' in _unquote(m[0])
            ),
            "",
        )
    try:
        spec = json.loads(candidate)
    except (ValueError, TypeError) as exc:
        raise CortexAgentError("Stored automation specification could not be recovered as JSON.") from exc
    if not isinstance(spec, dict):
        raise CortexAgentError("Stored automation specification must be a JSON object.")
    # GS moves a saved-agent target into the generated SQL's first argument.
    agent_arg = _AGENT_ARG.match(definition)
    if agent_arg and "agent_name" not in spec:
        spec["agent_name"] = _unquote(agent_arg[1])
    return spec


def update_plan(
    snapshot: Any, body: dict[str, Any], prompt: str | None, model: str | None
) -> tuple[dict[str, Any], bool]:
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("state"), str):
        raise CortexAgentError("Expected an automation snapshot with a state.")
    state = snapshot["state"].strip().lower()
    if state not in ("started", "suspended"):
        raise CortexAgentError(f"Unsupported automation state: {state}")
    if prompt is not None or model is not None:
        spec = _stored_spec(snapshot)
        if model is not None:
            if "agent_name" in spec:
                raise CortexAgentError("model can only be updated for a coding automation.")
            spec["model"] = model.strip()
        if prompt is not None:
            try:
                content = spec["messages"][0]["content"][0]
                if not isinstance(content, dict):
                    raise TypeError()
            except (KeyError, IndexError, TypeError) as exc:
                raise CortexAgentError("Stored automation specification has no prompt to update.") from exc
            if isinstance(content.get("text"), dict):
                content["text"]["text"] = prompt
            else:
                content["text"] = prompt
            info = spec.get("experimental", {})
            if isinstance(info, dict) and isinstance(info.get("LastUserPromptInfo"), dict):
                info["LastUserPromptInfo"]["LastUserPrompt"] = prompt
        # GS embeds specification in a dollar-quoted SQL literal.
        body = {
            **body,
            "specification": json.dumps(spec, ensure_ascii=True, allow_nan=False).replace("$", "\\u0024"),
        }
    return body, state == "started"
