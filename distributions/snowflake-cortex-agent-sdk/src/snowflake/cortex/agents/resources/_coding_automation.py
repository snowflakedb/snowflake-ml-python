"""CoCo's unattended-run specification for CREATE AGENT TASK."""

from __future__ import annotations

import re
from typing import Any

from ..errors import CortexAgentError

_SEGMENT = r'(?:[A-Za-z_][A-Za-z0-9_$]*|"(?:[^"\x00-\x1f\x7f]|"")+")'
_FQN = re.compile(rf"{_SEGMENT}\.{_SEGMENT}\.{_SEGMENT}")


def coding_specification(
    name: str,
    prompt: str,
    *,
    model: str,
    workspace_stage: str | None,
    resume_thread: bool,
    disable_email: bool,
) -> dict[str, Any]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise CortexAgentError("prompt must be a nonempty string.")
    if not isinstance(model, str) or not model.strip():
        raise CortexAgentError("model must be a nonempty string.")
    if not isinstance(resume_thread, bool) or not isinstance(disable_email, bool):
        raise CortexAgentError("resume_thread and disable_email must be booleans.")
    if workspace_stage is not None and (
        not isinstance(workspace_stage, str) or len(workspace_stage) > 1024 or not _FQN.fullmatch(workspace_stage)
    ):
        raise CortexAgentError("workspace_stage must be a fully qualified DATABASE.SCHEMA.NAME, or None.")
    coding: dict[str, Any] = {
        "SandboxEnable": True,
        "SandboxTools": "*",
        "HeadlessSandboxClient": True,
        "Automation": True,
        "originApplication": "cortex-code-routine",
        "sessionId": f"coco-routine:{name.lower()}",
        "systemPromptInternal": {
            "prompt": "",
            "attributes": {
                "WorkingDirectory": "/workspace",
                "Platform": "snowflake workspace",
                "OS": "snowflake workspace",
                "IsGitRepo": "No.",
            },
        },
        "summarizationTriggerThreshold": 0,
        "disabledServerTools": ["system_instructions", "system_sql_reflection"],
    }
    if disable_email:
        coding["disableAutomationEmail"] = True
    experimental: dict[str, Any] = {
        "codingAgent": coding,
        "AutoRouterStateVersion": 1,
        "LastUserPromptInfo": {"LastUserPrompt": prompt},
        # Scheduled runs have no interactive client to answer permission requests.
        "EnableSandboxPermissionSystem": False,
        "EnableToolPermissionSystem": False,
    }
    if workspace_stage is not None:
        experimental["VStages"] = [
            {
                "stage_name": workspace_stage,
                "vstage_namespace": "workspace",
                "mount_path": "/workspace",
            }
        ]
    specification: dict[str, Any] = {
        "model": model.strip(),
        "origin_application": "coding_agent",
        "parent_message_id": 0,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt, "is_user_prompt": True}]}],
        "experimental": experimental,
    }
    if resume_thread:
        specification["resume_thread"] = True
    return specification
