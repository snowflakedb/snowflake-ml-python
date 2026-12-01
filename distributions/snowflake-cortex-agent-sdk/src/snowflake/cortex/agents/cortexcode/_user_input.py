"""Validate and copy the user-only stdin frame shared with the TypeScript SDK."""

from __future__ import annotations

from typing import Any, NoReturn


def _invalid() -> NoReturn:
    raise TypeError("Invalid SDK user message: expected allowlisted user content.")


def _object(value: Any, required: set[str], allowed: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        _invalid()
    copied = dict(value)
    if not required <= copied.keys() or not copied.keys() <= allowed:
        _invalid()
    return copied


def _text(value: Any) -> dict[str, Any]:
    block = _object(value, {"type", "text"}, {"type", "text"})
    if block["type"] != "text" or not isinstance(block["text"], str):
        _invalid()
    return {"type": "text", "text": block["text"]}


def _content(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        _invalid()
    result = []
    for value_block in value:
        if isinstance(value_block, dict) and value_block.get("type") == "text":
            result.append(_text(value_block))
            continue
        block = _object(
            value_block,
            {"type", "tool_use_id", "content"},
            {"type", "tool_use_id", "content", "is_error"},
        )
        if block["type"] != "tool_result" or not isinstance(block["tool_use_id"], str):
            _invalid()
        content = block["content"]
        if isinstance(content, list):
            content = [_text(item) for item in content]
        elif not isinstance(content, str):
            _invalid()
        copied: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": block["tool_use_id"],
            "content": content,
        }
        if "is_error" in block:
            if not isinstance(block["is_error"], bool):
                _invalid()
            copied["is_error"] = block["is_error"]
        result.append(copied)
    return result


def canonical_user_message(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        return {
            "type": "user",
            "message": {"role": "user", "content": [{"type": "text", "text": value}]},
        }
    envelope = _object(
        value,
        {"type", "message"},
        {
            "type",
            "message",
            "parent_tool_use_id",
            "uuid",
            "session_id",
            "isSynthetic",
            "tool_use_result",
        },
    )
    if envelope["type"] != "user":
        _invalid()
    for key in ("uuid", "session_id"):
        if key in envelope and not isinstance(envelope[key], str):
            _invalid()
    parent = envelope.get("parent_tool_use_id")
    if parent is not None and not isinstance(parent, str):
        _invalid()
    if "isSynthetic" in envelope and not isinstance(envelope["isSynthetic"], bool):
        _invalid()
    message = _object(envelope["message"], {"role", "content"}, {"role", "content"})
    if message["role"] != "user":
        _invalid()
    return {"type": "user", "message": {"role": "user", "content": _content(message["content"])}}
