"""Encode identifiers without allowing them to change REST endpoint paths."""

from urllib.parse import quote

from .errors import CortexAgentError


def encode_path_segment(value: str, *, allow_empty: bool = False) -> str:
    if (not allow_empty and value == "") or value in (".", ".."):
        raise CortexAgentError("Invalid path identifier: empty identifiers and dot segments are not allowed.")
    return quote(value, safe="")
