"""``client.coding_agent`` — first-class support for coding-agent runs.

A coding-agent run is a lite-agent run augmented with a ``code_toolset_all``
tool that gives the model a sandbox (bash, editors, bundled and stage skills).
The public REST surface exposes this through several nested knobs::

    tools[]:              {"tool_spec": {"type": "code_toolset_all", "name": <label>}}
    tool_resources[<label>]:
      permission_policy:   {"type": "always_allow" | "always_ask"}
      disabled_skills:     ["dashboard", ...]
      workspace_mounts:    [{"name": ..., "type": "workspace", "mount_path": ...}]
      stage_mounts:        [{"stage_name": ..., "is_vstage": ..., "mount_path": ...}]
    skills[]:             [{"name": ..., "source": {"type": "STAGE", "path": ...}}]

``client.coding_agent.run/stream`` accepts those as flat, top-level fields
(``permission_policy``, ``disabled_skills``, ``workspace_mounts``,
``stage_mounts``, ``stage_skills``), expands them into the correct wire shape, and delegates to
``client.agent.*``. Every standard run-request field (``messages``, ``models``,
``instructions``, ``orchestration``, ``thinking_effort``, ``thread_id``,
``parent_message_id``, ``stream``, ``background``, ...) passes through unchanged.

``instructions.system`` is the public system-instruction field. The service
composes it with the managed coding-agent prompt; this client does not send a
second prompt API. ``thinking_effort`` is ``minimal``, ``low``, ``medium``,
``high``, ``xhigh``, or ``max``.

## Composition

``tools`` and ``tool_resources`` let you combine the coding agent with other
tools on the same run (for example plus ``cortex_search``). Rare, but it
unblocks the case cleanly — the code toolset is always injected first and your
entries are appended, never substituted.

## What this resource deliberately does NOT do

* **No workspace liveness / stage-vs-workspace check.** That is a
  Snowflake-side setup concern (``ALTER WORKSPACE ... ADD LIVE VERSION``);
  regular stages silently no-mount server-side and there is no cheap
  client-side detection.
* **No ``code_execution`` (legacy).** ``code_toolset_all`` supersedes it and
  the two are mutually exclusive server-side. Only the newer form is emitted.
* **No workflow-fields path** (top-level ``model`` / ``response_instruction``).
  Those are mutually exclusive with LLM-orchestration fields server-side. This
  resource forces the newer path (``models``, ``instructions``,
  ``orchestration``); drop to ``client.agent.*`` if you need the legacy fields.
* **No ``experimental.VStages``.** ``workspace_mounts`` and ``stage_mounts``
  are the public mount fields. This client does not send the experimental object.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from .._request_options import RequestOptionsLike, with_sdk_operation
from ..errors import CortexAgentError
from ..streaming.parser import AgentEvent

if TYPE_CHECKING:
    from ..client import AsyncCortexAgentClient, CortexAgentClient
    from ..streaming.run_stream import AgentRunStream, AsyncAgentRunStream
    from ..views.agent_response import AgentResponseView
    from ..views.async_run import BackgroundRun

CodingAgentPermissionPolicy = Literal["always_allow", "always_ask"]

CodingAgentGitAuthMode = Literal["PREFERENCES", "DISABLED"]

#: The service rejects more git repositories than this per run.
MAX_GIT_REPOS = 5

CODE_TOOLSET_ALL = "code_toolset_all"
DEFAULT_TOOL_NAME = CODE_TOOLSET_ALL

#: Exactly one leading "/", then one or more non-"/" characters.
_TOP_LEVEL_PATH = re.compile(r"^/[^/]+$")

#: Fields this resource consumes and rewrites rather than forwarding as-is.
_CODING_AGENT_FIELDS = frozenset(
    {
        "permission_policy",
        "disabled_skills",
        "workspace_mounts",
        "stage_mounts",
        "stage_skills",
        "git_repos",
        "git_auth_mode",
        "tools",
        "tool_resources",
        "tool_name",
    }
)


class CodingAgentResource:
    """Coding-agent runs. Thin sugar over ``client.agent`` plus request expansion."""

    def __init__(self, client: CortexAgentClient, *, raw: bool = False) -> None:
        self._client = client
        self._raw = raw

    def stream(
        self,
        body: Any,
        *,
        options: RequestOptionsLike = None,
    ) -> AgentRunStream:
        """Streaming coding-agent run. Returns an ``AgentRunStream``.

        Args:
            body: A dict (or Pydantic model) with the usual run-request fields
                plus any of the coding-agent extras documented on
                :func:`expand_coding_agent_request`.
            options: Per-request overrides.

        Returns:
            A stream handle over the run's events; no request is sent until it is first consumed.
        """
        agent = self._client.agent.with_raw_response if self._raw else self._client.agent
        return agent.stream(
            expand_coding_agent_request(body),
            options=with_sdk_operation(options, "coding_agent.stream"),
        )

    def run(
        self,
        body: Any,
        *,
        options: RequestOptionsLike = None,
    ) -> Iterator[AgentEvent] | AgentResponseView | BackgroundRun | Any:
        """Coding-agent run, dispatching on ``stream`` / ``background`` in ``body``.

        Mirrors ``client.agent.run``:

        =================================  ======================================
        ``stream`` not ``False``           ``Iterator[AgentEvent]``
        ``stream=False``                   ``AgentResponseView``
        ``stream=False, background=True``  ``BackgroundRun``
        =================================  ======================================

        Args:
            body: A dict (or Pydantic model) with the usual run-request fields plus any of the coding-agent extras
                documented on :func:`expand_coding_agent_request`.
            options: Per-request overrides.

        Returns:
            An iterator of events, an ``AgentResponseView``, or a ``BackgroundRun`` handle, depending on ``stream``
            and ``background`` in ``body``. With ``with_raw_response`` the raw ``APIResponse`` is returned for
            non-streaming requests.
        """
        agent = self._client.agent.with_raw_response if self._raw else self._client.agent
        return agent.run(
            expand_coding_agent_request(body),
            options=with_sdk_operation(options, "coding_agent.run"),
        )

    @property
    def with_raw_response(self) -> CodingAgentResource:
        """The same resource, returning ``APIResponse`` instead of parsed bodies."""
        return CodingAgentResource(self._client, raw=True)


class AsyncCodingAgentResource:
    """Asyncio twin of :class:`CodingAgentResource`."""

    def __init__(self, client: AsyncCortexAgentClient, *, raw: bool = False) -> None:
        self._client = client
        self._raw = raw

    def stream(
        self,
        body: Any,
        *,
        options: RequestOptionsLike = None,
    ) -> AsyncAgentRunStream:
        """Streaming coding-agent run. Not a coroutine — the request is issued on
        first drain.

        Args:
            body: A dict (or Pydantic model) with the usual run-request fields plus any of the coding-agent extras
                documented on :func:`expand_coding_agent_request`.
            options: Per-request overrides.

        Returns:
            A stream handle over the run's events; no request is sent until it is first consumed.
        """
        agent = self._client.agent.with_raw_response if self._raw else self._client.agent
        return agent.stream(
            expand_coding_agent_request(body),
            options=with_sdk_operation(options, "coding_agent.stream"),
        )

    async def run(
        self,
        body: Any,
        *,
        options: RequestOptionsLike = None,
    ) -> Any:
        """Coding-agent run, dispatching on ``stream`` / ``background`` in ``body``.

        =================================  ======================================
        ``stream`` not ``False``           ``AsyncIterator[AgentEvent]``
        ``stream=False``                   ``AgentResponseView``
        ``stream=False, background=True``  ``AsyncBackgroundRun``
        =================================  ======================================

        Args:
            body: A dict (or Pydantic model) with the usual run-request fields plus any of the coding-agent extras
                documented on :func:`expand_coding_agent_request`.
            options: Per-request overrides.

        Returns:
            An async iterator of events, an ``AgentResponseView``, or an ``AsyncBackgroundRun`` handle, depending on
            ``stream`` and ``background`` in ``body``. With ``with_raw_response`` the raw ``APIResponse`` is returned
            for non-streaming requests.
        """
        agent = self._client.agent.with_raw_response if self._raw else self._client.agent
        return await agent.run(
            expand_coding_agent_request(body),
            options=with_sdk_operation(options, "coding_agent.run"),
        )

    @property
    def with_raw_response(self) -> AsyncCodingAgentResource:
        """The same resource, returning ``APIResponse`` instead of parsed bodies."""
        return AsyncCodingAgentResource(self._client, raw=True)


def expand_coding_agent_request(body: Any) -> dict[str, Any]:
    """Turn a coding-agent request into a plain agent run request.

    Recognized coding-agent fields, all optional:

    ``permission_policy``
        ``"always_allow"`` or ``"always_ask"`` — the permission model for
        destructive / high-risk commands. When omitted the server default
        applies (typically ``always_ask`` where prompting is enabled).

    ``disabled_skills``
        Names of bundled sandbox skills to hide from the LLM (e.g.
        ``["dashboard"]``). They are removed from the skill tool's description
        before the model sees it. Does **not** apply to individual sandbox tools
        such as ``bash`` or ``web_search``.

    ``workspace_mounts``
        Workspaces to mount into the sandbox, as
        ``[{"name": ..., "mount_path": ...}]``. ``name`` is a workspace FQN like
        ``USER$TEST_USER_238.PUBLIC.DEFAULT$`` and must be a WORKSPACE object
        with a live version — regular stages silently no-mount. ``mount_path``
        defaults to ``/workspace`` and must be directly under ``/``; nested
        paths fail silently server-side (no intermediate directories are
        created), so they are rejected here. Files persist across turns and
        threads, since workspace scope is user-level rather than thread-level.

    ``stage_mounts``
        Versioned stages and ordinary stages to mount, as
        ``[{"stage_name": ..., "is_vstage": ..., "vstage_namespace": ...,
        "mount_path": ..., "vstage_version": ..., "readonly": ...,
        "encryption_type": ...}]``. ``stage_name`` is a fully qualified
        Snowflake object name; quoted identifiers are preserved. ``is_vstage``
        is required because the name does not say which kind it is.
        ``vstage_namespace`` is required for a versioned stage. ``mount_path``
        must be directly under the sandbox root (for example ``/files``). Prefer ``workspace_mounts`` for a
        persistent writable Snowflake Workspace.

    ``stage_skills``
        Custom skills loaded from a Snowflake stage, as
        ``[{"name": ..., "path": "@DB.SCHEMA.STAGE/skills/my_skill"}]``.
        Requires the ``CORTEX_AGENT_ENABLE_COCO_STAGE_SKILL_MOUNTS`` account
        parameter; the server rejects the field otherwise.

    ``git_repos``
        Git repositories to mount in the sandbox, as ``[{"url": ..., "ref": ...,
        "integration_name": ..., "mount_path": ...}]`` (at most 5), sent as
        ``experimental.CodingAgent.GitRepos``, merged
        into any ``experimental`` you pass. ``url`` is an ``https`` remote without
        embedded credentials. ``ref`` defaults to ``main``. ``mount_path`` is an
        absolute, normalized path, required when ``/workspace`` is a workspace or
        stage mount. ``integration_name`` picks a Git integration instead of the
        run's selected credential. Requires the Git repository
        mounts feature to be enabled for your account; the service
        ignores the field otherwise. Commit and push happen in the sandbox with
        ``git`` / ``gh`` using the same credential.

    ``git_auth_mode``
        ``"PREFERENCES"`` (the user's saved Git credential; the default when
        ``git_repos`` is set) or ``"DISABLED"``. Sent as
        ``experimental.CodingAgent.GitAuthMode``.

    ``tools`` / ``tool_resources``
        Extra tools to expose **in addition to** the code toolset, and their
        resource blocks keyed by each tool's ``name``. Appended to (never
        substituted for) the code toolset, so passing ``tools`` does not remove
        the sandbox. A ``tool_resources`` key colliding with ``tool_name``
        overwrites the code toolset's own block.

    ``thinking_effort``
        Optional reasoning effort for the orchestration model: ``minimal``,
        ``low``, ``medium``, ``high``, ``xhigh``, or ``max``. Forwarded as the
        public ``thinking_effort`` field. When omitted, the service selects the
        model- and agent-appropriate default. ``instructions.system`` remains
        the only system-instruction field.

    ``tool_name``
        Must remain ``"code_toolset_all"``; the server resolves mounts by type.

    Exported for callers who want to combine helpers, or to inspect the exact
    wire payload before sending it.

    A ``CortexAgentError`` is raised when a workspace mount or stage skill is malformed.

    Args:
        body: The coding-agent run request, as a dict or Pydantic model. ``None`` is treated as an empty request.

    Returns:
        A new run-request dict with the coding-agent fields expanded into ``tools``, ``tool_resources`` and
        ``skills``; all other fields are passed through unchanged.
    """
    data = _to_dict(body)
    rest = {k: v for k, v in data.items() if k not in _CODING_AGENT_FIELDS}

    permission_policy = data.get("permission_policy")
    disabled_skills = data.get("disabled_skills")
    workspace_mounts = data.get("workspace_mounts")
    stage_mounts = data.get("stage_mounts")
    stage_skills = data.get("stage_skills")
    git_repos = data.get("git_repos")
    git_auth_mode = data.get("git_auth_mode")
    extra_tools = data.get("tools")
    extra_tool_resources = data.get("tool_resources")
    tool_name = data.get("tool_name")
    if tool_name is None:
        tool_name = DEFAULT_TOOL_NAME

    _records(workspace_mounts, "workspace_mounts")
    _records(stage_mounts, "stage_mounts")
    _records(stage_skills, "stage_skills")
    _validate_workspace_mounts(workspace_mounts)
    _validate_stage_mounts(stage_mounts)
    _validate_stage_skills(stage_skills)
    _validate_git_repos(git_repos)
    _validate_git_auth_mode(git_auth_mode)

    coding_agent_resources: dict[str, Any] = {}
    if permission_policy:
        coding_agent_resources["permission_policy"] = {"type": permission_policy}
    if disabled_skills:
        coding_agent_resources["disabled_skills"] = list(disabled_skills)
    if workspace_mounts:
        coding_agent_resources["workspace_mounts"] = [
            {
                "name": mount["name"],
                "type": "workspace",
                **({"mount_path": mount["mount_path"]} if mount.get("mount_path") is not None else {}),
            }
            for mount in workspace_mounts
        ]
    if stage_mounts:
        coding_agent_resources["stage_mounts"] = [_stage_mount_wire(mount) for mount in stage_mounts]

    # The code toolset is always injected first; caller-supplied tools follow.
    tools: list[Any] = [{"tool_spec": {"type": CODE_TOOLSET_ALL, "name": tool_name}}]
    if extra_tools:
        tools.extend(extra_tools)

    tool_resources: dict[str, Any] = {}
    if coding_agent_resources:
        tool_resources[tool_name] = coding_agent_resources
    if extra_tool_resources:
        tool_resources.update(extra_tool_resources)

    expanded: dict[str, Any] = {**rest, "tools": tools}
    if tool_resources:
        expanded["tool_resources"] = tool_resources
    experimental = _git_experimental(rest.get("experimental"), git_repos, git_auth_mode)
    if experimental is not None:
        expanded["experimental"] = experimental
    if stage_skills:
        expanded["skills"] = [
            {"name": skill["name"], "source": {"type": "STAGE", "path": skill["path"]}} for skill in stage_skills
        ]
    _validate_expanded_request(expanded)
    return expanded


def _validate_workspace_mounts(mounts: Any) -> None:
    if not mounts:
        return
    for i, mount in enumerate(mounts):
        if not isinstance(mount, Mapping):
            raise CortexAgentError(f"coding_agent: workspace_mounts[{i}] must be a mapping with a `name` key.")
        name = mount.get("name")
        if not isinstance(name, str) or not name.strip():
            raise CortexAgentError(
                f"coding_agent: workspace_mounts[{i}].name is empty. Expected a workspace "
                f'FQN like "USER$X.PUBLIC.DEFAULT$".'
            )
        mount_path = mount.get("mount_path")
        if mount_path is not None and not _is_top_level_path(mount_path):
            raise CortexAgentError(
                f"coding_agent: workspace_mounts[{i}].mount_path {mount_path!r} must be a "
                f'top-level path directly under "/" (e.g. "/workspace"). Nested paths fail '
                f"silently on the server, which does not create intermediate parent "
                f"directories."
            )


def _stage_mount_wire(mount: Mapping[str, Any]) -> dict[str, Any]:
    wire: dict[str, Any] = {
        "stage_name": mount["stage_name"],
        "is_vstage": mount["is_vstage"],
        "mount_path": mount["mount_path"],
    }
    for key in ("vstage_namespace", "vstage_version", "readonly", "encryption_type"):
        if mount.get(key) is not None:
            wire[key] = mount[key]
    return wire


def _validate_stage_mounts(mounts: Any) -> None:
    if not mounts:
        return
    for i, mount in enumerate(mounts):
        if not isinstance(mount, Mapping):
            raise CortexAgentError(f"coding_agent: stage_mounts[{i}] must be a mapping.")
        stage_name = mount.get("stage_name")
        if not isinstance(stage_name, str) or not stage_name.strip():
            raise CortexAgentError(f"coding_agent: stage_mounts[{i}].stage_name is empty.")
        mount_path = mount.get("mount_path")
        if not _is_top_level_path(mount_path):
            raise CortexAgentError(
                f'coding_agent: stage_mounts[{i}].mount_path must be a top-level path directly under "/".'
            )
        is_vstage = mount.get("is_vstage")
        if not isinstance(is_vstage, bool):
            raise CortexAgentError(f"coding_agent: stage_mounts[{i}].is_vstage is required.")
        namespace = mount.get("vstage_namespace")
        version = mount.get("vstage_version")
        if is_vstage and namespace not in ("workspace", "notebook", "streamlit", "agent"):
            raise CortexAgentError(
                f"coding_agent: stage_mounts[{i}].vstage_namespace is required when is_vstage is true."
            )
        if not is_vstage and (namespace is not None or version is not None):
            raise CortexAgentError(
                "coding_agent: stage_mounts"
                f"[{i}] cannot set vstage_namespace or vstage_version when is_vstage is false."
            )
        if is_vstage and mount.get("encryption_type") is not None:
            raise CortexAgentError(
                f"coding_agent: stage_mounts[{i}].encryption_type is only valid for an ordinary stage."
            )


def _validate_stage_skills(skills: Any) -> None:
    if not skills:
        return
    for i, skill in enumerate(skills):
        if not isinstance(skill, Mapping):
            raise CortexAgentError(f"coding_agent: stage_skills[{i}] must be a mapping with `name` and `path` keys.")
        name = skill.get("name")
        if not isinstance(name, str) or not name.strip():
            raise CortexAgentError(f"coding_agent: stage_skills[{i}].name is empty.")
        path = skill.get("path")
        if not isinstance(path, str) or not path.startswith("@") or len(path) < 2:
            raise CortexAgentError(
                f"coding_agent: stage_skills[{i}].path {path!r} must be a stage path starting "
                f'with "@" (e.g. "@DB.SCHEMA.STAGE/skills/my_skill").'
            )


def _is_top_level_path(path: Any) -> bool:
    return (
        isinstance(path, str)
        and bool(_TOP_LEVEL_PATH.fullmatch(path))
        and path not in ("/.", "/..")
        and "\\" not in path
        and not any(ord(char) < 32 or ord(char) == 127 for char in path)
    )


def _records(value: Any, field: str) -> list[Mapping[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, Mapping) for item in value):
        raise CortexAgentError(f"coding_agent: {field} must be an array; each entry must be a mapping.")
    return value


def _validate_expanded_request(body: dict[str, Any]) -> None:
    resource_keys: set[str] = set()
    for tool in _records(body.get("tools"), "tools"):
        spec = tool.get("tool_spec", {})
        if not isinstance(spec, Mapping):
            raise CortexAgentError("coding_agent: tool_spec must be a mapping.")
        if spec.get("type") == "code_execution":
            raise CortexAgentError("coding_agent: retired sandbox tools are unsupported.")
        if spec.get("type") == CODE_TOOLSET_ALL:
            name = spec.get("name")
            if not isinstance(name, str) or not name.strip():
                raise CortexAgentError("coding_agent: sandbox tool name must be a non-empty string.")
            resource_keys.add(name)
    paths: set[str] = set()
    for key in resource_keys:
        resources = body.get("tool_resources", {}).get(key, {})
        if not isinstance(resources, Mapping):
            raise CortexAgentError("coding_agent: sandbox tool resources must be a mapping.")
        workspaces = _records(resources.get("workspace_mounts"), "workspace_mounts")
        stages = _records(resources.get("stage_mounts"), "stage_mounts")
        normalized_workspaces = [
            {**mount, "mount_path": mount["mount_path"].strip() or None}
            if isinstance(mount.get("mount_path"), str)
            else mount
            for mount in workspaces
        ]
        _validate_workspace_mounts(normalized_workspaces)
        _validate_stage_mounts(stages)
        for mount in workspaces:
            namespace = mount.get("type")
            if namespace is None:
                namespace = "workspace"
            if isinstance(namespace, str):
                namespace = namespace.strip() or "workspace"
            if namespace not in ("workspace", "notebook", "streamlit", "agent"):
                raise CortexAgentError("coding_agent: unsupported workspace mount type.")
        for mount in [*normalized_workspaces, *stages]:
            path = mount.get("mount_path")
            if path is None:
                path = "/workspace"
            if not _is_top_level_path(path):
                raise CortexAgentError('coding_agent: mount_path must be a top-level path directly under "/".')
            if path in paths:
                raise CortexAgentError("coding_agent: mount paths must not overlap.")
            paths.add(path)
        for stage in stages:
            if "readonly" in stage and not isinstance(stage["readonly"], bool):
                raise CortexAgentError("coding_agent: readonly must be boolean.")
            if "encryption_type" in stage and stage["encryption_type"] not in (
                "auto",
                "sse",
                "cse",
            ):
                raise CortexAgentError("coding_agent: unsupported encryption_type.")
            if "vstage_version" in stage and (
                not isinstance(stage["vstage_version"], str) or not stage["vstage_version"].strip()
            ):
                raise CortexAgentError("coding_agent: vstage_version must be a non-empty string.")
    for skill in _records(body.get("skills"), "skills"):
        source = skill.get("source", {})
        if not isinstance(source, Mapping):
            raise CortexAgentError("coding_agent: skill source must be a mapping.")
        if source.get("type") == "STAGE":
            _validate_stage_skills([{"name": skill.get("name"), "path": source.get("path")}])


def _validate_git_repos(repos: Any) -> None:
    if not repos:
        return
    if len(repos) > MAX_GIT_REPOS:
        raise CortexAgentError(
            f"coding_agent: git_repos has {len(repos)} entries; at most {MAX_GIT_REPOS} are allowed."
        )
    mount_paths: set[str] = set()
    for i, repo in enumerate(repos):
        if not isinstance(repo, Mapping):
            raise CortexAgentError(f"coding_agent: git_repos[{i}] must be a mapping with a `url` key.")
        url = repo.get("url")
        try:
            parts = urlsplit(url) if isinstance(url, str) else None
            host = parts.hostname if parts else None
        except ValueError:
            parts, host = None, None
        if parts is None or parts.scheme.lower() != "https" or not host:
            raise CortexAgentError(
                f"coding_agent: git_repos[{i}].url {url!r} must be an https URL "
                f'(e.g. "https://github.com/org/repo").'
            )
        if parts.username or parts.password:
            raise CortexAgentError(
                f"coding_agent: git_repos[{i}].url must not embed credentials; "
                f"use git_auth_mode or integration_name."
            )
        mount_path = repo.get("mount_path")
        if mount_path is not None:
            if (
                not isinstance(mount_path, str)
                or not posixpath.isabs(mount_path)
                or mount_path == "/"
                or posixpath.normpath(mount_path) != mount_path
            ):
                raise CortexAgentError(
                    f"coding_agent: git_repos[{i}].mount_path {mount_path!r} must be an "
                    f'absolute, normalized path other than "/".'
                )
            if mount_path in mount_paths:
                raise CortexAgentError(
                    f"coding_agent: git_repos[{i}].mount_path {mount_path!r} is used by another repo."
                )
            mount_paths.add(mount_path)


def _validate_git_auth_mode(mode: Any) -> None:
    if mode is not None and mode not in ("PREFERENCES", "DISABLED"):
        raise CortexAgentError(f'coding_agent: git_auth_mode {mode!r} must be "PREFERENCES" or "DISABLED".')


def _git_experimental(existing: Any, git_repos: Any, git_auth_mode: Any) -> dict[str, Any] | None:
    """Merge git options into the caller's ``experimental``, keeping its other keys."""
    if not git_repos and git_auth_mode is None:
        result: dict[str, Any] | None = existing
        return result
    base = dict(existing or {})
    coding_agent = dict(base.get("CodingAgent") or {})
    coding_agent["GitAuthMode"] = git_auth_mode or coding_agent.get("GitAuthMode") or "PREFERENCES"
    if git_repos:
        coding_agent["GitRepos"] = [
            {
                "Url": repo["url"],
                **{
                    wire: repo[key]
                    for key, wire in (
                        ("ref", "Ref"),
                        ("integration_name", "IntegrationName"),
                        ("mount_path", "MountPath"),
                    )
                    if repo.get(key) is not None
                },
            }
            for repo in git_repos
        ]
    base["CodingAgent"] = coding_agent
    return base


def _to_dict(body: Any) -> dict[str, Any]:
    from pydantic import BaseModel

    if isinstance(body, BaseModel):
        return body.model_dump(mode="json", exclude_none=True, by_alias=True)
    if body is None:
        return {}
    return dict(body)


__all__ = [
    "CODE_TOOLSET_ALL",
    "AsyncCodingAgentResource",
    "CodingAgentGitAuthMode",
    "CodingAgentPermissionPolicy",
    "CodingAgentResource",
    "expand_coding_agent_request",
]
