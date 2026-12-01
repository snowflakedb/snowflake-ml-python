"""``expand_coding_agent_request`` — the flat-to-wire-shape rewrite plus validation."""

from __future__ import annotations

from typing import Any

from absl.testing import absltest, parameterized
from cortex_agent_test_support import CortexAgentTestCase

from snowflake.cortex.agents import CortexAgentError
from snowflake.cortex.agents.api import expand_coding_agent_request

BASE_MESSAGES = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]


def expand(**extra: object) -> dict[str, Any]:
    return expand_coding_agent_request({"messages": BASE_MESSAGES, **extra})


class TestDefaultToolName(CortexAgentTestCase):
    def test_defaults_the_tool_name_to_code_toolset_all(self) -> None:
        request = expand()
        self.assertEqual(
            request["tools"],
            [{"tool_spec": {"type": "code_toolset_all", "name": "code_toolset_all"}}],
        )
        self.assertNotIn("tool_resources", request)

    def test_preserves_renamed_sandbox_tools(self) -> None:
        self.assertEqual(expand(tool_name="my_code_tool")["tools"][0]["tool_spec"]["name"], "my_code_tool")

    def test_none_tool_name_uses_default(self) -> None:
        self.assertEqual(expand(tool_name=None)["tools"][0]["tool_spec"]["name"], "code_toolset_all")

    def test_the_tool_name_field_is_not_forwarded_to_the_wire(self) -> None:
        self.assertNotIn("tool_name", expand(tool_name="code_toolset_all"))


class TestPermissionPolicy(CortexAgentTestCase):
    @parameterized.parameters("always_allow", "always_ask")  # type: ignore[misc]
    def test_wraps_the_policy_in_a_type_object(self, policy: str) -> None:
        request = expand(permission_policy=policy)
        self.assertEqual(request["tool_resources"], {"code_toolset_all": {"permission_policy": {"type": policy}}})


class TestDisabledSkills(CortexAgentTestCase):
    def test_emits_disabled_skills_when_non_empty(self) -> None:
        request = expand(disabled_skills=["dashboard", "data-cleanrooms"])
        self.assertEqual(
            request["tool_resources"],
            {"code_toolset_all": {"disabled_skills": ["dashboard", "data-cleanrooms"]}},
        )

    def test_omits_the_field_when_empty(self) -> None:
        self.assertNotIn("tool_resources", expand(disabled_skills=[]))


class TestWorkspaceMounts(CortexAgentTestCase):
    def test_adds_the_workspace_type_and_passes_mount_path_through(self) -> None:
        request = expand(
            workspace_mounts=[
                {"name": "USER$X.PUBLIC.DEFAULT$"},
                {"name": "DB.PUBLIC.MY_WS", "mount_path": "/project"},
            ]
        )
        self.assertEqual(
            request["tool_resources"],
            {
                "code_toolset_all": {
                    "workspace_mounts": [
                        {"name": "USER$X.PUBLIC.DEFAULT$", "type": "workspace"},
                        {"name": "DB.PUBLIC.MY_WS", "type": "workspace", "mount_path": "/project"},
                    ]
                }
            },
        )

    def test_rejects_a_nested_mount_path_before_hitting_the_wire(self) -> None:
        with self.assertRaisesRegex(CortexAgentError, "top-level path"):
            expand(workspace_mounts=[{"name": "USER$X.PUBLIC.DEFAULT$", "mount_path": "/workspace/nested"}])

    @parameterized.parameters("", "   ")  # type: ignore[misc]
    def test_rejects_an_empty_or_whitespace_only_workspace_name(self, name: str) -> None:
        with self.assertRaisesRegex(CortexAgentError, "name is empty"):
            expand(workspace_mounts=[{"name": name}])

    def test_rejects_a_non_mapping_mount(self) -> None:
        with self.assertRaisesRegex(CortexAgentError, "must be a mapping"):
            expand(workspace_mounts=["USER$X.PUBLIC.DEFAULT$"])

    def test_omits_the_field_when_empty(self) -> None:
        self.assertNotIn("tool_resources", expand(workspace_mounts=[]))


class TestStageSkills(CortexAgentTestCase):
    def test_emits_a_top_level_skills_list_with_a_stage_source(self) -> None:
        request = expand(stage_skills=[{"name": "probe", "path": "@DB.SCHEMA.STAGE/skills/probe"}])
        self.assertEqual(
            request["skills"],
            [
                {
                    "name": "probe",
                    "source": {"type": "STAGE", "path": "@DB.SCHEMA.STAGE/skills/probe"},
                }
            ],
        )

    def test_rejects_a_stage_path_missing_the_at_prefix(self) -> None:
        with self.assertRaisesRegex(CortexAgentError, 'starting with "@"'):
            expand(stage_skills=[{"name": "probe", "path": "DB.SCHEMA.STAGE/skills/probe"}])

    def test_rejects_an_empty_stage_skill_name(self) -> None:
        with self.assertRaisesRegex(CortexAgentError, "name is empty"):
            expand(stage_skills=[{"name": "", "path": "@DB.SCHEMA.STAGE/skills/probe"}])

    def test_omits_skills_when_empty(self) -> None:
        self.assertNotIn("skills", expand(stage_skills=[]))


class TestComposition(CortexAgentTestCase):
    def test_appends_extra_tools_after_the_code_toolset(self) -> None:
        request = expand(tools=[{"tool_spec": {"type": "cortex_search", "name": "wiki"}}])
        self.assertEqual(
            request["tools"],
            [
                {"tool_spec": {"type": "code_toolset_all", "name": "code_toolset_all"}},
                {"tool_spec": {"type": "cortex_search", "name": "wiki"}},
            ],
        )

    def test_merges_extra_tool_resources_alongside_the_code_toolset_entry(self) -> None:
        request = expand(
            permission_policy="always_allow",
            tool_resources={"wiki": {"max_results": 3}},
        )
        self.assertEqual(
            request["tool_resources"],
            {
                "code_toolset_all": {"permission_policy": {"type": "always_allow"}},
                "wiki": {"max_results": 3},
            },
        )

    def test_a_colliding_tool_resources_key_overrides_the_code_toolset_block(self) -> None:
        request = expand(
            permission_policy="always_allow",
            tool_resources={"code_toolset_all": {"disabled_skills": ["x"]}},
        )
        self.assertEqual(request["tool_resources"]["code_toolset_all"], {"disabled_skills": ["x"]})

    def test_forwards_thinking_effort_and_system_instructions(self) -> None:
        request = expand(
            thinking_effort="high",
            instructions={"system": "Prioritize correctness. Report tests run."},
        )
        self.assertEqual(request["thinking_effort"], "high")
        self.assertEqual(request["instructions"], {"system": "Prioritize correctness. Report tests run."})
        self.assertEqual(
            request["tools"],
            [{"tool_spec": {"type": "code_toolset_all", "name": "code_toolset_all"}}],
        )

    def test_forwards_passthrough_fields_unchanged(self) -> None:
        request = expand(
            models={"orchestration": "claude-sonnet-4-5"},
            instructions={"system": "be a pirate"},
            thread_id=42,
            parent_message_id=7,
        )
        self.assertEqual(request["models"], {"orchestration": "claude-sonnet-4-5"})
        self.assertEqual(request["instructions"], {"system": "be a pirate"})
        self.assertEqual(request["thread_id"], 42)
        self.assertEqual(request["parent_message_id"], 7)
        self.assertEqual(request["messages"], BASE_MESSAGES)

    def test_combines_every_coding_agent_field_at_once(self) -> None:
        request = expand(
            permission_policy="always_ask",
            disabled_skills=["dashboard"],
            workspace_mounts=[{"name": "DB.PUBLIC.WS", "mount_path": "/workspace"}],
            stage_skills=[{"name": "probe", "path": "@DB.S.ST/skills/probe"}],
        )
        resources = request["tool_resources"]["code_toolset_all"]
        self.assertEqual(resources["permission_policy"], {"type": "always_ask"})
        self.assertEqual(resources["disabled_skills"], ["dashboard"])
        self.assertEqual(resources["workspace_mounts"][0]["mount_path"], "/workspace")
        self.assertEqual(request["skills"][0]["name"], "probe")

    def test_accepts_a_none_body(self) -> None:
        request = expand_coding_agent_request(None)
        self.assertEqual(request["tools"][0]["tool_spec"]["type"], "code_toolset_all")


class TestStageMounts(CortexAgentTestCase):
    def test_serializes_stage_mounts_under_the_tool_name(self) -> None:
        request = expand(
            stage_mounts=[
                {
                    "stage_name": 'DB.SCHEMA."MY.STAGE"',
                    "is_vstage": True,
                    "vstage_namespace": "notebook",
                    "vstage_version": "live",
                    "mount_path": "/notebooks",
                    "readonly": True,
                }
            ],
        )
        self.assertEqual(request["tools"][0]["tool_spec"]["name"], "code_toolset_all")
        self.assertEqual(
            request["tool_resources"]["code_toolset_all"]["stage_mounts"],
            [
                {
                    "stage_name": 'DB.SCHEMA."MY.STAGE"',
                    "is_vstage": True,
                    "vstage_namespace": "notebook",
                    "vstage_version": "live",
                    "mount_path": "/notebooks",
                    "readonly": True,
                }
            ],
        )

    def test_rejects_vstage_fields_on_an_ordinary_stage(self) -> None:
        with self.assertRaises(CortexAgentError):
            expand(
                stage_mounts=[
                    {
                        "stage_name": "DB.SCHEMA.FILES",
                        "is_vstage": False,
                        "vstage_version": "live",
                        "mount_path": "/mnt/files",
                    }
                ]
            )


class TestRawToolResources(CortexAgentTestCase):
    @parameterized.parameters(  # type: ignore[misc]
        ({"stage_name": ""},),
        ({"mount_path": "relative"},),
        ({"mount_path": "/files/nested"},),
        ({"is_vstage": "false"},),
        ({"is_vstage": True},),
        ({"vstage_namespace": "workspace"},),
        ({"vstage_version": "live"},),
        ({"readonly": "yes"},),
        ({"encryption_type": "unknown"},),
    )
    def test_rejects_invalid_raw_stage_mounts(self, invalid: dict[str, Any]) -> None:
        mount = {"stage_name": "DB.S.ST", "is_vstage": False, "mount_path": "/files", **invalid}
        with self.assertRaises(CortexAgentError):
            expand(tool_resources={"code_toolset_all": {"stage_mounts": [mount]}})

    def test_rejects_overlapping_mounts(self) -> None:
        with self.assertRaisesRegex(CortexAgentError, "overlap"):
            expand(
                tool_resources={
                    "code_toolset_all": {
                        "workspace_mounts": [{"name": "DB.S.W", "type": "workspace"}],
                        "stage_mounts": [
                            {
                                "stage_name": "DB.S.ST",
                                "is_vstage": False,
                                "mount_path": "/workspace",
                            }
                        ],
                    }
                }
            )

    @parameterized.parameters(  # type: ignore[misc]
        ({"type": "code_execution", "name": "legacy"},),
    )
    def test_rejects_retired_extra_tools(self, spec: dict[str, Any]) -> None:
        with self.assertRaises(CortexAgentError):
            expand(tools=[{"tool_spec": spec}])

    def test_rejects_raw_workspace_and_stage_skills(self) -> None:
        with self.assertRaises(CortexAgentError):
            expand(tool_resources={"code_toolset_all": {"workspace_mounts": [{"name": "", "type": "workspace"}]}})
        with self.assertRaises(CortexAgentError):
            expand(skills=[{"name": "", "source": {"type": "STAGE", "path": "relative"}}])

    @parameterized.parameters(None, "", "  ", "workspace", "notebook", "streamlit", "agent")  # type: ignore[misc]
    def test_accepts_raw_workspace_namespaces(self, namespace: str | None) -> None:
        mount = {"name": "DB.S.W", "mount_path": "/project", "type": namespace}
        resources = {"code_toolset_all": {"workspace_mounts": [mount]}}
        self.assertEqual(expand(tool_resources=resources)["tool_resources"], resources)

    @parameterized.parameters(False, True)  # type: ignore[misc]
    def test_validates_renamed_tool_resources(self, extra: bool) -> None:
        options: dict[str, Any] = (
            {"tools": [{"tool_spec": {"type": "code_toolset_all", "name": "custom"}}]}
            if extra
            else {"tool_name": "custom"}
        )
        mount = {"stage_name": "DB.S.ST", "is_vstage": False, "mount_path": "/files"}
        resources = {"custom": {"stage_mounts": [mount]}}
        self.assertEqual(expand(**options, tool_resources=resources)["tool_resources"], resources)
        for invalid in [{"mount_path": "/files/nested"}, {"readonly": "yes"}, {"stage_name": ""}]:
            with self.assertRaises(CortexAgentError):
                expand(**options, tool_resources={"custom": {"stage_mounts": [{**mount, **invalid}]}})

    def test_rejects_collisions_across_sandbox_tools(self) -> None:
        with self.assertRaisesRegex(CortexAgentError, "overlap"):
            expand(
                workspace_mounts=[{"name": "DB.S.W"}],
                tools=[{"tool_spec": {"type": "code_toolset_all", "name": "custom"}}],
                tool_resources={"custom": {"workspace_mounts": [{"name": "DB.S.OTHER", "type": "notebook"}]}},
            )

    @parameterized.parameters("", "  ", "/project", " /project ")  # type: ignore[misc]
    def test_accepts_server_workspace_path_defaults(self, mount_path: str) -> None:
        expand(
            tool_name="custom",
            tool_resources={"custom": {"workspace_mounts": [{"name": "DB.S.W", "mount_path": mount_path}]}},
        )

    @parameterized.parameters(  # type: ignore[misc]
        ({"type": "unknown"},),
        ({"type": 42},),
        ({"name": ""},),
        ({"mount_path": "/nested/path"},),
    )
    def test_rejects_malformed_renamed_workspaces(self, invalid: dict[str, Any]) -> None:
        with self.assertRaises(CortexAgentError):
            expand(
                tool_name="custom",
                tool_resources={
                    "custom": {"workspace_mounts": [{"name": "DB.S.W", "mount_path": "/project", **invalid}]}
                },
            )

    def test_replacement_validates_final_mounts_not_discarded_helper_collisions(self) -> None:
        resources = {"code_toolset_all": {"workspace_mounts": [{"name": "DB.S.FINAL", "type": "workspace"}]}}
        self.assertEqual(
            expand(workspace_mounts=[{"name": "DB.S.A"}, {"name": "DB.S.B"}], tool_resources=resources)[
                "tool_resources"
            ],
            resources,
        )
        with self.assertRaisesRegex(CortexAgentError, "overlap"):
            expand(workspace_mounts=[{"name": "DB.S.A"}, {"name": "DB.S.B"}])


class TestGitRepos(CortexAgentTestCase):
    def test_maps_repos_and_defaults_auth_mode(self) -> None:
        request = expand(
            git_repos=[
                {"url": "https://github.com/org/repo", "ref": "dev", "mount_path": "/repos/repo"},
                {"url": "https://github.com/org/other", "integration_name": "MY_GH"},
            ]
        )
        self.assertEqual(
            request["experimental"],
            {
                "CodingAgent": {
                    "GitAuthMode": "PREFERENCES",
                    "GitRepos": [
                        {"Url": "https://github.com/org/repo", "Ref": "dev", "MountPath": "/repos/repo"},
                        {"Url": "https://github.com/org/other", "IntegrationName": "MY_GH"},
                    ],
                }
            },
        )
        self.assertNotIn("git_repos", request)

    def test_leaves_experimental_alone_without_git_options(self) -> None:
        self.assertNotIn("experimental", expand())

    @parameterized.parameters(  # type: ignore[misc]
        ([{"url": "http://github.com/o/r"}],),
        ([{"url": "git@github.com:o/r.git"}],),
        ([{"url": "https://tok@github.com/o/r"}],),
        ([{"url": "https://github.com/o/r", "mount_path": "repos/r"}],),
        ([{"url": "https://github.com/o/r", "mount_path": "/"}],),
        ([{"url": "https://github.com/o/r", "mount_path": "/a/../b"}],),
        (
            [
                {"url": "https://github.com/o/a", "mount_path": "/r"},
                {"url": "https://github.com/o/b", "mount_path": "/r"},
            ],
        ),
        ([{"url": f"https://github.com/o/r{i}"} for i in range(6)],),
    )
    def test_rejects_invalid_repos(self, repos: list[dict[str, str]]) -> None:
        with self.assertRaises(CortexAgentError):
            expand(git_repos=repos)

    def test_rejects_unknown_auth_mode(self) -> None:
        with self.assertRaises(CortexAgentError):
            expand(git_auth_mode="ALWAYS")

    def test_keeps_explicit_experimental_mode_when_option_omitted(self) -> None:
        request = expand(
            experimental={"CodingAgent": {"GitAuthMode": "DISABLED"}},
            git_repos=[{"url": "https://github.com/org/repo", "integration_name": "MY_GH"}],
        )
        self.assertEqual(request["experimental"]["CodingAgent"]["GitAuthMode"], "DISABLED")

    def test_top_level_auth_mode_wins(self) -> None:
        request = expand(
            experimental={"CodingAgent": {"GitAuthMode": "DISABLED"}},
            git_repos=[{"url": "https://github.com/org/repo"}],
            git_auth_mode="PREFERENCES",
        )
        self.assertEqual(request["experimental"]["CodingAgent"]["GitAuthMode"], "PREFERENCES")


if __name__ == "__main__":
    absltest.main()
