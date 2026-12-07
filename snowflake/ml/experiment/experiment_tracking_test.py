import json
import os
import sys
import types
import warnings
from io import StringIO
from unittest.mock import MagicMock, patch
from urllib.parse import quote

from absl.testing import absltest

from snowflake.ml._internal.utils import sql_identifier
from snowflake.ml.experiment import (
    _entities as entities,
    _logging as experiment_logging,
    _source_info as source_info,
    experiment_tracking,
)
from snowflake.ml.experiment._client import artifact
from snowflake.ml.experiment._entities import run_metadata
from snowflake.snowpark import exceptions, session


class ExperimentTrackingTest(absltest.TestCase):
    def setUp(self) -> None:
        # Create a mock Snowpark session
        self.mock_session = MagicMock(spec=session.Session)

        # Set up mock return values for session methods
        self.mock_session.get_current_database.return_value = "TEST_DB"
        self.mock_session.get_current_schema.return_value = "TEST_SCHEMA"

        # Create a patcher for the ExperimentTrackingSQLClient
        self.sql_client_patcher = patch(
            "snowflake.ml.experiment.experiment_tracking.sql_client.ExperimentTrackingSQLClient"
        )
        self.mock_sql_client_class = self.sql_client_patcher.start()
        self.mock_sql_client = MagicMock()
        self.mock_sql_client_class.return_value = self.mock_sql_client
        self.mock_sql_client.show_runs_in_experiment.return_value = []

        # Create a patcher for the Registry
        self.registry_patcher = patch("snowflake.ml.experiment.experiment_tracking.registry.Registry")
        self.mock_registry_class = self.registry_patcher.start()
        self.mock_registry = MagicMock()
        self.mock_registry_class.return_value = self.mock_registry

        experiment_tracking.ExperimentTracking._instance = None  # Reset singleton for test
        experiment_logging.ExperimentLogger.OUTPUT_DIRECTORY = "/tmp/experiment_tracking"

    def tearDown(self) -> None:
        self.sql_client_patcher.stop()
        self.registry_patcher.stop()

    def test_singleton(self) -> None:
        """Test that ExperimentTracking is a singleton class, and that re-initialization is logged, not warned."""
        exp1 = experiment_tracking.ExperimentTracking(session=self.mock_session)
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            with self.assertLogs(experiment_tracking.logger, level="INFO") as logs:
                exp2 = experiment_tracking.ExperimentTracking(session=self.mock_session)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("ExperimentTracking is a singleton class", logs.output[0])
        self.assertEqual(len(caught_warnings), 0)
        self.assertIs(exp1, exp2)

    def test_init(self) -> None:
        """Test all initialization scenarios."""
        # Test with default parameters
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        self.assertEqual(exp._database_name.identifier(), "TEST_DB")
        self.assertEqual(exp._schema_name.identifier(), "TEST_SCHEMA")

        experiment_tracking.ExperimentTracking._instance = None  # Reset singleton for test

        # Test with custom parameters
        exp = experiment_tracking.ExperimentTracking(
            session=self.mock_session, database_name="CUSTOM_DB", schema_name="CUSTOM_SCHEMA"
        )
        self.assertEqual(exp._database_name.identifier(), "CUSTOM_DB")
        self.assertEqual(exp._schema_name.identifier(), "CUSTOM_SCHEMA")

        experiment_tracking.ExperimentTracking._instance = None  # Reset singleton for test

        # Test with no schema, should use PUBLIC schema
        self.mock_session.get_current_schema.return_value = None
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        self.assertEqual(exp._schema_name.identifier(), "PUBLIC")

        experiment_tracking.ExperimentTracking._instance = None  # Reset singleton for test

        # Test with no database, should raise ValueError
        self.mock_session.get_current_database.return_value = None
        with self.assertRaises(ValueError):
            experiment_tracking.ExperimentTracking(session=self.mock_session)

    def test_set_experiment(self) -> None:
        """Test setting an experiment"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        experiment = exp.set_experiment("TEST_EXPERIMENT")

        # Verify SQL client was called to create the experiment
        self.mock_sql_client.create_experiment.assert_called_once()
        call_args = self.mock_sql_client.create_experiment.call_args[1]
        self.assertEqual(call_args["experiment_name"].identifier(), "TEST_EXPERIMENT")
        self.assertTrue(call_args["creation_mode"].if_not_exists)

        # Verify experiment object properties
        self.assertIsInstance(experiment, entities.Experiment)
        self.assertEqual(experiment.name.identifier(), "TEST_EXPERIMENT")

        # Verify the experiment is stored in the tracking context
        self.assertEqual(exp._experiment, experiment)

        # Setting the same experiment name with the same database and schema should keep the existing experiment
        # object, but still (re-)create idempotently so an experiment deleted out-of-band is restored.
        self.mock_sql_client.reset_mock()
        experiment2 = exp.set_experiment("TEST_EXPERIMENT")
        self.mock_sql_client.create_experiment.assert_called_once()
        self.assertIs(experiment, experiment2)

        # Setting the database_name without schema_name should use the "PUBLIC" schema
        self.mock_sql_client.reset_mock()
        experiment3 = exp.set_experiment("TEST_EXPERIMENT", database_name="NEW_DB")
        self.mock_sql_client.create_experiment.assert_called_once()
        self.assertEqual(exp._database_name.identifier(), "NEW_DB")
        self.assertEqual(exp._schema_name.identifier(), "PUBLIC")
        self.assertIsNot(experiment2, exp._experiment)
        self.assertIs(experiment3, exp._experiment)

        # Setting the same experiment name with different database or schema should create a new experiment
        self.mock_sql_client.reset_mock()
        experiment4 = exp.set_experiment("TEST_EXPERIMENT", database_name="NEW_DB", schema_name="NEW_SCHEMA")
        self.mock_sql_client.create_experiment.assert_called_once()
        self.assertIsNot(experiment3, exp._experiment)
        self.assertIs(experiment4, exp._experiment)

    def test_delete_experiment(self) -> None:
        """Test deleting an experiment."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        experiment = exp.set_experiment("TEST_EXPERIMENT")
        self.assertIs(experiment, exp._experiment)
        exp.delete_experiment("TEST_EXPERIMENT")
        self.assertIsNone(exp._experiment)

        # Verify SQL client was called to delete the experiment
        self.mock_sql_client.drop_experiment.assert_called_once()
        call_args = self.mock_sql_client.drop_experiment.call_args[1]
        self.assertEqual(call_args["database_name"].identifier(), "TEST_DB")
        self.assertEqual(call_args["schema_name"].identifier(), "TEST_SCHEMA")
        self.assertEqual(call_args["experiment_name"].identifier(), "TEST_EXPERIMENT")

        # Setting the database_name without schema_name should raise error
        with self.assertRaises(ValueError) as context:
            exp.delete_experiment("TEST_EXPERIMENT", database_name="NEW_DB")
        self.assertIn(
            "If one of database_name and schema_name is specified, the other one must also be specified.",
            str(context.exception),
        )

        # Test deleting the experiment with different database or schema
        self.mock_sql_client.reset_mock()
        exp.delete_experiment("TEST_EXPERIMENT", database_name="NEW_DB", schema_name="NEW_SCHEMA")
        self.mock_sql_client.drop_experiment.assert_called_once()
        call_args = self.mock_sql_client.drop_experiment.call_args[1]
        self.assertEqual(call_args["database_name"].identifier(), "NEW_DB")
        self.assertEqual(call_args["schema_name"].identifier(), "NEW_SCHEMA")
        self.assertEqual(call_args["experiment_name"].identifier(), "TEST_EXPERIMENT")

    def test_start_run(self) -> None:
        """Test starting a run with a specific name"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)

        # Set up existing experiment
        experiment = exp.set_experiment("TEST_EXPERIMENT")

        # Start a run with specific name
        run = exp.start_run("TEST_RUN")

        # Verify SQL client was called to add the run
        self.mock_sql_client.add_run.assert_called_once()
        call_args = self.mock_sql_client.add_run.call_args[1]
        self.assertEqual(call_args["experiment_name"], experiment.name)
        self.assertEqual(call_args["run_name"].identifier(), "TEST_RUN")
        # Capture is on by default; assert start_run forwards whatever collect()
        # resolves here (env-dependent, so compared self-referentially).
        expected = source_info.SourceInfo.collect()
        expected_json = None if expected.is_empty() else json.dumps(expected.to_json_dict())
        self.assertEqual(call_args["source_info"], expected_json)

        # Verify Run object properties
        self.assertIsInstance(run, entities.Run)
        self.assertEqual(run.name.identifier(), "TEST_RUN")

        # Verify the run is stored in the tracking context
        self.assertEqual(exp._run, run)

    def test_start_run_replaces_active_run(self) -> None:
        """Starting a run while another is active replaces it and leaves the previous run running."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        previous_run = exp.start_run("TEST_RUN")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run = exp.start_run("TEST_RUN_2")

        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, RuntimeWarning)
        self.assertEqual(
            "Active run TEST_RUN is being replaced and will remain running.",
            str(caught[0].message),
        )
        self.assertEqual(run.name.identifier(), "TEST_RUN_2")
        self.assertIs(exp._run, run)
        self.assertIsNot(exp._run, previous_run)
        self.assertEqual(self.mock_sql_client.add_run.call_count, 2)
        self.mock_sql_client.commit_run.assert_not_called()
        self.mock_sql_client.modify_run_set_status.assert_not_called()

    def test_start_run_replacing_active_run_restarts_live_logging(self) -> None:
        """Replacing the active run closes the previous run's logging before the new run's logging starts."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        exp.start_run("TEST_RUN")
        call_order = MagicMock()

        with patch.object(exp, "_unpatch_stdout_and_stderr", call_order.unpatch), patch.object(
            exp, "_patch_stdout_and_stderr", call_order.patch
        ), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exp.start_run("TEST_RUN_2")

        self.assertEqual(["unpatch", "patch"], [call[0] for call in call_order.mock_calls])

    def test_start_run_replace_active_run_warnings_as_errors(self) -> None:
        """With warnings_as_errors, an active run blocks start_run and stays active."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session, warnings_as_errors=True)
        exp.set_experiment("TEST_EXPERIMENT")
        previous_run = exp.start_run("TEST_RUN")

        with self.assertRaises(RuntimeWarning) as ctx:
            exp.start_run("TEST_RUN_2")
        self.assertEqual(
            "Active run TEST_RUN is being replaced and will remain running.",
            str(ctx.exception),
        )
        self.assertIs(exp._run, previous_run)
        self.mock_sql_client.add_run.assert_called_once()

    @patch("snowflake.ml.experiment.experiment_tracking.source_info.SourceInfo.collect", autospec=True)
    def test_start_run_does_not_collect_source_info_when_disabled(self, mock_collect: MagicMock) -> None:
        """With capture_source_info=False, collect() is never called."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session, capture_source_info=False)
        exp.set_experiment("TEST_EXPERIMENT")

        exp.start_run("TEST_RUN")

        mock_collect.assert_not_called()
        self.assertIsNone(self.mock_sql_client.add_run.call_args[1]["source_info"])

    def test_capture_source_info_is_updated_on_singleton_reconstruction(self) -> None:
        """Re-constructing the singleton updates capture_source_info even though the instance is reused."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session, capture_source_info=True)
        self.assertTrue(exp._capture_source_info)

        same = experiment_tracking.ExperimentTracking(session=self.mock_session, capture_source_info=False)

        self.assertIs(same, exp)
        self.assertFalse(exp._capture_source_info)

    def test_warnings_as_errors_is_updated_on_singleton_reconstruction(self) -> None:
        """Re-constructing the singleton updates warnings_as_errors even though the instance is reused."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        self.assertFalse(exp._warnings_as_errors)

        same = experiment_tracking.ExperimentTracking(session=self.mock_session, warnings_as_errors=True)

        self.assertIs(same, exp)
        self.assertTrue(exp._warnings_as_errors)

    @patch("snowflake.ml.experiment.experiment_tracking.source_info.SourceInfo.collect", autospec=True)
    def test_start_run_captures_source_info_when_enabled(self, mock_collect: MagicMock) -> None:
        """With capture_source_info=True, the collected SourceInfo is serialized and forwarded to add_run."""
        captured = source_info.SourceInfo(
            entry_point="train/main.py",
            git=source_info.GitInfo(commit_hash="abc", branch="main"),
        )
        mock_collect.return_value = captured

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session, capture_source_info=True)
        exp.set_experiment("TEST_EXPERIMENT")
        exp.start_run("TEST_RUN")

        mock_collect.assert_called_once()
        # The caller owns serialization; add_run receives a JSON string, not the dataclass.
        self.assertEqual(
            self.mock_sql_client.add_run.call_args[1]["source_info"],
            json.dumps(captured.to_json_dict()),
        )

    @patch("snowflake.ml.experiment.experiment_tracking.source_info.SourceInfo.collect", autospec=True)
    def test_start_run_omits_empty_source_info(self, mock_collect: MagicMock) -> None:
        """An empty collected SourceInfo is normalized to None so no WITH clause is rendered."""
        mock_collect.return_value = source_info.SourceInfo()

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session, capture_source_info=True)
        exp.set_experiment("TEST_EXPERIMENT")
        exp.start_run("TEST_RUN")

        mock_collect.assert_called_once()
        self.assertIsNone(self.mock_sql_client.add_run.call_args[1]["source_info"])

    def test_start_run_resumes_when_existing_run_is_running(self) -> None:
        """If a run exists with RUNNING status, start_run should resume it and not add a new one."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        experiment = exp.set_experiment("TEST_EXPERIMENT")

        # Mock existing run metadata as RUNNING
        self.mock_sql_client.show_runs_in_experiment.return_value = [{"metadata": json.dumps({"status": "RUNNING"})}]

        run = exp.start_run("RESUME_ME")

        # Validate resume path
        self.mock_sql_client.show_runs_in_experiment.assert_called_once()
        show_kwargs = self.mock_sql_client.show_runs_in_experiment.call_args[1]
        self.assertEqual(show_kwargs["experiment_name"], experiment.name)
        self.assertEqual(show_kwargs["like"], "RESUME_ME")

        # No new run should be added on resume, and a running run is not rewritten.
        self.mock_sql_client.add_run.assert_not_called()
        self.mock_sql_client.modify_run_set_status.assert_not_called()

        # Active run reflects resumed name
        self.assertIsInstance(run, entities.Run)
        self.assertEqual(run.name.identifier(), "RESUME_ME")
        self.assertIs(exp._run, run)

    def test_start_run_existing_non_running_raises(self) -> None:
        """If an existing run is not RUNNING, attempting to start with same name raises."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        experiment = exp.set_experiment("TEST_EXPERIMENT")

        # Mock existing run metadata as FINISHED
        self.mock_sql_client.show_runs_in_experiment.return_value = [{"metadata": json.dumps({"status": "FINISHED"})}]

        with self.assertRaises(RuntimeError) as ctx:
            exp.start_run("TEST_RUN")
        self.assertEqual(
            "Run TEST_RUN exists but cannot be resumed because its status is FINISHED.",
            str(ctx.exception),
        )
        self.mock_sql_client.modify_run_set_status.assert_not_called()

        # Ensure we checked existing runs and did not add a new one
        self.mock_sql_client.show_runs_in_experiment.assert_called_once()
        show_kwargs = self.mock_sql_client.show_runs_in_experiment.call_args[1]
        self.assertEqual(show_kwargs["experiment_name"], experiment.name)
        self.assertEqual(show_kwargs["like"], "TEST_RUN")
        self.mock_sql_client.add_run.assert_not_called()

    def test_end_run(self) -> None:
        """Test ending a run"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        run = exp.start_run("TEST_RUN")
        self.assertIs(run, exp._run)
        exp.end_run()
        self.assertIsNone(exp._run)

        # Verify SQL client was called to commit the run
        self.mock_sql_client.commit_run.assert_called_once()
        call_args = self.mock_sql_client.commit_run.call_args[1]
        self.assertEqual(call_args["experiment_name"], "TEST_EXPERIMENT")
        self.assertEqual(call_args["run_name"], "TEST_RUN")

        with self.assertRaises(RuntimeError) as context:
            exp.end_run()
        self.assertIn("No run is active. Please start a run before ending it.", str(context.exception))

        # End a run with a specified name
        self.mock_sql_client.commit_run.reset_mock()
        exp.end_run("ANOTHER_RUN")
        self.mock_sql_client.commit_run.assert_called_once()
        call_args = self.mock_sql_client.commit_run.call_args[1]
        self.assertEqual(call_args["experiment_name"], "TEST_EXPERIMENT")
        self.assertEqual(call_args["run_name"], "ANOTHER_RUN")

    def test_end_run_with_status(self) -> None:
        """Test ending a run with an explicit status"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")

        # FINISHED status
        exp.start_run("RUN_1")
        exp.end_run(status="FINISHED")
        call_args = self.mock_sql_client.commit_run.call_args[1]
        self.assertEqual(call_args["status"], run_metadata.RunStatus.FINISHED)

        # FAILED status
        self.mock_sql_client.commit_run.reset_mock()
        exp.start_run("RUN_2")
        exp.end_run(status="FAILED")
        call_args = self.mock_sql_client.commit_run.call_args[1]
        self.assertEqual(call_args["status"], run_metadata.RunStatus.FAILED)

        # No status (default)
        self.mock_sql_client.commit_run.reset_mock()
        exp.start_run("RUN_3")
        exp.end_run()
        call_args = self.mock_sql_client.commit_run.call_args[1]
        self.assertIsNone(call_args["status"])

        # CANCELLED status
        self.mock_sql_client.commit_run.reset_mock()
        exp.start_run("RUN_4")
        exp.end_run(status="CANCELLED")
        call_args = self.mock_sql_client.commit_run.call_args[1]
        self.assertEqual(call_args["status"], run_metadata.RunStatus.CANCELLED)
        self.assertIsNone(exp._run)

    def test_end_run_with_invalid_status(self) -> None:
        """A non-terminal status raises ValueError and does not commit the run."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        exp.start_run("TEST_RUN")

        for status in ("INVALID", "not_a_valid_status", "RUNNING", "PAUSED"):
            with self.assertRaises(ValueError) as ctx:
                exp.end_run(status=status)
            self.assertEqual(
                f"Unsupported status value: '{status}'. Supported values are: ['FAILED', 'FINISHED', 'CANCELLED'].",
                str(ctx.exception),
            )
        self.mock_sql_client.commit_run.assert_not_called()
        self.assertIsNotNone(exp._run)

    def test_end_run_resumes_paused_run(self) -> None:
        """A paused run is set back to RUNNING before it is committed."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        experiment = exp.set_experiment("TEST_EXPERIMENT")
        self.mock_sql_client.show_runs_in_experiment.return_value = [{"metadata": json.dumps({"status": "PAUSED"})}]
        call_order = MagicMock()
        call_order.attach_mock(self.mock_sql_client.modify_run_set_status, "modify_run_set_status")
        call_order.attach_mock(self.mock_sql_client.commit_run, "commit_run")

        exp.end_run("PAUSED_RUN", status="CANCELLED")

        self.assertEqual(["modify_run_set_status", "commit_run"], [call[0] for call in call_order.mock_calls])
        set_status_args = self.mock_sql_client.modify_run_set_status.call_args[1]
        self.assertEqual(set_status_args["experiment_name"], experiment.name)
        self.assertEqual(set_status_args["run_name"].identifier(), "PAUSED_RUN")
        self.assertEqual(set_status_args["status"], run_metadata.RunStatus.RUNNING)
        commit_args = self.mock_sql_client.commit_run.call_args[1]
        self.assertEqual(commit_args["run_name"].identifier(), "PAUSED_RUN")
        self.assertEqual(commit_args["status"], run_metadata.RunStatus.CANCELLED)

    def test_end_run_does_not_resume_running_run(self) -> None:
        """A run that is not paused is committed without a status change."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        self.mock_sql_client.show_runs_in_experiment.return_value = [{"metadata": json.dumps({"status": "RUNNING"})}]

        exp.end_run("RUNNING_RUN")

        self.mock_sql_client.modify_run_set_status.assert_not_called()
        self.mock_sql_client.commit_run.assert_called_once()

    def test_start_run_resumes_paused_run(self) -> None:
        """A paused run is set back to RUNNING and becomes the active run."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        experiment = exp.set_experiment("TEST_EXPERIMENT")
        self.mock_sql_client.show_runs_in_experiment.return_value = [{"metadata": json.dumps({"status": "PAUSED"})}]

        run = exp.start_run("RESUME_ME")

        self.mock_sql_client.add_run.assert_not_called()
        self.mock_sql_client.modify_run_set_status.assert_called_once()
        call_args = self.mock_sql_client.modify_run_set_status.call_args[1]
        self.assertEqual(call_args["experiment_name"], experiment.name)
        self.assertEqual(call_args["run_name"].identifier(), "RESUME_ME")
        self.assertEqual(call_args["status"], run_metadata.RunStatus.RUNNING)
        self.assertEqual(run.name.identifier(), "RESUME_ME")
        self.assertIs(exp._run, run)

    def test_pause_run(self) -> None:
        """Pausing the active run sets PAUSED and deactivates it."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        experiment = exp.set_experiment("TEST_EXPERIMENT")
        exp.start_run("TEST_RUN")
        self.mock_sql_client.show_runs_in_experiment.return_value = [{"metadata": json.dumps({"status": "RUNNING"})}]

        exp.pause_run()

        self.assertIsNone(exp._run)
        self.mock_sql_client.modify_run_set_status.assert_called_once()
        call_args = self.mock_sql_client.modify_run_set_status.call_args[1]
        self.assertEqual(call_args["experiment_name"], experiment.name)
        self.assertEqual(call_args["run_name"].identifier(), "TEST_RUN")
        self.assertEqual(call_args["status"], run_metadata.RunStatus.PAUSED)

    def test_pause_named_run_leaves_other_active_run(self) -> None:
        """Pausing a different run does not deactivate the run currently in context."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        active_run = exp.start_run("ACTIVE_RUN")
        self.mock_sql_client.show_runs_in_experiment.return_value = [{"metadata": json.dumps({"status": "RUNNING"})}]

        exp.pause_run("OTHER_RUN")

        self.assertIs(exp._run, active_run)
        call_args = self.mock_sql_client.modify_run_set_status.call_args[1]
        self.assertEqual(call_args["run_name"].identifier(), "OTHER_RUN")
        self.assertEqual(call_args["status"], run_metadata.RunStatus.PAUSED)

    def test_pause_run_already_paused_is_noop(self) -> None:
        """Pausing a paused run does not issue another status change."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        exp.start_run("TEST_RUN")
        self.mock_sql_client.show_runs_in_experiment.return_value = [{"metadata": json.dumps({"status": "PAUSED"})}]

        exp.pause_run()

        self.mock_sql_client.modify_run_set_status.assert_not_called()
        self.assertIsNone(exp._run)

    def test_pause_run_rejects_terminal_status(self) -> None:
        """A finished, failed, or cancelled run cannot be paused."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        exp.start_run("TEST_RUN")

        for status in ("FINISHED", "FAILED", "CANCELLED"):
            self.mock_sql_client.show_runs_in_experiment.return_value = [{"metadata": json.dumps({"status": status})}]
            with self.assertRaises(RuntimeError) as ctx:
                exp.pause_run()
            self.assertEqual(f"Run TEST_RUN cannot be paused because its status is {status}.", str(ctx.exception))
        self.mock_sql_client.modify_run_set_status.assert_not_called()
        self.assertIsNotNone(exp._run)

    def test_pause_run_missing_run_raises(self) -> None:
        """Pausing a run that does not exist raises."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        self.mock_sql_client.show_runs_in_experiment.return_value = []

        with self.assertRaises(RuntimeError) as ctx:
            exp.pause_run("MISSING_RUN")
        self.assertEqual("Run MISSING_RUN does not exist.", str(ctx.exception))
        self.mock_sql_client.modify_run_set_status.assert_not_called()

    def test_pause_run_without_active_run_raises(self) -> None:
        """Pausing with no run name and no active run raises."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")

        with self.assertRaises(RuntimeError) as ctx:
            exp.pause_run()
        self.assertEqual("No run is active. Please start a run before pausing it.", str(ctx.exception))

    def test_pause_run_without_experiment_raises(self) -> None:
        """Pausing before an experiment is set raises."""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)

        with self.assertRaises(RuntimeError) as ctx:
            exp.pause_run("TEST_RUN")
        self.assertEqual("No experiment set. Please set an experiment before pausing a run.", str(ctx.exception))

    def test_delete_run(self) -> None:
        """Test deleting a run"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        # Set up existing experiment
        experiment = exp.set_experiment("TEST_EXPERIMENT")
        run = exp.start_run("TEST_RUN")
        self.assertIs(run, exp._run)

        # Delete a run
        exp.delete_run("TEST_RUN")
        self.assertIsNone(exp._run)

        # Verify SQL client was called to drop the run
        self.mock_sql_client.drop_run.assert_called_once()
        call_args = self.mock_sql_client.drop_run.call_args[1]
        self.assertEqual(call_args["experiment_name"], experiment.name)
        self.assertEqual(call_args["run_name"].identifier(), "TEST_RUN")
        self.assertIsNone(exp._run)

    def test_log_metrics_with_active_run(self) -> None:
        """Test logging metrics with an active run"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        run = exp.start_run("TEST_RUN")

        # Log metrics
        metrics = {"accuracy": 0.95, "loss": 0.05}
        exp.log_metrics(metrics, step=1)

        # Verify SQL client was called to modify the run
        self.mock_sql_client.modify_run_add_metrics.assert_called_once()
        call_args = self.mock_sql_client.modify_run_add_metrics.call_args[1]
        self.assertEqual(call_args["experiment_name"], run.experiment_name)
        self.assertEqual(call_args["run_name"], run.name)

        # Verify metrics were set correctly
        metric_list = json.loads(call_args["metrics"])
        self.assertEqual(len(metric_list), 2)
        metric_dict = {(m["name"], m["step"]): m["value"] for m in metric_list}
        self.assertEqual(metric_dict[("accuracy", 1)], 0.95)
        self.assertEqual(metric_dict[("loss", 1)], 0.05)

    def test_log_metrics_without_active_run(self) -> None:
        """Test logging metrics creates a run when none is active"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)

        # Mock _get_or_start_run to return a new run
        mock_run = MagicMock(spec=entities.Run)
        mock_run.experiment_name = "TEST_EXPERIMENT"
        mock_run.name = "TEST_RUN"
        exp._get_or_start_run = MagicMock(return_value=mock_run)  # type: ignore[method-assign]

        # Log metrics
        metrics = {"precision": 0.85}
        exp.log_metrics(metrics, step=2)

        # Verify _get_or_start_run was called
        exp._get_or_start_run.assert_called_once()

        # Verify SQL client was called to modify the run with correct args
        self.mock_sql_client.modify_run_add_metrics.assert_called_once()
        call_args = self.mock_sql_client.modify_run_add_metrics.call_args[1]
        self.assertEqual(call_args["experiment_name"], "TEST_EXPERIMENT")
        self.assertEqual(call_args["run_name"], "TEST_RUN")

        # Verify metrics were set correctly
        metric_list = json.loads(call_args["metrics"])
        self.assertEqual(len(metric_list), 1)
        metric_dict = {(m["name"], m["step"]): m["value"] for m in metric_list}
        self.assertEqual(metric_dict[("precision", 2)], 0.85)

    def test_log_metrics_failure(self) -> None:
        """Test that logging metrics handles size limit exceeded error gracefully."""
        self.mock_sql_client.modify_run_add_metrics.side_effect = exceptions.SnowparkSQLException(
            "Size limit exceeded", sql_error_code=400003
        )
        metrics = {"accuracy": 0.95, "loss": 0.05}
        warning_msg_regex = f".*{entities.run.METADATA_SIZE_WARNING_MESSAGE}.*"

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        with exp.start_run("TEST_RUN"):
            # First call - should issue a warning
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                exp.log_metrics(metrics, step=1)

                # Verify first call issued exactly one warning
                self.assertEqual(len(caught_warnings), 1)
                self.assertEqual(caught_warnings[0].category, RuntimeWarning)
                self.assertRegex(str(caught_warnings[0].message), warning_msg_regex)

            # Second call - should NOT issue any warnings
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                exp.log_metrics(metrics, step=2)

                # Verify no warnings were issued on second call
                self.assertEqual(len(caught_warnings), 0)

            # Verify SQL client was called twice
            self.assertEqual(self.mock_sql_client.modify_run_add_metrics.call_count, 2)

        with exp.start_run("TEST_RUN_2"):
            # First call in new run - should issue a warning again
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                exp.log_metrics(metrics, step=3)

                # Verify first call in new run issued exactly one warning
                self.assertEqual(len(caught_warnings), 1)
                self.assertEqual(caught_warnings[0].category, RuntimeWarning)
                self.assertRegex(str(caught_warnings[0].message), warning_msg_regex)

    def test_log_metrics_failure_with_warnings_as_errors(self) -> None:
        """With warnings_as_errors=True, exceeding the metadata size limit raises on every call."""
        self.mock_sql_client.modify_run_add_metrics.side_effect = exceptions.SnowparkSQLException(
            "Size limit exceeded", sql_error_code=400003
        )
        metrics = {"accuracy": 0.95, "loss": 0.05}

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session, warnings_as_errors=True)
        exp.set_experiment("TEST_EXPERIMENT")
        with exp.start_run("TEST_RUN"):
            for step in (1, 2):
                with self.assertRaisesRegex(RuntimeWarning, entities.run.METADATA_SIZE_WARNING_MESSAGE):
                    exp.log_metrics(metrics, step=step)

        self.assertEqual(self.mock_sql_client.modify_run_add_metrics.call_count, 2)

    def test_log_params_with_active_run(self) -> None:
        """Test logging params with an active run"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        run = exp.start_run("TEST_RUN")

        # Log params
        params = {"learning_rate": 0.01, "batch_size": 32, "model_type": "RandomForest"}
        exp.log_params(params)

        # Verify SQL client was called to modify the run with correct args
        self.mock_sql_client.modify_run_add_params.assert_called_once()
        call_args = self.mock_sql_client.modify_run_add_params.call_args[1]
        self.assertEqual(call_args["experiment_name"], run.experiment_name)
        self.assertEqual(call_args["run_name"], run.name)

        # Verify params were set correctly
        param_list = json.loads(call_args["params"])
        self.assertEqual(len(param_list), 3)
        param_dict = {p["name"]: p["value"] for p in param_list}
        self.assertEqual(param_dict["learning_rate"], "0.01")
        self.assertEqual(param_dict["batch_size"], "32")
        self.assertEqual(param_dict["model_type"], "RandomForest")

    def test_log_params_without_active_run(self) -> None:
        """Test logging params creates a run when none is active"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)

        # Mock _get_or_start_run to return a new run
        mock_run = MagicMock(spec=entities.Run)
        mock_run.experiment_name = "TEST_EXPERIMENT"
        mock_run.name = "TEST_RUN"
        exp._get_or_start_run = MagicMock(return_value=mock_run)  # type: ignore[method-assign]

        # Log params
        params = {"algorithm": "gradient_boosting"}
        exp.log_params(params)

        # Verify _get_or_start_run was called
        exp._get_or_start_run.assert_called_once()

        # Verify SQL client was called to modify the run with correct args
        self.mock_sql_client.modify_run_add_params.assert_called_once()
        call_args = self.mock_sql_client.modify_run_add_params.call_args[1]
        self.assertEqual(call_args["experiment_name"], "TEST_EXPERIMENT")
        self.assertEqual(call_args["run_name"], "TEST_RUN")

        # Verify params were set correctly
        param_list = json.loads(call_args["params"])
        self.assertEqual(len(param_list), 1)
        param_dict = {p["name"]: p["value"] for p in param_list}
        self.assertEqual(param_dict["algorithm"], "gradient_boosting")

    def test_log_params_failure(self) -> None:
        """Test that logging params handles size limit exceeded error gracefully."""
        self.mock_sql_client.modify_run_add_params.side_effect = exceptions.SnowparkSQLException(
            "Size limit exceeded", sql_error_code=400003
        )
        params = {"learning_rate": 0.01, "batch_size": 32}
        warning_msg_regex = f".*{entities.run.METADATA_SIZE_WARNING_MESSAGE}.*"

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        with exp.start_run("TEST_RUN"):
            # First call - should issue a warning
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                exp.log_params(params)

                # Verify first call issued exactly one warning
                self.assertEqual(len(caught_warnings), 1)
                self.assertEqual(caught_warnings[0].category, RuntimeWarning)
                self.assertRegex(str(caught_warnings[0].message), warning_msg_regex)

            # Second call - should NOT issue any warnings
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                exp.log_params(params)

                # Verify no warnings were issued on second call
                self.assertEqual(len(caught_warnings), 0)

            # Verify SQL client was called twice
            self.assertEqual(self.mock_sql_client.modify_run_add_params.call_count, 2)

        with exp.start_run("TEST_RUN_2"):
            # First call in new run - should issue a warning again
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")
                exp.log_params(params)

                # Verify first call in new run issued exactly one warning
                self.assertEqual(len(caught_warnings), 1)
                self.assertEqual(caught_warnings[0].category, RuntimeWarning)
                self.assertRegex(str(caught_warnings[0].message), warning_msg_regex)

    def test_log_params_failure_with_warnings_as_errors(self) -> None:
        """With warnings_as_errors=True, exceeding the metadata size limit raises on every call."""
        self.mock_sql_client.modify_run_add_params.side_effect = exceptions.SnowparkSQLException(
            "Size limit exceeded", sql_error_code=400003
        )
        params = {"learning_rate": 0.01, "batch_size": 32}

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session, warnings_as_errors=True)
        exp.set_experiment("TEST_EXPERIMENT")
        with exp.start_run("TEST_RUN"):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeWarning, entities.run.METADATA_SIZE_WARNING_MESSAGE):
                    exp.log_params(params)

        self.assertEqual(self.mock_sql_client.modify_run_add_params.call_count, 2)

    def test_log_model(self) -> None:
        """Test that log_model uses ExperimentInfoPatcher with correct experiment info"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)

        # Mock _get_or_start_run to return a mock run
        mock_run = MagicMock()
        mock_experiment_info = MagicMock()
        exp._experiment = MagicMock()
        exp._run = mock_run
        mock_run._get_experiment_info.return_value = mock_experiment_info
        mock_model = MagicMock()

        # Mock ExperimentInfoPatcher
        with patch("snowflake.ml.experiment._experiment_info.ExperimentInfoPatcher") as mock_patcher_class:
            mock_patcher = MagicMock()
            mock_patcher_class.return_value = mock_patcher

            # Call log_model with test arguments
            exp.log_model(mock_model, model_name="test", version_name="v1")  # type: ignore[call-arg]

            # Verify ExperimentInfoPatcher was created with the correct experiment info
            mock_patcher_class.assert_called_once_with(experiment_info=mock_experiment_info)

            # Verify the patcher was used as a context manager
            mock_patcher.__enter__.assert_called_once()
            mock_patcher.__exit__.assert_called_once()

            # Verify registry.log_model was called with original arguments
            self.mock_registry.log_model.assert_called_once_with(mock_model, model_name="test", version_name="v1")

    def test_log_model_with_model_registry(self) -> None:
        """Test that log_model uses the user-provided model_registry when set"""
        mock_model_registry = MagicMock()
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session, model_registry=mock_model_registry)

        mock_run = MagicMock()
        mock_experiment_info = MagicMock()
        exp._experiment = MagicMock()
        exp._run = mock_run
        mock_run._get_experiment_info.return_value = mock_experiment_info
        mock_model = MagicMock()

        with patch("snowflake.ml.experiment._experiment_info.ExperimentInfoPatcher") as mock_patcher_class:
            mock_patcher = MagicMock()
            mock_patcher_class.return_value = mock_patcher

            exp.log_model(mock_model, model_name="test", version_name="v1")  # type: ignore[call-arg]

            mock_model_registry.log_model.assert_called_once_with(mock_model, model_name="test", version_name="v1")
            self.mock_registry.log_model.assert_not_called()

    def test_log_model_without_model_registry_uses_default(self) -> None:
        """Test that log_model constructs a registry from the experiment db/schema when no model_registry is set"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        self.assertIsNone(exp._registry)

        mock_run = MagicMock()
        mock_experiment_info = MagicMock()
        exp._experiment = MagicMock()
        exp._run = mock_run
        mock_run._get_experiment_info.return_value = mock_experiment_info
        mock_model = MagicMock()

        with patch("snowflake.ml.experiment._experiment_info.ExperimentInfoPatcher") as mock_patcher_class:
            mock_patcher = MagicMock()
            mock_patcher_class.return_value = mock_patcher

            exp.log_model(mock_model, model_name="test", version_name="v1")  # type: ignore[call-arg]

            self.mock_registry.log_model.assert_called_once_with(mock_model, model_name="test", version_name="v1")

    def test_model_registry_not_affected_by_set_experiment(self) -> None:
        """Test that set_experiment changing db/schema does not affect the user-provided model_registry"""
        mock_model_registry = MagicMock()
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session, model_registry=mock_model_registry)

        exp.set_experiment("TEST_EXPERIMENT", database_name="NEW_DB", schema_name="NEW_SCHEMA")

        self.assertIs(exp._registry, mock_model_registry)

    def test_log_artifact(self) -> None:
        """Test logging artifact with nested artifact path"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("TEST_EXPERIMENT")
        run = exp.start_run("TEST_RUN")
        # Mock artifact expansion to simulate nested paths
        mock_pairs = [
            ("/tmp/file1.txt", "nested/path"),
            ("/tmp/subdir/file2.bin", "nested/path/subdir"),
        ]
        with patch(
            "snowflake.ml.experiment._client.artifact.get_put_path_pairs",
            return_value=mock_pairs,
        ) as mock_get_pairs:
            exp.log_artifact(local_path="/local/dir", artifact_path="nested/path")

            # Verify expansion was called with provided args
            mock_get_pairs.assert_called_once_with("/local/dir", "nested/path")

        # Verify put_artifact was called for each pair with correct kwargs
        self.assertEqual(self.mock_sql_client.put_artifact.call_count, len(mock_pairs))
        for idx, (file_path, dest_artifact_path) in enumerate(mock_pairs):
            call_kwargs = self.mock_sql_client.put_artifact.call_args_list[idx][1]
            self.assertEqual(call_kwargs["experiment_name"], run.experiment_name)
            self.assertEqual(call_kwargs["run_name"], run.name)
            self.assertEqual(call_kwargs["artifact_path"], dest_artifact_path)
            self.assertEqual(call_kwargs["file_path"], file_path)

    def test_delete_run_no_experiment_raises_error(self) -> None:
        """Test that deleting a run without an experiment raises RuntimeError"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)

        # Try to delete run without setting experiment
        with self.assertRaises(RuntimeError) as context:
            exp.delete_run("TEST_RUN")

        self.assertIn("No experiment set. Please set an experiment before deleting a run.", str(context.exception))

    def test_print_urls(self) -> None:
        """Test _print_urls method properly URL encodes names with special characters"""
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)

        # Create test data with special characters that need URL encoding
        experiment_name = sql_identifier.SqlIdentifier('"ExPerIment w $ymb0ls! #"')
        run_name = sql_identifier.SqlIdentifier('"RUN WITH SPACES"')

        # Mock stdout to capture output
        mock_stdout = StringIO()
        with patch.object(sys, "stdout", mock_stdout):
            exp._print_urls(experiment_name=experiment_name, run_name=run_name)

        # Get the captured output
        output = mock_stdout.getvalue()

        # Construct expected URLs with URL-encoded special characters
        expected_experiment_url = (
            f"https://app.snowflake.com/_deeplink/#/experiments"
            f"/databases/{quote('TEST_DB')}"
            f"/schemas/{quote('TEST_SCHEMA')}"
            f"""/experiments/{quote('"ExPerIment w $ymb0ls! #"')}"""
        )
        expected_run_url = expected_experiment_url + f"""/runs/{quote('"RUN WITH SPACES"')}"""

        # Verify both lines are in output with proper URL encoding
        expected_run_line = f'🏃 View run "RUN WITH SPACES" at: {expected_run_url}\n'
        expected_experiment_line = f"🧪 View experiment at: {expected_experiment_url}\n"

        self.assertIn(expected_run_line, output)
        self.assertIn(expected_experiment_line, output)

    def test_list_artifacts(self) -> None:
        # Prepare fake return from sql client
        expected = [
            artifact.ArtifactInfo(name="file1.txt", size=10, md5="aaa", last_modified="2024-01-01"),
            artifact.ArtifactInfo(name="dir/file2.bin", size=20, md5="bbb", last_modified="2024-01-02"),
        ]
        self.mock_sql_client.list_artifacts.return_value = expected

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)

        # Test that listing artifacts without an experiment raises an error
        with self.assertRaises(RuntimeError) as ctx:
            exp.list_artifacts(run_name="RUN1")
        self.assertIn("No experiment set. Please set an experiment before listing artifacts.", str(ctx.exception))

        # Test that listing artifacts with an experiment works
        exp.set_experiment("EXP1")
        res = exp.list_artifacts(run_name="RUN1")

        # Verify delegation to SQL client with root path
        self.mock_sql_client.list_artifacts.assert_called_once()
        kwargs = self.mock_sql_client.list_artifacts.call_args[1]
        self.assertEqual(kwargs["experiment_name"].identifier(), "EXP1")
        self.assertEqual(kwargs["run_name"].identifier(), "RUN1")
        self.assertEqual(kwargs["artifact_path"], "")
        self.assertIs(res, expected)

    def test_download_artifacts(self) -> None:
        # Scenario 1: raises without experiment
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        with self.assertRaises(RuntimeError) as ctx:
            exp.download_artifacts(run_name="RUN1")
        self.assertIn("No experiment set. Please set an experiment before downloading artifacts.", str(ctx.exception))

        # Scenario 2: explicit artifact_path and target_path
        exp.set_experiment("EXP1")
        expected_artifacts_1 = [
            artifact.ArtifactInfo(name="sub/dir/a.txt", size=1, md5="md5a", last_modified="2024-01-01"),
            artifact.ArtifactInfo(name="sub/dir/b.bin", size=2, md5="md5b", last_modified="2024-01-02"),
        ]
        self.mock_sql_client.list_artifacts.reset_mock()
        self.mock_sql_client.get_artifact.reset_mock()
        self.mock_sql_client.list_artifacts.return_value = expected_artifacts_1
        pairs_1 = [("sub/dir/a.txt", "/tmp/out"), ("sub/dir/b.bin", "/tmp/out/sub")]
        with patch(
            "snowflake.ml.experiment._client.artifact.get_download_path_pairs",
            return_value=pairs_1,
        ) as mock_get_pairs:
            exp.download_artifacts(run_name="RUN1", artifact_path="sub/dir", target_path="/tmp/out")
            self.mock_sql_client.list_artifacts.assert_called_once()
            list_kwargs = self.mock_sql_client.list_artifacts.call_args[1]
            self.assertEqual(list_kwargs["experiment_name"].identifier(), "EXP1")
            self.assertEqual(list_kwargs["run_name"].identifier(), "RUN1")
            self.assertEqual(list_kwargs["artifact_path"], "sub/dir")
            mock_get_pairs.assert_called_once_with(expected_artifacts_1, "/tmp/out")
        self.assertEqual(self.mock_sql_client.get_artifact.call_count, len(pairs_1))
        for idx, (rel_path, local_dir) in enumerate(pairs_1):
            call_kwargs = self.mock_sql_client.get_artifact.call_args_list[idx][1]
            self.assertEqual(call_kwargs["experiment_name"].identifier(), "EXP1")
            self.assertEqual(call_kwargs["run_name"].identifier(), "RUN1")
            self.assertEqual(call_kwargs["artifact_path"], rel_path)
            self.assertEqual(call_kwargs["target_path"], local_dir)

        # Scenario 3: defaults for artifact_path and target_path
        exp.set_experiment("EXP2")
        expected_artifacts_2: list[artifact.ArtifactInfo] = []
        self.mock_sql_client.list_artifacts.reset_mock()
        self.mock_sql_client.get_artifact.reset_mock()
        self.mock_sql_client.list_artifacts.return_value = expected_artifacts_2
        pairs_2 = [("a.txt", ""), ("b.bin", "subdir")]
        with patch(
            "snowflake.ml.experiment._client.artifact.get_download_path_pairs",
            return_value=pairs_2,
        ) as mock_get_pairs:
            exp.download_artifacts(run_name="RUN2")
            list_kwargs = self.mock_sql_client.list_artifacts.call_args[1]
            self.assertEqual(list_kwargs["artifact_path"], "")
            mock_get_pairs.assert_called_once_with(expected_artifacts_2, "")
        self.assertEqual(self.mock_sql_client.get_artifact.call_count, len(pairs_2))
        for idx, (rel_path, local_dir) in enumerate(pairs_2):
            call_kwargs = self.mock_sql_client.get_artifact.call_args_list[idx][1]
            self.assertEqual(call_kwargs["experiment_name"].identifier(), "EXP2")
            self.assertEqual(call_kwargs["run_name"].identifier(), "RUN2")
            self.assertEqual(call_kwargs["artifact_path"], rel_path)
            self.assertEqual(call_kwargs["target_path"], local_dir)

    def test_get_metric_history_no_experiment_raises(self) -> None:
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        with self.assertRaises(RuntimeError) as ctx:
            exp.get_metric_history()
        self.assertIn("No experiment set", str(ctx.exception))

    def test_get_metric_history_no_run_raises(self) -> None:
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("EXP1")
        with self.assertRaises(RuntimeError) as ctx:
            exp.get_metric_history()
        self.assertIn("No run is active", str(ctx.exception))
        self.mock_sql_client.get_run_metrics_history.assert_not_called()

    def test_get_metric_history_uses_active_run(self) -> None:
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("EXP1")
        exp.start_run("RUN1")

        exp.get_metric_history()

        kwargs = self.mock_sql_client.get_run_metrics_history.call_args[1]
        self.assertEqual(kwargs["experiment_name"].identifier(), "EXP1")
        self.assertEqual(kwargs["run_name"].identifier(), "RUN1")

    def test_get_metric_history_with_run_name(self) -> None:
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("EXP1")

        history = self.mock_sql_client.get_run_metrics_history.return_value
        result = exp.get_metric_history(run_name="RUN_A")

        kwargs = self.mock_sql_client.get_run_metrics_history.call_args[1]
        self.assertEqual(kwargs["run_name"].identifier(), "RUN_A")
        # Without a metric name, no filter is applied.
        history.filter.assert_not_called()
        self.assertIs(result, history)

    def test_get_metric_history_with_metric_name_filters(self) -> None:
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("EXP1")

        history = self.mock_sql_client.get_run_metrics_history.return_value
        result = exp.get_metric_history(run_name="RUN_A", metric_name="accuracy")

        history.filter.assert_called_once()
        self.assertIs(result, history.filter.return_value)

    def test_list_metrics_no_experiment_raises(self) -> None:
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        with self.assertRaises(RuntimeError) as ctx:
            exp.list_metrics()
        self.assertIn("No experiment set", str(ctx.exception))

    @patch("snowflake.ml.experiment._client.experiment_tracking_sql_client.pivot_run_attributes")
    def test_list_metrics(self, mock_pivot: MagicMock) -> None:
        mock_rows = [MagicMock(), MagicMock()]
        self.mock_sql_client.show_run_metrics_in_experiment.return_value = mock_rows
        self.mock_sql_client.show_runs_in_experiment.return_value = [{"name": "RUN_A"}, {"name": "RUN_B"}]

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("EXP1")
        exp.list_metrics()

        self.mock_sql_client.show_runs_in_experiment.assert_called_once()
        self.mock_sql_client.show_run_metrics_in_experiment.assert_called_once()
        kwargs = self.mock_sql_client.show_run_metrics_in_experiment.call_args[1]
        self.assertEqual(kwargs["experiment_name"].identifier(), "EXP1")
        self.assertIsNone(kwargs["run_name"])
        mock_pivot.assert_called_once_with(self.mock_session, mock_rows, run_names=["RUN_A", "RUN_B"], cast_value=float)

    @patch("snowflake.ml.experiment._client.experiment_tracking_sql_client.pivot_run_attributes")
    def test_list_metrics_with_run_name(self, mock_pivot: MagicMock) -> None:
        mock_rows = [MagicMock()]
        self.mock_sql_client.show_run_metrics_in_experiment.return_value = mock_rows

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("EXP1")
        exp.list_metrics(run_name="RUN1")

        self.mock_sql_client.show_runs_in_experiment.assert_not_called()
        kwargs = self.mock_sql_client.show_run_metrics_in_experiment.call_args[1]
        self.assertEqual(kwargs["run_name"].identifier(), "RUN1")
        mock_pivot.assert_called_once_with(self.mock_session, mock_rows, run_names=["RUN1"], cast_value=float)

    @patch("snowflake.ml.experiment._client.experiment_tracking_sql_client.pivot_run_attributes")
    def test_list_metrics_empty(self, mock_pivot: MagicMock) -> None:
        self.mock_sql_client.show_run_metrics_in_experiment.return_value = []
        self.mock_sql_client.show_runs_in_experiment.return_value = [{"name": "RUN_A"}]

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("EXP1")
        exp.list_metrics()

        mock_pivot.assert_called_once_with(self.mock_session, [], run_names=["RUN_A"], cast_value=float)

    def test_list_params_no_experiment_raises(self) -> None:
        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        with self.assertRaises(RuntimeError) as ctx:
            exp.list_params()
        self.assertIn("No experiment set", str(ctx.exception))

    @patch("snowflake.ml.experiment._client.experiment_tracking_sql_client.pivot_run_attributes")
    def test_list_params(self, mock_pivot: MagicMock) -> None:
        mock_rows = [MagicMock(), MagicMock()]
        self.mock_sql_client.show_run_parameters_in_experiment.return_value = mock_rows
        self.mock_sql_client.show_runs_in_experiment.return_value = [{"name": "RUN_A"}, {"name": "RUN_B"}]

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("EXP1")
        exp.list_params()

        self.mock_sql_client.show_runs_in_experiment.assert_called_once()
        self.mock_sql_client.show_run_parameters_in_experiment.assert_called_once()
        kwargs = self.mock_sql_client.show_run_parameters_in_experiment.call_args[1]
        self.assertEqual(kwargs["experiment_name"].identifier(), "EXP1")
        self.assertIsNone(kwargs["run_name"])
        mock_pivot.assert_called_once_with(self.mock_session, mock_rows, run_names=["RUN_A", "RUN_B"])

    @patch("snowflake.ml.experiment._client.experiment_tracking_sql_client.pivot_run_attributes")
    def test_list_params_with_run_name(self, mock_pivot: MagicMock) -> None:
        mock_rows = [MagicMock()]
        self.mock_sql_client.show_run_parameters_in_experiment.return_value = mock_rows

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("EXP1")
        exp.list_params(run_name="RUN1")

        self.mock_sql_client.show_runs_in_experiment.assert_not_called()
        kwargs = self.mock_sql_client.show_run_parameters_in_experiment.call_args[1]
        self.assertEqual(kwargs["run_name"].identifier(), "RUN1")
        mock_pivot.assert_called_once_with(self.mock_session, mock_rows, run_names=["RUN1"])

    @patch("snowflake.ml.experiment._client.experiment_tracking_sql_client.pivot_run_attributes")
    def test_list_params_empty(self, mock_pivot: MagicMock) -> None:
        self.mock_sql_client.show_run_parameters_in_experiment.return_value = []
        self.mock_sql_client.show_runs_in_experiment.return_value = [{"name": "RUN_A"}]

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.set_experiment("EXP1")
        exp.list_params()

        mock_pivot.assert_called_once_with(self.mock_session, [], run_names=["RUN_A"])

    def test_set_live_logging_status(self) -> None:
        # WARNING: This is the only unit test that should have live_logging_status set to True.
        # Otherwise, the stdout/stderr patching from simultaneously running tests will interfere with this test.
        """Test setting live logging status."""
        stdout_message = "This is a test message to stdout."
        stderr_message = "This is a test message to stderr."
        stdout_message2 = "This is a second test message to stdout."
        exception_message = "This is an exception traceback."
        exception_message2 = "This is an exception that ends the run."
        unpatched_message = "This message should not be logged."

        self.mock_sql_client.get_experiment_id.return_value = 123
        self.mock_sql_client.get_run_id.return_value = 456
        stdout_logfile_path = os.path.join(
            experiment_logging.ExperimentLogger.OUTPUT_DIRECTORY, "123", "456", "STDOUT.log"
        )
        stderr_logfile_path = os.path.join(
            experiment_logging.ExperimentLogger.OUTPUT_DIRECTORY, "123", "456", "STDERR.log"
        )

        # Clean up the log files from previous test runs
        if os.path.exists(stdout_logfile_path):
            os.remove(stdout_logfile_path)
        if os.path.exists(stderr_logfile_path):
            os.remove(stderr_logfile_path)

        exp = experiment_tracking.ExperimentTracking(session=self.mock_session)
        exp.start_run()
        with patch("snowflake.ml._internal.env_utils.get_execution_context", return_value="EXTERNAL"):
            with self.assertRaises(RuntimeError) as ctx:
                exp.set_live_logging_status(True)
            self.assertIn("Live logging is only supported in Snowpark Container Services (SPCS)", str(ctx.exception))

        # Set up mocks for showtraceback patching.
        mock_shell = MagicMock()
        mock_shell.InteractiveTB = MagicMock()
        orig_ipython_showtraceback = MagicMock()
        mock_shell._showtraceback = orig_ipython_showtraceback
        # Simulate real IPython: structured_traceback builds `stb`, stb2text turns it into log text.
        mock_shell.InteractiveTB.structured_traceback = MagicMock(side_effect=lambda et, ev, tb: [str(ev)])
        mock_shell.InteractiveTB.stb2text = MagicMock(side_effect=lambda stb: "\n".join(stb))
        fake_ipython_module = types.ModuleType("IPython")
        fake_ipython_module.get_ipython = lambda: mock_shell  # type: ignore[attr-defined]
        saved_ipython_module = sys.modules.get("IPython")
        sys.modules["IPython"] = fake_ipython_module

        with patch("snowflake.ml._internal.env_utils.get_execution_context", return_value="SPCS"):
            exp.set_live_logging_status(True)
            self.assertIsNotNone(exp._logging_context)
            assert exp._logging_context is not None  # for mypy
            self.assertEqual(exp._logging_context.stdout_logger.file.name, stdout_logfile_path)
            self.assertEqual(exp._logging_context.stderr_logger.file.name, stderr_logfile_path)

            e = ValueError(exception_message)
            with self.assertRaises(ValueError):
                # Simulation: when an exception is raised in a notebook, _showtraceback is called directly.
                mock_shell._showtraceback(ValueError, e, [exception_message])
                raise e
            orig_ipython_showtraceback.assert_called_with(ValueError, e, [exception_message])

            print(stdout_message)  # noqa: T201
            print(stderr_message, file=sys.stderr)  # noqa: T201

            # Disable live logging
            exp.set_live_logging_status(False)
            self.assertIsNone(exp._logging_context)
            print(unpatched_message)  # noqa: T201

            # Re-enable live logging
            exp.set_live_logging_status(True)
            self.assertIsNotNone(exp._logging_context)
            print(stdout_message2)  # noqa: T201

            exp.end_run()

            # Test that uncaught exceptions are still logged even if the run ends before _showtraceback is called
            e = ValueError(exception_message2)
            with self.assertRaises(ValueError):
                with exp.start_run():
                    raise e

        # Restore the original IPython module.
        if saved_ipython_module:
            sys.modules["IPython"] = saved_ipython_module
        else:
            sys.modules.pop("IPython", None)

        with open(stdout_logfile_path) as f:
            log_contents = f.read()
            self.assertIn(stdout_message, log_contents)
            self.assertNotIn(stderr_message, log_contents)
            self.assertIn(stdout_message2, log_contents)
            self.assertNotIn(exception_message, log_contents)
            self.assertNotIn(exception_message2, log_contents)
            self.assertNotIn(unpatched_message, log_contents)
        with open(stderr_logfile_path) as f:
            log_contents = f.read()
            self.assertNotIn(stdout_message, log_contents)
            self.assertIn(stderr_message, log_contents)
            self.assertNotIn(stdout_message2, log_contents)
            self.assertIn(exception_message, log_contents)
            self.assertIn(exception_message2, log_contents)
            self.assertNotIn(unpatched_message, log_contents)


if __name__ == "__main__":
    absltest.main()
