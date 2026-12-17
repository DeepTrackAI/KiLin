"""Exercise publication boundaries through the core and headless engine.

Use the existing deterministic chat fixture without loading native models.
The project, RAG coordinator, trace writer, reference generation, replay,
and comparison execute their production implementations.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin import rag, trace_logging
from kilin.answering import RouteDecision
from kilin.conversation_format import conversation_state
from kilin.project import configure_project
from kilin.system_testing import Experiment, InvalidRecordingError
from kilin.system_testing.generation import generate_reference
from kilin.system_testing.reference import inspect_receipt
from kilin.system_testing.traces import read_recording
from kilin.trace_logging import TraceConfig, TraceLogger
from kilin.workspace import prepare_sources_workspace
from tests.kilin._rag_support import _session


class TestWorkflowPublication(unittest.TestCase):
    """Publish complete observations at successful operation boundaries."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        (self.root / "workspaces").mkdir()
        self.clock = patch.object(trace_logging, "perf_counter",
                                  return_value=10.0)
        self.clock.start()
        self.addCleanup(self.clock.stop)

    @contextmanager
    def _models(self):
        """Replace only native model operations with deterministic doubles."""

        def chat_model(*args, **kwargs):
            chat = _session().chat_session
            chat.backend = "mlx"
            chat.model_id = "test-chat"
            chat.model_source = "test-chat-source"

            def configure(settings, **options):
                for name, value in settings.items():
                    setattr(chat, name, value)

            def bind(root, settings):
                values = dict(settings)
                if values["thinking"]:
                    values["temperature"] = values["thinking_temperature"]
                configure(values)

            chat.configure_generation.side_effect = configure
            chat.bind_project_generation.side_effect = bind
            chat.restore_history.side_effect = lambda messages: setattr(
                chat, "messages", messages
            )
            return chat

        def embedding_model(*args, **kwargs):
            embedding = Mock()
            embedding.model_id = "test-embedding"
            embedding.model_source = "test-embedding-source"
            embedding._retrieval_model_identity = "hf:fixture"
            embedding.count_tokens.side_effect = lambda text: len(text.split())
            return embedding

        with (
            patch.object(rag, "choose_backend", return_value="mlx"),
            patch.object(rag, "create_llm", return_value=Mock()),
            patch.object(rag, "ChatSession", side_effect=chat_model),
            patch.object(rag, "EmbeddingSession", side_effect=embedding_model),
            patch.object(rag, "embedding_model_identity",
                         return_value="a" * 64),
            patch.object(rag.RAGSession, "_route",
                         return_value=RouteDecision("writing", True)),
            patch.object(rag, "summarize_answer", return_value="Summary"),
        ):
            yield

    def _project_events(self, root, kind):
        return [event for event in read_recording(root).events
                if event.path == "logs/traces/project.json"
                and event.event_type == kind]

    def test_core_readiness_turn_and_regeneration_are_published(self):
        project = prepare_sources_workspace([], "writing", self.root / "core")
        with self._models():
            session = rag.RAGSession(project.root, trace=TraceConfig(
                enabled=True, failure_policy="raise",
            ))
            self.addCleanup(session.close)
            ready = [event for event in self._project_events(
                project.root, "progress.updated"
            ) if event.details.get("stage") == "ready"]
            self.assertEqual(len(ready), 1)
            self.assertEqual(ready[0].details["percent"], 100.0)
            self.assertFalse(session.project_trace._pending_events)
            session.project_trace.emit("test.pending", component="tests")
            self.assertTrue(session.project_trace._pending_events)
            self.assertEqual(session.ask("Write one sentence."),
                             "model answer")
            self.assertEqual(len(self._project_events(project.root,
                                                     "test.pending")), 1)
            self.assertFalse(session.project_trace._pending_events)
            # Regeneration has a core terminal span, not a GUI checkpoint.
            with (
                patch.object(rag, "read_source_card_policy",
                             return_value=SimpleNamespace(enabled=True)),
                patch.object(session, "_prepare_source_cards",
                             return_value=(session.source_cards,
                                           session.source_card_vectors)),
            ):
                session.regenerate_source_cards()
            for suffix in ("started", "completed"):
                self.assertEqual(len(self._project_events(
                    project.root, "project.source_cards.regenerate." + suffix
                )), 1)
            self.assertFalse(session.project_trace._pending_events)
            session.close()

    def test_strict_publication_failure_after_commit_keeps_saved_turn(self):
        """A diagnostic failure cannot undo the conversation checkpoint."""

        project = prepare_sources_workspace([], "writing", self.root / "core")
        with self._models():
            session = rag.RAGSession(project.root, trace=TraceConfig(
                enabled=True, failure_policy="raise",
            ))
            self.addCleanup(session.close)
            session.project_trace.emit("test.pending", component="tests")
            with patch.object(trace_logging, "write_project_trace",
                              side_effect=OSError("injected failure")):
                with self.assertRaisesRegex(RuntimeError, "injected failure"):
                    session.ask("Write one sentence.")
            self.assertEqual(len(session.turns), 1)
            state = conversation_state(json.loads(
                session.conversation_path.read_text(encoding="utf-8")
            ))
            self.assertEqual(len(state["turns"]), 1)
            self.assertEqual(state["turns"][0]["answer"], "model answer")
            recording = read_recording(project.root)
            self.assertIn("counter.incomplete",
                          {issue.code for issue in recording.issues})
            self.assertTrue(any(event.event_type == "turn.completed"
                                for event in recording.events))
            session.close()

    def test_failed_turn_flush_preserves_primary_error(self):
        """Publish on failure; never mask the initiating exception."""

        for failed_write in (False, True):
            with self.subTest(failed_write=failed_write), self._models():
                project = prepare_sources_workspace(
                    [], "writing", self.root / f"failed_{failed_write}"
                )
                session = rag.RAGSession(project.root, trace=TraceConfig(
                    enabled=True, failure_policy="raise",
                ))
                self.addCleanup(session.close)
                session.project_trace.emit("test.pending", component="tests")
                writer = (Mock(side_effect=OSError("injected failure"))
                          if failed_write
                          else trace_logging.write_project_trace)
                with (
                    patch.object(session, "_route",
                                 side_effect=ValueError("model failure")),
                    patch.object(trace_logging, "write_project_trace", writer),
                ):
                    with self.assertRaisesRegex(
                        ValueError, "model failure"
                    ) as err:
                        session.ask("Write one sentence.")
                self.assertEqual(session.turns, [])
                if failed_write:
                    self.assertTrue(any("injected failure" in note
                                        for note in err.exception.__notes__))
                else:
                    self.assertEqual(len(self._project_events(
                        project.root, "test.pending"
                    )), 1)
                    self.assertFalse(session.project_trace._pending_events)
                session.close()

    def test_project_configuration_changed_and_noop_saves_publish(self):
        project = prepare_sources_workspace([], "writing", self.root / "core")
        logger = TraceLogger(
            TraceConfig(enabled=True, failure_policy="raise",
                        output_path=project.logs / "traces" / "project.json"),
            default_directory=project.logs / "traces",
            project_directory=project.root, scope="project",
        )
        self.addCleanup(logger.close)
        value = 0.7 if project.profile.temperature != 0.7 else 0.8
        for index in range(2):
            with patch.object(logger, "_write_readable_trace",
                              wraps=logger._write_readable_trace) as write:
                configure_project(project.root, {"temperature": value},
                                  trace=logger)
                self.assertEqual(write.call_count, 1)
            self.assertFalse(logger._pending_events)
            self.assertEqual(len(self._project_events(
                project.root, "project.configuration.saved"
            )), index + 1)
            self.assertEqual(len(self._project_events(
                project.root, "project.settings.changed"
            )), 1)
        logger.close()

    def test_reference_generation_replay_and_comparison(self):
        real_ask = rag.RAGSession.ask

        def ask(session, question, **options):
            answer = real_ask(session, question, **options)
            # Force an observation after the core returns so the engine's
            # acknowledgement boundary must also publish pending events.
            session.project_trace.emit("test.engine.pending",
                                       component="tests")
            self.assertTrue(session.project_trace._pending_events)
            return answer

        def record(recorder):
            recorder.open()
            trace = recorder.engine.project_trace
            trace.emit("test.before_settings", component="tests")
            recorder.save_llm_settings("unloaded/model", "mlx", True,
                                       {"seed": 42})
            self.assertEqual(len(self._project_events(
                recorder.directory, "project.llm_settings.changed"
            )), 1)
            self.assertFalse(trace._pending_events)
            recorder.ask("Q01", "Write one sentence.")
            self.assertEqual(len(self._project_events(
                recorder.directory, "test.engine.pending"
            )), 1)
            self.assertFalse(trace._pending_events)

        with (
            self._models(),
            patch.object(rag.RAGSession, "ask", ask),
        ):
            recorder, report = generate_reference(
                self.root, "publication", "writing",
                {"temperature": 0.2, "thinking": False, "max_new_tokens": 128},
                ["create_project", "save_llm_settings", "ask",
                 "close_project"],
                record, lambda *args: None,
            )
            self.assertTrue(report.valid, report.issues)
            experiment = Experiment(recorder.directory)
            result = experiment.replay()
            self.assertTrue(result.validation.valid, result.validation.issues)
            self.assertEqual(result.operation_count, 4)
            self.assertTrue(experiment.compare(result.workspace).complete)
            self.assertEqual(inspect_receipt(recorder.directory,
                                            report)["status"], "unchanged")
        # Lose one allocated but unpublished diagnostic. A reference with
        # that history must be rejected, never silently repaired.
        directory = recorder.directory / "logs" / "traces"
        logger = TraceLogger(
            TraceConfig(enabled=True, failure_policy="raise",
                        output_path=directory / "project.json"),
            default_directory=directory,
            project_directory=recorder.directory, scope="project",
        )
        self.addCleanup(logger.close)
        logger.emit("test.interrupted", component="tests")
        logger.close(emit_event=False)
        invalid = experiment.validate()
        self.assertFalse(invalid.valid)
        self.assertIn("sequence.counter",
                      {issue.code for issue in invalid.issues})
        with self.assertRaises(InvalidRecordingError):
            experiment.timeline()


if __name__ == "__main__":
    unittest.main()
