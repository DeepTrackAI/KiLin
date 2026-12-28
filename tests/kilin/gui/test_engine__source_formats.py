"""Verify unsupported files cannot be selected in the desktop previews."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from kilin import rag, workspace

from kilin.gui.engine import ChatEngine
from kilin.repository_reason_codes import (
    SELECTION_REASON_UNSUPPORTED_SOURCE_FORMAT,
)
from tests.kilin._rag_support import _session
from tests.kilin.retrievals._support import FakeEmbeddings


class TestSourceFormatPreview(unittest.TestCase):

    def test_new_project_preview_excludes_binary_direct_and_folder(self):
        """Use the shared reason code, even when the suffix is enabled."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            inputs = root / "inputs"
            inputs.mkdir()
            text = inputs / "notes.odd"
            text.write_text("Text", encoding="utf-8")
            binary = inputs / "presentation.pptx"
            binary.write_bytes(b"PK\x00\xff")
            events = []
            engine = ChatEngine(root, events.append)
            try:
                engine.preview([str(text), str(binary), str(inputs)],
                               [".pptx", ".odd"], 1000)
            finally:
                engine.close()
        self.assertEqual(events[0]["event"], "preview")
        direct_text, direct_binary, folder = events[0]["roots"]
        self.assertEqual(direct_text["files"], [text.name])
        for record in (direct_binary, folder):
            with self.subTest(record=record):
                self.assertNotIn(binary.name, record["files"])
                self.assertEqual(record["skipped"][0]["reason_code"],
                                 SELECTION_REASON_UNSUPPORTED_SOURCE_FORMAT)
                self.assertIn("no extraction adapter",
                              record["skipped"][0]["reason"])
        self.assertEqual(folder["files"], [text.name])


    def test_linked_folder_is_not_offered(self) -> None:
        """What is behind a junction is somewhere else than it seems."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            linked = root / "library"
            linked.mkdir()
            events = []
            engine = ChatEngine(root / "projects", events.append)
            self.addCleanup(engine.close)
            with patch.object(Path, "is_junction", autospec=True,
                              side_effect=lambda path: path == linked):
                engine.preview([str(linked)], [".md"], 1000)
        self.assertEqual(events[-1]["event"], "error")
        self.assertIn(f"Do not add a link or a junction: {linked}",
                      events[-1]["message"])

    def test_resumed_project_reports_unsupported_copy(self) -> None:
        """Use the real resume path and check its opened-project payload."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            text = root / "notes.odd"
            text.write_text("A useful observation about cells.",
                            encoding="utf-8")
            binary = root / "presentation.pptx"
            binary.write_bytes(b"PK\x00\xff")
            with patch.object(workspace, "_unsupported_format_reason",
                              return_value=None):
                project = workspace.prepare_sources_workspace(
                    [text, binary], "grounded_brainstorming",
                    root / "workspace",
                )
            before = (project.source / binary.name).read_bytes()
            chat = _session(project.root).chat_session
            chat.backend = "mlx"
            chat.model_id = "test-chat"
            chat.model_source = "test-chat-source"

            def configure(settings, **options):
                for name, value in settings.items():
                    setattr(chat, name, value)

            def bind(directory, settings):
                values = dict(settings)
                if values["thinking"]:
                    values["temperature"] = values["thinking_temperature"]
                configure(values)

            chat.configure_generation.side_effect = configure
            chat.bind_project_generation.side_effect = bind
            chat.restore_history.side_effect = lambda messages: setattr(
                chat, "messages", messages
            )
            embedding = FakeEmbeddings()
            embedding.model_id = "test-embedding"
            embedding.model_source = "test-embedding-source"
            embedding._retrieval_model_identity = "test-identity"
            embedding.count_tokens = lambda value: max(1, len(value.split()))
            embedding.close = Mock()
            events = []
            engine = ChatEngine(root, events.append)
            with (
                patch.object(rag, "choose_backend", return_value="mlx"),
                patch.object(rag, "create_llm", return_value=Mock()),
                patch.object(rag, "ChatSession", return_value=chat),
                patch.object(rag, "EmbeddingSession", return_value=embedding),
            ):
                try:
                    engine.resume_project(str(project.root))
                    opened = [event for event in events
                              if event["event"] == "opened"]
                    self.assertEqual(len(opened), 1, events[-3:])
                    self.assertEqual(opened[0]["skipped_source_formats"],
                                     [binary.name])
                    self.assertIn(f"sources/{binary.name}",
                                  opened[0]["workspace_files"])
                    self.assertEqual({chunk.path.name for chunk in
                                      engine.session.chunks}, {text.name})
                    self.assertEqual(
                        (project.source / binary.name).read_bytes(), before,
                    )
                    # If a previously readable fallback source changes to
                    # binary, refresh must not retain its indexed evidence.
                    (project.source / text.name).write_bytes(before)
                    engine.session.refresh_sources(project)
                    self.assertEqual(engine.session.index_status, "empty")
                    self.assertEqual(engine.session.chunks, [])
                    self.assertEqual(
                        set(engine.session.skipped_source_formats),
                        {text.name, binary.name},
                    )
                finally:
                    engine.close()


if __name__ == "__main__":
    unittest.main()
