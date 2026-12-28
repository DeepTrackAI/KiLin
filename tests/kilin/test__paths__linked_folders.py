"""Refuse every folder of a project that is a link, and say what to do.

What KíLín saves, moves or deletes behind a link would be outside of the
project. A Windows junction is such a link too, and Python reports it
separately. The same cases run with a folder that only looks like a junction,
with symbolic links, and on Windows with real junctions.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin._paths import linked_folder_message, workspace_child_path
from kilin._trace_project import (
    ProjectTraceSequence, project_trace_directory, write_project_trace,
)
from kilin.conversation_memory.feedback import FeedbackStore
from kilin.conversation_memory.index import _manifest
from kilin.conversation_memory.persistence import (
    memory_index_path, read_memory_index,
)
from kilin.conversation_memory.remembered import RememberedStore
from kilin.conversation_ownership import ConversationFileLock
from kilin.conversations import ConversationStore
from kilin.project import (
    delete_project, initialize_project, open_project,
    synchronize_project_workspace,
)
from kilin.project_layout import CORE_PROJECT_FOLDERS, ensure_project_folders
from kilin.tools._shared.outputs import output_folder
from kilin.tools._shared.report_templates import load_template, template_names
from kilin.tools.generate_paper_summary._configuration import TEMPLATE_RULES
from kilin.workspace import _copy_file, preview_project_sources
from kilin.workspace_resources import templates_folder
from tests.kilin._conversation_support import save_turns, saved_turn

_TOOL = "generate_paper_summary"


class LinkedFolderCases(unittest.TestCase):
    """A project, and what reads or writes in each of its folders."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.behind = self.root / "behind"
        self.papers = initialize_project(
            self.root / "projects" / "papers", "literature").root

    def link(self, folder: Path) -> None:
        """Let a folder be a link from now on."""
        raise NotImplementedError

    def unlink(self, folder: Path) -> None:
        """Let it be an ordinary folder again."""
        raise NotImplementedError

    def refused(self, folder: Path, *actions: Callable[[], object]) -> None:
        """Expect the advice from each action, and that nothing changes."""
        before = sorted(folder.rglob("*"))
        self.link(folder)
        for number, action in enumerate(actions):
            with self.subTest(folder=folder.name, action=number):
                with self.assertRaises((ValueError, OSError)) as refused:
                    action()
                self.assertEqual(str(refused.exception),
                                 linked_folder_message(folder))
        self.unlink(folder)
        self.assertEqual(sorted(folder.rglob("*")), before)


class ProjectFolderCases:
    """The cases, for each kind of link."""

    def test_the_message_names_the_folder_and_says_what_to_do(self) -> None:
        folder = self.papers / "logs"
        self.link(folder)
        with self.assertRaisesRegex(ValueError, "Put the real folder in its"):
            open_project(self.papers)
        self.assertIn(str(folder), linked_folder_message(folder))

    def test_folders_that_every_project_has(self) -> None:
        self.refused(self.papers / "sources",
                     lambda: open_project(self.papers))
        for name in CORE_PROJECT_FOLDERS:
            self.refused(self.papers / name,
                         lambda: open_project(self.papers),
                         lambda: ensure_project_folders(self.papers))

    def test_path_through_a_linked_folder(self) -> None:
        inside = "logs/traces/project.json"
        self.assertEqual(workspace_child_path(self.papers, inside),
                         self.papers / inside)
        self.link(self.papers / "logs")
        with self.assertRaisesRegex(ValueError, "Linked workspace path"):
            workspace_child_path(self.papers, inside)

    def test_project_itself_and_the_deleted_projects(self) -> None:
        original = self.root / "original"
        original.mkdir()
        self.refused(
            self.papers, lambda: delete_project(self.papers),
            lambda: synchronize_project_workspace(original, self.papers))
        deleted = self.papers.parent / ".deleted"
        deleted.mkdir()
        self.refused(deleted, lambda: delete_project(self.papers))
        self.assertTrue(self.papers.is_dir())

    def test_chats_and_traces(self) -> None:
        store = ConversationStore(self.papers)
        chat = store.ensure()
        traces = store.root
        shared = traces / "project.json"
        self.refused(
            traces, store.ensure, lambda: list(store.saved_turns()),
            lambda: _manifest(self.papers),
            lambda: project_trace_directory(shared, self.papers),
            lambda: write_project_trace(shared, "session", {}, {}))
        counter = ProjectTraceSequence(traces)
        ConversationFileLock(counter.path).lock_path.touch()
        self.refused(self.papers / "logs",
                     lambda: project_trace_directory(shared, self.papers),
                     counter.next)
        deleted = traces / ".deleted"
        deleted.mkdir()
        self.refused(deleted, lambda: store.archive(chat.conversation_id))
        old = self.papers / "logs" / "old"
        old.mkdir()
        self.refused(old, counter.next)

    def test_memory(self) -> None:
        store = ConversationStore(self.papers)
        chat = store.ensure()
        turn = saved_turn()
        save_turns(store, chat, [turn])
        feedback = FeedbackStore(self.papers)
        self.refused(
            self.papers / "memory", feedback.load,
            RememberedStore(self.papers).load,
            lambda: feedback.update(
                chat.conversation_id, turn["conversation_turn_uuid"],
                "assistant", saved=None, reaction="liked"))
        self.refused(
            self.papers / "indexes",
            lambda: read_memory_index(memory_index_path(self.papers)))

    def test_templates_and_outputs(self) -> None:
        templates = templates_folder(self.papers, _TOOL)
        name, *_ = template_names(templates)
        self.refused(templates.parent, lambda: templates_folder(self.papers),
                     lambda: templates_folder(self.papers, _TOOL))
        self.refused(templates, lambda: templates_folder(self.papers, _TOOL),
                     lambda: template_names(templates),
                     lambda: load_template(name, templates, TEMPLATE_RULES))
        self.refused(self.papers / "outputs",
                     lambda: output_folder(self.papers))

    def test_sources(self) -> None:
        paper = self.root / "paper.md"
        paper.write_text("# Paper\n", encoding="utf-8")
        inside = self.papers / "sources" / "articles"
        inside.mkdir()
        self.refused(inside, lambda: _copy_file(paper, inside / "paper.md"))
        # A folder that somebody wants to add is no folder of the project.
        added = self.root / "library"
        added.mkdir()
        self.link(added)
        with self.assertRaisesRegex(
                ValueError, "Do not add a link or a junction: "):
            preview_project_sources(open_project(self.papers), [added])


class TestFoldersThatLookLikeJunctions(ProjectFolderCases, LinkedFolderCases):

    def setUp(self) -> None:
        self.linked: set[Path] = set()
        super().setUp()
        self.enterContext(patch.object(
            Path, "is_junction", autospec=True,
            side_effect=lambda path: path in self.linked))

    def link(self, folder: Path) -> None:
        self.linked.add(folder)

    def unlink(self, folder: Path) -> None:
        self.linked.remove(folder)


class TestSymbolicLinks(ProjectFolderCases, LinkedFolderCases):

    def link(self, folder: Path) -> None:
        folder.rename(self.behind)
        try:
            folder.symlink_to(self.behind, target_is_directory=True)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symbolic links are not available: {error}")

    def unlink(self, folder: Path) -> None:
        folder.unlink()
        self.behind.rename(folder)


@unittest.skipUnless(os.name == "nt", "Junctions are folders of Windows")
class TestJunctions(ProjectFolderCases, LinkedFolderCases):

    def link(self, folder: Path) -> None:
        folder.rename(self.behind)
        subprocess.run(["cmd", "/c", "mklink", "/J", str(folder),
                        str(self.behind)], check=True, capture_output=True)
        self.assertTrue(folder.is_junction())

    def unlink(self, folder: Path) -> None:
        folder.rmdir()
        self.behind.rename(folder)


if __name__ == "__main__":
    unittest.main()
