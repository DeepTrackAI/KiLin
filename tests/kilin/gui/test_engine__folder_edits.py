"""Change files in ``outputs/`` and ``templates/`` from the page.

What the core checks for each path is tested in ``test_project_files.py``.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import unittest

from tests.kilin.gui._engine_support import EngineRecordingFixture


class TestFolderEdits(EngineRecordingFixture):

    def setUp(self) -> None:
        super().setUp()
        self.mine = self.root / "mine.md"
        self.mine.write_text("Mine.\n", encoding="utf-8")
        self.events.clear()

    def _edit(self, *arguments: str, **options: object) -> dict:
        """Send one edit, and return the only event that follows."""
        self.events.clear()
        self.engine.edit_folder(*arguments, **options)
        self.assertEqual(len(self.events), 1, self.events)
        return self.events[0]

    def _read(self, path: str) -> str:
        return (self.workspace / path).read_text(encoding="utf-8")

    def test_each_edit_is_done_recorded_and_shown(self) -> None:
        for operation, options, paths in (
            ("mkdir", {"name": "drafts"}, ["outputs/drafts"]),
            ("add", {"paths": [str(self.mine)]}, ["outputs/mine.md"]),
            # A second one gets its own name, except when it replaces.
            ("add", {"paths": [str(self.mine)]}, ["outputs/mine-2.md"]),
            ("add", {"paths": [str(self.mine)], "replace": True},
             ["outputs/mine.md"]),
            ("replace", {"path": "outputs/mine.md",
                         "source": str(self.root / "source.txt")},
             ["outputs/mine.md"]),
            ("remove", {"paths": ["outputs/drafts", "outputs/mine-2.md"]},
             ["outputs/drafts", "outputs/mine-2.md"]),
        ):
            with self.subTest(operation=operation, options=options):
                event = self._edit("outputs", operation, **options)
                self.assertEqual(
                    (event["event"], event["folder"], event["operation"],
                     event["paths"]),
                    ("folder_changed", "outputs", operation, paths))
                self.assertEqual(self.project_details(
                    f"gui.folder.{operation}")[-1]["paths"], paths)
        self.assertIn("outputs/mine.md", event["workspace_files"])
        self.assertNotIn("outputs/mine-2.md", event["workspace_files"])
        self.assertFalse((self.workspace / "outputs/drafts").exists())
        self.assertEqual(self._read("outputs/mine.md"), "Original evidence.\n")

    def test_edit_of_a_folder_inside_templates(self) -> None:
        self._edit("templates", "mkdir", name="paper")
        event = self._edit(
            "templates/paper", "add", paths=[str(self.mine)])
        self.assertEqual(event["paths"], ["templates/paper/mine.md"])
        self.assertEqual(self._read("templates/paper/mine.md"), "Mine.\n")

    def test_refused_edits_change_nothing(self) -> None:
        self._edit("outputs", "add", paths=[str(self.mine)])
        before = sorted(self.workspace.glob("[ot]*/**/*"))
        for arguments, options, reason in (
            (("outputs", "add"), {"paths": "one.md"}, "Choose files"),
            (("sources", "add"), {"paths": [str(self.mine)]}, "outputs"),
            (("outputs", "mkdir"), {}, "Choose a new directory name."),
            (("outputs", "mkdir"), {"name": "../up"}, ""),
            (("outputs", "replace"), {"path": "outputs/mine.md"},
             "Choose a file and its replacement."),
            (("outputs", "replace"),
             {"path": "templates/a.md", "source": str(self.mine)},
             "Only files in outputs/ can be edited."),
            (("outputs", "remove"),
             {"paths": ["outputs/mine.md", "templates/a.md"]},
             "Only files in outputs/ can be deleted."),
            (("outputs", "rename"), {}, "Unknown operation: rename."),
        ):
            with self.subTest(arguments=arguments, options=options):
                event = self._edit(*arguments, **options)
                self.assertEqual(event["event"], "error")
                self.assertTrue(event["message"].startswith(
                    f"Could not change {arguments[0]}/: "), event)
                self.assertIn(reason, event["message"])
        self.assertEqual(sorted(self.workspace.glob("[ot]*/**/*")), before)
        self.assertEqual(self._read("outputs/mine.md"), "Mine.\n")
        self.assertTrue(Path(self.mine).is_file())


if __name__ == "__main__":
    unittest.main()
