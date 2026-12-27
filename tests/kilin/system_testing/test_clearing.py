"""Verify that clearing removes exactly the files that it should."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.system_testing.clearing import (
    clear_originals, clear_replays, clear_transcripts,
)
from kilin.system_testing.suite import Suite
from kilin.system_testing.transcripts import generated_marker

STEM, OTHER = "010_hello", "020_papers"
ORIGINAL = {
    f"workspaces/{STEM}_original/sources/a.md",
    f"workspaces/{STEM}_reference.json", f"workspaces/{STEM}_baseline.json",
    f"workspaces/{STEM}_recording/profile.ini",
    f"_recordings/{STEM}_recording/profile.ini",
    f"_recordings/{STEM}_relocated_recording/profile.ini"}
REPLAY = {f"workspaces/{STEM}_replay/profile.ini"} | {
    f"workspaces/{STEM}{suffix}" for suffix in (
        "_comparison.json", "_comparison.md", "_analysis.md", ".ipynb",
        "_answers.ipynb")}
ARCHIVE = {f"_replay_archive/{STEM}_replay-20261225/{STEM}_replay/a.ini"}
SUMMARIES = {f"workspaces/{name}.{suffix}" for name in (
    "_batch_summary", "_suite_summary") for suffix in ("json", "md")}
# What a user made, or what belongs to nobody.
KEPT = {
    f"workspaces/{STEM}_generator.ipynb", f"workspaces/{STEM}_fixtures/a.md",
    f"workspaces/{OTHER}_generator.ipynb", f"workspaces/{STEM}_notes.md",
    f"workspaces/{OTHER}_original/a.md", f"workspaces/{OTHER}_replay/a.md",
    "workspaces/030_manual_original/a.md", f"comments/{STEM}_anna.json",
    f"_replay_archive/{STEM}_replay-mine/a.ini", "transcripts/NOTES.md",
    f"_replay_archive/{OTHER}_replay-20261225/{OTHER}_replay/a.ini",
    f"_run_bundles/{STEM}.zip", "suite.py"}
PAGES = {f"transcripts/{STEM}.md", f"transcripts/{OTHER}.md",
         "transcripts/040_gone.md", "transcripts/README.md",
         "transcripts/COMMENTS.md"}


class TestClearing(unittest.TestCase):

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.suite = Suite(self.root)
        self.all = ORIGINAL | REPLAY | ARCHIVE | SUMMARIES | KEPT | PAGES
        for name in self.all:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{generated_marker()}\n" if name in PAGES
                            else "Mine.\n", encoding="utf-8")

    def _files(self):
        return {path.relative_to(self.root).as_posix()
                for path in self.root.rglob("*") if path.is_file()}

    def _clear(self, function, *arguments, **options):
        with redirect_stdout(StringIO()) as output:
            paths = function(self.suite, *arguments, **options)
        self.output = output.getvalue()
        return paths

    def test_originals(self):
        self._clear(clear_originals, [STEM])
        self.assertEqual(self._files(), self.all - ORIGINAL - SUMMARIES)
        self.assertIn(f"removed   workspaces/{STEM}_original\n", self.output)
        self.assertIn("10 files and folders removed.", self.output)
        self.assertEqual(self._clear(clear_originals, [STEM]), [])
        self.assertIn("Nothing to remove.", self.output)

    def test_originals_without_a_recipe_are_kept(self):
        self._clear(clear_originals)
        self.assertEqual(self._files(), self.all - ORIGINAL - SUMMARIES
                         - {f"workspaces/{OTHER}_original/a.md"})

    def test_replays(self):
        self._clear(clear_replays, (STEM,))
        self.assertEqual(self._files(), self.all - REPLAY - SUMMARIES)
        self._clear(clear_replays, [STEM], archives=True)
        self.assertEqual(self._files(),
                         self.all - REPLAY - SUMMARIES - ARCHIVE)

    def test_transcripts(self):
        # Pages that another script of the suite has written count too.
        path = self.root / f"transcripts/{OTHER}.md"
        path.write_text(generated_marker("show.py") + "\n\n# Page\n",
                        encoding="utf-8")
        notes = self.root / "transcripts" / "NOTES.md"
        self._clear(clear_transcripts, [STEM])
        self.assertEqual(self._files(), self.all - {
            f"transcripts/{STEM}.md", "transcripts/README.md",
            "transcripts/COMMENTS.md"})
        self._clear(clear_transcripts)
        self.assertEqual(self._files(), self.all - PAGES)
        self.assertEqual(notes.read_text(encoding="utf-8"), "Mine.\n")
        self.assertIn("kept      transcripts/NOTES.md (not generated)",
                      self.output)

    def test_list_only(self):
        for function in (clear_originals, clear_replays, clear_transcripts):
            paths = self._clear(function, delete=False)
            self.assertTrue(paths)
            self.assertIn("would go", self.output)
            self.assertIn(f"{len(paths)} files and folders would be removed.",
                          self.output)
            self.assertEqual(self._files(), self.all)

    def test_unknown_experiments(self):
        for function in (clear_originals, clear_replays, clear_transcripts):
            with self.assertRaisesRegex(ValueError, "050_none"):
                self._clear(function, [STEM, "050_none"])
            with self.assertRaisesRegex(ValueError, "list of names"):
                self._clear(function, STEM)
            self.assertEqual(self._clear(function, []), [])
        self.assertEqual(self._files(), self.all)

    def test_nothing_is_removed_if_one_path_is_wrong(self):
        path = self.root / f"workspaces/{STEM}_reference.json"
        path.unlink()
        path.mkdir()
        with self.assertRaisesRegex(ValueError, "No file"):
            self._clear(clear_originals, [STEM])
        self.assertEqual(self._files(), self.all - {
            f"workspaces/{STEM}_reference.json"})

    def test_links_are_not_followed(self):
        with TemporaryDirectory() as folder:
            outside = Path(folder) / "outside"
            outside.mkdir()
            (outside / f"{STEM}.md").write_text(generated_marker() + "\n")
            try:
                (self.root / "link").symlink_to(outside,
                                                target_is_directory=True)
            except OSError:
                self.skipTest("Links are not available.")
            replay = self.root / f"workspaces/{STEM}_replay"
            (replay / "profile.ini").unlink()
            replay.rmdir()
            (self.root / "link").rename(replay)
            with self.assertRaisesRegex(ValueError, "link is not removed"):
                self._clear(clear_replays, [STEM])
            for path in (self.root / "transcripts").iterdir():
                path.unlink()
            (self.root / "transcripts").rmdir()
            replay.rename(self.root / "transcripts")
            with self.assertRaisesRegex(ValueError, "link is not removed"):
                self._clear(clear_transcripts)
            self.assertTrue((outside / f"{STEM}.md").is_file())


if __name__ == "__main__":
    unittest.main()
