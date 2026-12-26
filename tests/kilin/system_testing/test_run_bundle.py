"""Test the zip with the files of a system-test run."""

# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from kilin.system_testing import run_bundle
from kilin.system_testing.run_bundle import (
    reference_source, run_name, save_run_bundle,
)


STEM = "010_hello_world"
SOURCE = {"path": "kilin", "version": "0.1.0b4", "package_sha256": "0" * 64,
          "git_revision": "617e704ac2c3", "git_dirty": False,
          "git_branch": "gv/v0.1.0b4-4-info-workflows2"}
SUITE = {"path": "suite", "git_revision": "abc1234", "git_branch": "main",
         "git_dirty": False}
BETA_3 = {"version": "0.1.0b3", "git_revision": "401b778" + "0" * 33,
          "git_dirty": False}


class RunFiles(unittest.TestCase):
    """The files that one finished run of an experiment leaves."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.workspaces = self.root / "workspaces"
        for name in (
            "workspaces/_batch_summary.md",
            f"workspaces/{STEM}_reference.json",
            f"workspaces/{STEM}_original/logs/traces/project.json",
            f"workspaces/{STEM}_original/logs/traces/.sequence.json.lock",
            f"workspaces/{STEM}_original/sources/paper.pdf",
            f"workspaces/{STEM}_replay/outputs/report.md",
            f"workspaces/{STEM}_replay/sources.json",
            f"transcripts/{STEM}.md", "transcripts/020_other.md",
            "comments/note.json", "plugins/run/summary.md",
        ):
            self.write(name, "{}")
        self.comparison(STEM, "0.1.0b2")
        self.comparison("020_other", "0.1.0b2")

    def write(self, name: str, text: str) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def comparison(self, stem: str, *versions: str) -> None:
        self.write(f"workspaces/{stem}_comparison.json", json.dumps({
            "original": {"environments": [
                {"packages": {"kilin": v}} for v in versions]}}))

    def content(self, path: Path) -> tuple[set, dict]:
        with ZipFile(path) as bundle:
            self.assertIsNone(bundle.testzip())
            return (set(bundle.namelist()) - {"MANIFEST.json"},
                    json.loads(bundle.read("MANIFEST.json")))


class TestBundle(RunFiles):
    """A bundle holds one run and says where it comes from."""

    def test_name_files_and_manifest(self):
        path = save_run_bundle(
            self.root, iter([STEM]), SOURCE, recorded={STEM: BETA_3},
            suite=SUITE, extra=["comments", self.root / "plugins",
                                "comments/note.json", "not/there.json"])
        self.assertEqual(path.parent, self.root / "_run_bundles")
        self.assertEqual(path.name, (
            "KiLin 0.1.0b3 401b778 vs KiLin 0.1.0b4 "
            "gv-v0.1.0b4-4-info-workflows2 617e704.zip"))
        names, manifest = self.content(path)
        self.assertEqual(names, {
            "workspaces/_batch_summary.md",
            f"workspaces/{STEM}_comparison.json",
            f"workspaces/{STEM}_reference.json",
            f"workspaces/{STEM}_original/logs/traces/project.json",
            f"workspaces/{STEM}_replay/outputs/report.md",
            f"workspaces/{STEM}_replay/sources.json",
            f"transcripts/{STEM}.md",
            "comments/note.json", "plugins/run/summary.md"})
        self.assertEqual(set(manifest["files"]), names)
        self.assertEqual(len(manifest["files"]), len(names))
        self.assertEqual(manifest["reference"],
                         {**BETA_3, "git_branch": None, "mixed": []})
        self.assertEqual(manifest["replay"], SOURCE)
        self.assertEqual(manifest["suite"], SUITE)
        self.assertEqual(manifest["experiments"], [STEM])
        self.assertTrue(manifest["traces"])
        self.assertEqual(manifest["name"], path.stem)
        self.assertFalse(list(path.parent.glob("*.partial")))

    def test_without_traces_and_without_a_suite(self):
        names, manifest = self.content(save_run_bundle(
            self.root, [STEM], SOURCE, traces=False))
        self.assertFalse([n for n in names if "_original/" in n
                          or "_replay/" in n])
        self.assertIsNone(manifest["suite"])
        self.assertFalse(manifest["traces"])
        self.assertEqual(manifest["reference"]["version"], "0.1.0b2")

    def test_earlier_bundles_are_kept(self):
        paths = [save_run_bundle(self.root, [STEM], SOURCE, traces=False)
                 for _ in range(4)]
        self.assertEqual(len(set(paths)), 4)
        self.assertTrue(all(path.is_file() for path in paths))
        self.assertTrue(all(path.name.startswith(paths[0].stem + " ")
                            for path in paths[1:]))

    def test_files_outside_the_repository_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Not in the test repos"):
            save_run_bundle(self.root / "workspaces", [STEM], SOURCE,
                            extra=["../comments"])

    def test_an_interrupted_bundle_leaves_nothing(self):
        with patch.object(run_bundle.ZipFile, "write",
                          side_effect=OSError("disk full")), \
                self.assertRaisesRegex(OSError, "disk full"):
            save_run_bundle(self.root, [STEM], SOURCE)
        self.assertEqual(list((self.root / "_run_bundles").iterdir()), [])


class TestReferenceSource(RunFiles):
    """The references are named only as far as something records them."""

    def test_comparison_tells_the_version_only(self):
        self.assertEqual(reference_source(self.workspaces, [STEM]), {
            "version": "0.1.0b2", "git_revision": None, "git_dirty": None,
            "git_branch": None, "mixed": []})

    def test_references_of_several_versions(self):
        source = reference_source(self.workspaces, [STEM, "020_other"],
                                  recorded={STEM: BETA_3})
        self.assertIsNone(source["version"])
        self.assertEqual([s["version"] for s in source["mixed"]],
                         ["0.1.0b3", "0.1.0b2"])
        self.assertTrue(run_name(source, SOURCE).startswith(
            "KiLin mixed references vs KiLin 0.1.0b4 "))

    def test_unknown_references(self):
        self.write("workspaces/030_broken_comparison.json", "[]")
        self.write("workspaces/040_broken_comparison.json", "{")
        self.comparison("050_two", "0.1.0b2", "0.1.0b3")
        source = reference_source(self.workspaces, [
            "030_broken", "040_broken", "050_two", "060_missing"])
        self.assertEqual(source, {
            "version": None, "git_revision": None, "git_dirty": None,
            "git_branch": None, "mixed": []})

    def test_branch_or_tag_of_the_reference_commit(self):
        for name, shown in (("remotes/origin/gv/topic", "gv/topic"),
                            ("tags/v0.1.0b3^0", "v0.1.0b3"),
                            ("develop", "develop"), (None, None), ("", None)):
            with self.subTest(name=name), patch.object(
                    run_bundle, "_git", return_value=name) as git:
                source = reference_source(
                    self.workspaces, [STEM], recorded={STEM: BETA_3},
                    checkout=self.root)
                self.assertEqual(source["git_branch"], shown)
                self.assertEqual(git.call_args.args[-1],
                                 BETA_3["git_revision"])
        with patch.object(run_bundle, "_git") as git:
            reference_source(self.workspaces, [STEM], checkout=self.root)
            git.assert_not_called()


class TestRunName(unittest.TestCase):
    """A name is readable and valid as a file name."""

    def test_local_changes_and_unknown_references(self):
        self.assertEqual(
            run_name({"mixed": []}, {**SOURCE, "git_dirty": True,
                                     "git_branch": None}),
            "KiLin unknown vs KiLin 0.1.0b4 617e704-dirty")

    def test_release_tag_is_not_repeated(self):
        self.assertEqual(
            run_name({**BETA_3, "git_branch": "v0.1.0b3"},
                     {"version": "0.1.0", "git_branch": "a:b\\c?*"}),
            "KiLin 0.1.0b3 401b778 vs KiLin 0.1.0 a-b-c")


if __name__ == "__main__":
    unittest.main()
