"""Test which source code a system-test run is attributed to."""

# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0103:invalid-name
# pylint: disable=protected-access

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import kilin
from kilin.system_testing import source_identity
from kilin.system_testing.source_identity import (
    git_source, kilin_source, source_label,
)


@unittest.skipUnless(shutil.which("git"), "Git is not installed.")
class TestGitSource(unittest.TestCase):
    """The state of a checkout is its commit, branch and tracked changes."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def git(self, *arguments: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=T", "-c", "user.email=t@example.org",
             "-C", str(self.root), *arguments],
            check=True, capture_output=True, text=True).stdout.strip()

    def commit(self) -> str:
        self.git("init", "-q", "-b", "topic")
        (self.root / "a.txt").write_text("a", encoding="utf-8")
        self.git("add", "a.txt")
        self.git("commit", "-q", "-m", "First")
        return self.git("rev-parse", "HEAD")

    def test_branch_changes_and_detached_head(self):
        revision = self.commit()
        clean = {"path": str(self.root), "git_revision": revision,
                 "git_branch": "topic", "git_dirty": False}
        self.assertEqual(git_source(self.root), clean)
        (self.root / "untracked.txt").write_text("b", encoding="utf-8")
        self.assertEqual(git_source(str(self.root)), clean)
        (self.root / "a.txt").write_text("changed", encoding="utf-8")
        self.assertTrue(git_source(self.root)["git_dirty"])
        self.git("checkout", "-q", "--force", "--detach")
        self.assertEqual(git_source(self.root),
                         {**clean, "git_branch": None})

    def test_outside_a_checkout_and_without_git(self):
        nothing = {"path": str(self.root), "git_revision": None,
                   "git_branch": None, "git_dirty": None}
        with patch.object(source_identity, "_git", return_value=None):
            self.assertEqual(git_source(self.root), nothing)
        with patch.object(subprocess, "check_output",
                          side_effect=FileNotFoundError("git")):
            self.assertEqual(git_source(self.root), nothing)

    def test_unknown_changes_are_not_called_clean(self):
        with patch.object(source_identity, "_git",
                          side_effect=["1" * 40, "topic", None]):
            self.assertIsNone(git_source(self.root)["git_dirty"])


class TestKilinSource(unittest.TestCase):
    """A run may not go on with code that differs from what it imported."""

    def setUp(self):
        self.environment = {
            "kilin_version": "0.1.0b4", "package_sha256": "ab" * 32,
            "git_revision": "1" * 40, "git_dirty": False}
        for patched in (
            patch.object(source_identity, "_first_source", None),
            patch.object(source_identity, "_environment",
                         side_effect=lambda: dict(self.environment)),
            patch.object(source_identity, "_git",
                         side_effect=lambda *_: self.branch)):
            patched.start()
            self.addCleanup(patched.stop)
        self.branch = "gv/topic"

    def test_source_of_a_checkout(self):
        source = kilin_source()
        self.assertEqual(source, {
            "path": str(Path(kilin.__file__).resolve().parent),
            "version": "0.1.0b4", "package_sha256": "ab" * 32,
            "git_revision": "1" * 40, "git_branch": "gv/topic",
            "git_dirty": False})
        # The caller gets a copy and cannot change what is remembered.
        source["version"] = "other"
        self.assertEqual(kilin_source()["version"], "0.1.0b4")

    def test_source_of_an_installed_package_has_no_branch(self):
        self.environment.update(git_revision=None, git_dirty=None)
        self.assertIsNone(kilin_source()["git_branch"])
        source_identity._git.assert_not_called()

    def test_later_changes_are_refused(self):
        first = kilin_source()
        for change in ({"git_revision": "2" * 40}, {"git_dirty": True},
                       {"package_sha256": "cd" * 32}):
            before = dict(self.environment)
            self.environment.update(change)
            with self.subTest(change=change), \
                    self.assertRaisesRegex(RuntimeError, "changed on disk"):
                kilin_source()
            self.environment = before
        self.branch = "HEAD"
        with self.assertRaisesRegex(
                RuntimeError, r"gv/topic @ 1111111, clean → detached @ "):
            kilin_source()
        self.branch = "gv/topic"
        self.assertEqual(kilin_source(), first)


class TestRunningSource(unittest.TestCase):

    def test_the_package_of_this_test_run(self):
        with patch.object(source_identity, "_first_source", None):
            source = kilin_source()
            self.assertEqual(kilin_source(), source)
        self.assertEqual(source["version"], kilin.__version__)
        self.assertEqual(source["path"],
                         str(Path(kilin.__file__).resolve().parent))
        self.assertRegex(source["package_sha256"], r"^[0-9a-f]{64}$")


class TestLabel(unittest.TestCase):
    """One line is enough to recognize a source."""

    def test_labels(self):
        revision = {"git_revision": "ffdc289754af", "git_branch": "develop"}
        for source, label in (
            ({**revision, "git_dirty": False}, "develop @ ffdc289, clean"),
            ({**revision, "git_dirty": True},
             "develop @ ffdc289, with local changes"),
            ({**revision, "git_branch": None}, "detached @ ffdc289, clean"),
            ({"package_sha256": "ab" * 32},
             "installed package abababababab"),
            ({}, "not a Git checkout"),
        ):
            with self.subTest(label=label):
                self.assertEqual(source_label(source), label)


if __name__ == "__main__":
    unittest.main()
