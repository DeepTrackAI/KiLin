"""Check the files that say who owns the sources of a project.

``sources.json`` stands for imported files, ``source_snapshot.json`` for the
mirror of a folder. An entry that is no ordinary file, or a record that is not
valid, is refused and never taken for a missing one.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
import unittest

from kilin._source_ownership import source_ownership, validate_mirror_manifest


class TestSourceOwnership(unittest.TestCase):

    def setUp(self) -> None:
        """Make a folder for the projects and what stands beside them."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()

    def _project(self) -> Path:
        """Make a project folder without any metadata."""

        return Path(mkdtemp(dir=self.folder))

    def test_an_ordinary_file_names_the_owner_without_being_read(self):
        self.assertIsNone(source_ownership(self._project()))
        for name, owner in (
            ("sources.json", "imports"), ("source_snapshot.json", "mirror"),
        ):
            with self.subTest(name=name):
                root = self._project()
                (root / name).write_text("no JSON", encoding="utf-8")
                self.assertEqual(source_ownership(root), owner)

    def test_ownership_metadata_links_and_directories_are_not_missing(self):
        file = self.folder / "outside.json"
        file.write_text("{}", encoding="utf-8")
        for name in ("sources.json", "source_snapshot.json"):
            for target in (None, file, self.folder / "missing.json"):
                with self.subTest(name=name, target=target):
                    root = self._project()
                    if target is None:
                        (root / name).mkdir()
                    else:
                        try:
                            (root / name).symlink_to(target)
                        except (OSError, NotImplementedError):
                            self.skipTest("Links to files are not allowed")
                    with self.assertRaisesRegex(
                        ValueError, f"must be a regular file: {name}"
                    ):
                        source_ownership(root)


class TestMirrorManifest(unittest.TestCase):

    def test_invalid_content_record_is_rejected_without_disk_inference(self):
        folder = Path.cwd() / "a folder that does not exist"
        valid = {"size_bytes": 1, "sha256": "0" * 64}
        value = {
            "format_version": 1, "source_directory": str(folder),
            "files": {"a.py": valid},
        }
        self.assertIs(validate_mirror_manifest(value), value)
        for change in (
            {"size_bytes": True}, {"size_bytes": -1},
            {"sha256": "not a digest"}, {"mtime": 0},
        ):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    validate_mirror_manifest(
                        {**value, "files": {"a.py": {**valid, **change}}}
                    )


if __name__ == "__main__":
    unittest.main()
