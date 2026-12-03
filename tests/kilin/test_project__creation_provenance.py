"""Verify creation provenance independently of editable project settings.

These tests use real project creation and publication without loading models.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from configparser import ConfigParser
from dataclasses import FrozenInstanceError, asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import kilin
from kilin.project import configure_project, _read_project


class TestProjectCreationProvenance(unittest.TestCase):
    """Keep origin metadata separate from current runtime settings."""

    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.destination = self.root / "workspace"

    @staticmethod
    def _parser(project):
        parser = ConfigParser()
        parser.read(project.root / "profile.ini", encoding="utf-8")
        return parser

    @staticmethod
    def _save(project, parser):
        with (project.root / "profile.ini").open("w", encoding="utf-8") as f:
            parser.write(f)

    def test_all_creation_paths_publish_actual_identity(self):
        source = self.root / "original"
        source.mkdir()
        (source / "example.py").write_text("x = 1\n", encoding="utf-8")
        info = kilin.project_type_catalog()["code"]
        expected = kilin.ProjectCreationProvenance(
            kilin.__version__, "code", info.version, info.schema_version,
            info.sha256,
        )
        self.assertEqual(info.sha256,
                         sha256(info.path.read_bytes()).hexdigest())
        projects = (
            kilin.initialize_project(self.destination, "code"),
            kilin.prepare_sources_workspace([], "code", self.root / "empty"),
            kilin.prepare_project_workspace(source, "code", self.root / "m"),
        )
        for project in projects:
            with self.subTest(root=project.root):
                self.assertEqual(project.creation_provenance, expected)
                self.assertEqual(kilin.open_project(project.root), project)
                self.assertEqual(dict(self._parser(project)["metadata"]),
                                 {k: str(v) for k, v in
                                  asdict(expected).items()})
                self.assertNotIn("creation_provenance",
                                 asdict(project.profile))
        with self.assertRaises(FrozenInstanceError):
            expected.created_with_kilin = "9.9.9"

    def test_edits_relocation_and_runtime_upgrade_do_not_change_origin(self):
        project = kilin.initialize_project(self.destination, "code")
        expected = project.creation_provenance
        with patch.object(kilin, "__version__", "9.9.9"):
            updated = configure_project(project.root, {"temperature": 0.8})
            self.assertEqual(updated.creation_provenance, expected)
            self.assertEqual(updated.profile.temperature, 0.8)
            newer = kilin.initialize_project(self.root / "new", "code")
        self.assertEqual(newer.creation_provenance.created_with_kilin,
                         "9.9.9")
        with self.assertRaisesRegex(ValueError, "Unknown project setting"):
            configure_project(project.root, {"created_with_kilin": "2.0.0"})
        target = self.root / "relocated"
        project.root.rename(target)
        relocated = kilin.open_project(target)
        self.assertEqual(relocated.creation_provenance, expected)
        self.assertEqual(dict(self._parser(relocated)["metadata"]),
                         {k: str(v) for k, v in asdict(expected).items()})

    def test_absent_metadata_is_rejected_without_writing(self):
        project = kilin.initialize_project(self.destination, "code")
        parser = self._parser(project)
        parser.remove_section("metadata")
        self._save(project, parser)
        path = project.root / "profile.ini"
        before = path.read_bytes()
        for read in (
            lambda: kilin.open_project(project.root),
            lambda: _read_project(project.root, require_registered_type=False),
            lambda: configure_project(project.root, {"temperature": 0.4}),
        ):
            with self.subTest(read=read):
                with self.assertRaisesRegex(ValueError, "metadata"):
                    read()
                self.assertEqual(path.read_bytes(), before)
                self.assertFalse(self._parser(project).has_section("metadata"))

    def test_historical_versions_are_preserved_without_catalog_access(self):
        project = kilin.initialize_project(self.destination, "code")
        parser = self._parser(project)
        parser["metadata"] = {
            "created_with_kilin": "0.0.1",
            "created_with_project_type": "removed-type",
            "created_with_project_type_version": "0.0.2-beta.1",
            "created_with_project_type_schema_version": "99",
            "created_with_project_type_sha256": "a" * 64,
        }
        self._save(project, parser)
        with patch("kilin.project.project_type_catalog",
                   side_effect=AssertionError("historical catalog access")):
            reopened = _read_project(project.root,
                                     require_registered_type=False)
        self.assertEqual(reopened.creation_provenance,
                         kilin.ProjectCreationProvenance(
                             "0.0.1", "removed-type", "0.0.2-beta.1", 99,
                             "a" * 64,
                         ))

    def test_project_objects_require_creation_provenance(self):
        project = kilin.initialize_project(self.destination, "code")
        fields = {name: getattr(project, name) for name in (
            "root", "source", "indexes", "logs", "profile",
        )}
        with self.assertRaisesRegex(TypeError, "creation_provenance"):
            kilin.QAProject(**fields)
        for value in (None, {}, "unknown"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "creation_provenance"):
                    replace(project, creation_provenance=value)

    def test_historical_application_release_forms_are_preserved(self):
        project = kilin.initialize_project(self.destination, "code")
        parser = self._parser(project)
        path = project.root / "profile.ini"
        for version in ("0.0.1", "0.0.1b1", "9.9.9rc2"):
            with self.subTest(version=version):
                parser.set("metadata", "created_with_kilin", version)
                self._save(project, parser)
                before = path.read_bytes()
                reopened = kilin.open_project(project.root)
                self.assertEqual(
                    reopened.creation_provenance.created_with_kilin,
                    version,
                )
                self.assertEqual(path.read_bytes(), before)

    def test_invalid_runtime_version_does_not_publish_project(self):
        with patch.object(kilin, "__version__", "not-a-version"):
            with self.assertRaisesRegex(ValueError, "created_with_kilin"):
                kilin.initialize_project(self.destination, "code")
        self.assertFalse(self.destination.exists())
        created = kilin.initialize_project(self.destination, "code")
        self.assertIsNotNone(created.creation_provenance)

    def test_new_runtime_uses_updated_type_but_retains_previous_origin(self):
        plugins = self.root / "plugins"
        directory = plugins / "project_types"
        directory.mkdir(parents=True)
        definition = directory / "example-type.json"
        raw = kilin.project_type_raw("code")
        raw["version"] = "0.4.0"
        definition.write_text(json.dumps(raw), encoding="utf-8")
        original_digest = sha256(definition.read_bytes()).hexdigest()
        env = dict(os.environ, KILIN_PLUGINS_DIR=str(plugins),
                   KILIN_PREFERENCES_FILE=str(self.root / "defaults.json"),
                   PYTHONPATH=str(Path(kilin.__file__).resolve().parents[1]))
        script = """
from dataclasses import asdict
import json
from pathlib import Path
import sys
import kilin
root = Path(sys.argv[1])
if sys.argv[2] == "create":
    project = kilin.initialize_project(root / "old", "example-type")
    print(json.dumps(asdict(project.creation_provenance)))
else:
    old = kilin.open_project(root / "old")
    new = kilin.initialize_project(root / "new", "example-type")
    print(json.dumps([asdict(old.creation_provenance),
                      asdict(new.creation_provenance)]))
"""
        def run(mode):
            result = subprocess.run(
                [sys.executable, "-B", "-c", script, str(self.root), mode],
                env=env, cwd=self.root, capture_output=True, text=True,
                timeout=60, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)

        previous = run("create")
        self.assertEqual(previous["created_with_project_type_version"],
                         "0.4.0")
        self.assertEqual(previous["created_with_project_type_sha256"],
                         original_digest)
        raw["version"] = "0.5.0"
        definition.write_text(json.dumps(raw), encoding="utf-8")
        old, new = run("reopen")
        self.assertEqual(old, previous)
        self.assertEqual(new["created_with_project_type_version"], "0.5.0")
        self.assertEqual(new["created_with_project_type_sha256"],
                         sha256(definition.read_bytes()).hexdigest())
        self.assertNotEqual(old["created_with_project_type_sha256"],
                            new["created_with_project_type_sha256"])

    def test_malformed_provenance_fails_without_writing(self):
        project = kilin.initialize_project(self.destination, "code")
        original = self._parser(project)
        path = project.root / "profile.ini"
        for name, value in (
            ("created_with_kilin", None),
            ("created_with_kilin", ""),
            ("created_with_kilin", "not-a-version"),
            ("created_with_kilin", "0.1"),
            ("created_with_kilin", "v0.1.0"),
            ("created_with_kilin", "0.01.0"),
            ("created_with_kilin", "0.1.0-beta.2"),
            ("created_with_kilin", "0.1.0b0"),
            ("created_with_kilin", "0.1.0rc01"),
            ("created_with_kilin", "0.1.0a1"),
            ("created_with_kilin", "0.1.0.dev1"),
            ("created_with_kilin", "0.1.0.post1"),
            ("created_with_kilin", "0.1.0+local"),
            ("created_with_kilin", "1!0.1.0"),
            ("created_with_kilin", "0.1.\u0661"),
            ("created_with_project_type", None),
            ("created_with_project_type", "Invalid Name"),
            ("created_with_project_type_version", None),
            ("created_with_project_type_schema_version", None),
            ("created_with_project_type_sha256", None),
            ("created_with_project_type_version", "1.0"),
            ("created_with_project_type_schema_version", "1.0"),
            ("created_with_project_type_sha256", "unknown"),
        ):
            with self.subTest(field=name, value=value):
                parser = ConfigParser()
                parser.read_dict(original)
                if value is None:
                    parser.remove_option("metadata", name)
                else:
                    parser.set("metadata", name, value)
                self._save(project, parser)
                before = path.read_bytes()
                with self.assertRaisesRegex(ValueError, name):
                    kilin.open_project(project.root)
                self.assertEqual(path.read_bytes(), before)
                with patch("kilin.project.project_type_catalog",
                           side_effect=AssertionError("catalog access")):
                    with self.assertRaisesRegex(ValueError, name):
                        _read_project(project.root,
                                      require_registered_type=False)
                self.assertEqual(path.read_bytes(), before)
                with self.assertRaisesRegex(ValueError, name):
                    configure_project(project.root, {"temperature": 0.4})
                self.assertEqual(path.read_bytes(), before)

    def test_failed_publication_does_not_leave_origin_metadata(self):
        with patch("kilin.project.atomic_create_text",
                   side_effect=OSError("publication failed")):
            with self.assertRaisesRegex(OSError, "publication failed"):
                kilin.initialize_project(self.destination, "code")
        self.assertFalse((self.destination / "profile.ini").exists())
        self.assertFalse((self.destination / ".kilin-creating").exists())
        created = kilin.initialize_project(self.destination, "code")
        self.assertIsNotNone(created.creation_provenance)


if __name__ == "__main__":
    unittest.main()
