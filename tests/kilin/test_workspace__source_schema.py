"""Validate the current managed-source ownership format at API boundaries.

Every ownership-dependent operation rejects unsupported or incomplete records
before changing source copies, originals, or project metadata. Empty and
partial inventories remain valid states after explicit operations or failures.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from kilin import workspace
from kilin.repository import scan_repository
from kilin.trace_logging import TraceConfig


class TestSourceOwnershipSchema(unittest.TestCase):
    """Exercise schema rejection without granting ownership by inference."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.original = self.root / "inputs"
        self.original.mkdir()
        for name in ("a.py", "b.py"):
            (self.original / name).write_text(name, encoding="utf-8")
        self.extra = self.root / "extra.py"
        self.extra.write_text("extra", encoding="utf-8")
        self.project = workspace.prepare_sources_workspace(
            [self.original], "code", self.root / "workspace"
        )
        self.manifest = self.project.root / "sources.json"
        self.valid = json.loads(self.manifest.read_text(encoding="utf-8"))

    def _tree(self) -> dict[str, bytes | None]:
        """Record all fixture files and directories around an operation."""

        return {
            path.relative_to(self.root).as_posix(): (
                path.read_bytes() if path.is_file() else None
            )
            for path in self.root.rglob("*")
        }

    def _save(self, payload: dict[str, object]) -> None:
        """Install one deliberate on-disk fixture without normalizing it."""

        self.manifest.write_text(json.dumps(payload), encoding="utf-8")

    def _write_sources(
        self, folder: Path, names: tuple[str, ...],
    ) -> list[Path]:
        """Create exact test spellings when the filesystem supports them."""

        folder.mkdir()
        try:
            for name in names:
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("selected", encoding="utf-8")
        except OSError as error:
            self.skipTest(f"Filesystem cannot represent test names: {error}")
        actual = {path.relative_to(folder).as_posix()
                  for path in folder.rglob("*") if path.is_file()}
        if actual != set(names):
            self.skipTest("Filesystem merges the requested test spellings.")
        return [folder / name for name in names]

    def _reject_at_boundaries(self, message: str) -> None:
        """Check every ownership consumer preserves the complete tree."""

        operations = {
            "import": partial(
                workspace.add_project_sources,
                self.project.root, [self.extra],
                trace=TraceConfig(enabled=True, failure_policy="raise"),
            ),
            "preview": partial(
                workspace.preview_project_sources,
                self.project, [self.extra],
            ),
            "changes": partial(workspace.find_source_changes, self.project),
            "sync": partial(workspace.sync_project_sources, self.project),
            "remove": partial(
                workspace.remove_workspace_sources, self.project,
                ["sources/inputs/a.py"],
            ),
            "versions": partial(workspace.list_source_versions, self.project),
            "selection": partial(
                workspace.include_explicit_imports, self.project,
                {"entries": [], "selected_files": []},
            ),
        }
        before = self._tree()
        for name, operation in operations.items():
            with self.subTest(operation=name):
                with self.assertRaisesRegex(ValueError, message):
                    operation()
                self.assertEqual(self._tree(), before)

    def test_every_current_field_is_required(self) -> None:
        """No operation supplies defaults for absent ownership fields."""

        for field in ("original", "name", "kind", "files", "stamps"):
            with self.subTest(field=field):
                payload = deepcopy(self.valid)
                del payload["sources"][0][field]
                self._save(payload)
                self._reject_at_boundaries("workspace source")

    def test_unknown_fields_are_rejected(self) -> None:
        """Unexpected persisted fields cannot acquire an implicit meaning."""

        for container in ("manifest", "source"):
            with self.subTest(container=container):
                payload = deepcopy(self.valid)
                target = payload if container == "manifest" else (
                    payload["sources"][0]
                )
                target["unknown"] = True
                self._save(payload)
                self._reject_at_boundaries("workspace source")

    def test_previous_and_coerced_versions_are_rejected(self) -> None:
        """Only exact integer generation two accepts ownership records."""

        for version in (1, 0, 3, True, False, 2.0, "2", None):
            with self.subTest(version=version):
                payload = deepcopy(self.valid)
                payload["version"] = version
                self._save(payload)
                self._reject_at_boundaries("format version")

    def test_duplicate_json_keys_are_rejected_at_every_depth(self) -> None:
        """Repeated manifest, record, or stamp fields are not normalized."""

        valid = json.dumps(self.valid)
        for field in ('"version": 2', '"kind": "folder"', '"size": 4'):
            with self.subTest(field=field):
                self.assertIn(field, valid)
                raw = valid.replace(field, f"{field}, {field}", 1)
                self.manifest.write_text(raw, encoding="utf-8")
                self._reject_at_boundaries("Repeated keys in sources.json")

    def test_invalid_kinds_are_rejected(self) -> None:
        """Current disk contents never repair missing or invalid kinds."""

        for kind in (None, "directory", "FILE", "", True, 1, [], {}):
            with self.subTest(kind=kind):
                payload = deepcopy(self.valid)
                payload["sources"][0]["kind"] = kind
                self._save(payload)
                self._reject_at_boundaries("source kind")

    def test_ancestor_and_descendant_cannot_both_be_files(self) -> None:
        """A file inventory cannot simultaneously own a parent directory."""

        payload = deepcopy(self.valid)
        payload["sources"][0].update(files=["a", "a/b.py"], stamps={})
        self._save(payload)
        self._reject_at_boundaries("files inventory")

    def test_noncanonical_record_paths_are_rejected(self) -> None:
        """Every path field shares canonical semantic identity rules."""

        for field in ("name", "files", "version_file", "version_path"):
            for value in (
                "a.py.", "a.py ", "notes:data.py", "a\t.py", "a\ud800.py",
            ):
                with self.subTest(field=field, value=value):
                    payload = deepcopy(self.valid)
                    record = payload["sources"][0]
                    if field == "name":
                        record["name"] = value
                    elif field == "files":
                        record.update(files=[value], stamps={})
                    else:
                        record["versions"] = [{
                            "file": value if field == "version_file"
                            else "a.py",
                            "path": ".kilin_versions/inputs/" + (
                                value if field == "version_path" else "a.py"
                            ),
                            "sha256": "0" * 64,
                        }]
                    self._save(payload)
                    self._reject_at_boundaries("workspace source")

    def test_effective_record_aliases_are_rejected(self) -> None:
        """Names, directory prefixes, and archives cannot alias each other."""

        for field in ("name", "files", "versions"):
            for first, second in (
                ("A.py", "a.py"), ("é.py", "e\u0301.py"),
                ("DIR/a.py", "dir/b.py"),
            ):
                if field == "name" and "/" in first:
                    continue
                with self.subTest(field=field, paths=(first, second)):
                    payload = deepcopy(self.valid)
                    record = payload["sources"][0]
                    if field == "name":
                        record["name"] = first
                        other = deepcopy(record)
                        other.update(name=second, original="/other")
                        payload["sources"].append(other)
                    elif field == "files":
                        record.update(files=[first, second], stamps={})
                    else:
                        record["versions"] = [{
                            "file": "a.py",
                            "path": f".kilin_versions/inputs/{name}",
                            "sha256": "0" * 64,
                        } for name in (first, second)]
                    self._save(payload)
                    self._reject_at_boundaries("Source path alias")
        payload = deepcopy(self.valid)
        payload["sources"][0]["name"] = ".KILIN_VERSIONS"
        self._save(payload)
        self._reject_at_boundaries("Source path alias")

    def test_retained_paths_cannot_own_another_versions_parent(self):
        """History cannot claim a path both as a file and as a directory."""

        payload = deepcopy(self.valid)
        payload["sources"][0]["versions"] = [{
            "file": "a.py", "path": f".kilin_versions/inputs/{name}",
            "sha256": "0" * 64,
        } for name in ("old.py", "old.py/child.py")]
        self._save(payload)
        self._reject_at_boundaries("source version paths")

    def test_effective_paths_obey_the_shared_length_bound(self) -> None:
        """An individually valid filename can exceed its managed identity."""

        payload = deepcopy(self.valid)
        payload["sources"][0].update(files=["a" * 4090], stamps={})
        self._save(payload)
        self._reject_at_boundaries("workspace source path")

    def test_import_preflights_every_selected_path_before_tracing(self):
        """A later unsafe selection cannot leave earlier copies or logs."""

        candidates = (
            ("notes:data.py",), ("nested./a.py",),
            ("A.py", "a.py"), ("é.py", "e\u0301.py"),
            ("DIR/a.py", "dir/b.py"),
        )
        for number, paths in enumerate(candidates):
            with self.subTest(paths=paths):
                folder = self.root / f"candidate_{number}"
                self._write_sources(folder, paths)
                before = self._tree()
                for operation in (
                    partial(workspace.preview_project_sources,
                            self.project, [self.extra, folder]),
                    partial(
                        workspace.add_project_sources, self.project.root,
                        [self.extra, folder], trace=TraceConfig(
                            enabled=True, failure_policy="raise"
                        ),
                    ),
                ):
                    with self.assertRaises(ValueError):
                        operation()
                    self.assertEqual(self._tree(), before)

    def test_new_source_names_cannot_alias_allocated_names(self) -> None:
        """Distinct source inputs must have distinct effective identities."""

        for number, names in enumerate((
            ("A.py", "a.py"), ("é.py", "e\u0301.py"),
        )):
            with self.subTest(names=names):
                folder = self.root / f"direct_{number}"
                sources = self._write_sources(folder, names)
                before = self._tree()
                for operation in (
                    partial(workspace.preview_project_sources,
                            self.project, sources),
                    partial(workspace.add_project_sources,
                            self.project.root, sources),
                ):
                    with self.assertRaisesRegex(ValueError, "path alias"):
                        operation()
                    self.assertEqual(self._tree(), before)

    def test_new_paths_cannot_alias_untracked_or_absent_owned_copies(self):
        """Effective ownership includes missing copies and local spellings."""

        for mode in ("untracked", "absent"):
            with self.subTest(mode=mode):
                candidate = "new.py" if mode == "untracked" else "A.py"
                source = self.original / candidate
                if source.exists():
                    self.skipTest("Filesystem merges source name case.")
                source.write_text("new original", encoding="utf-8")
                if mode == "untracked":
                    target = self.project.source / "inputs/NEW.py"
                    target.write_text("local content", encoding="utf-8")
                    if (target.parent / candidate).exists():
                        self.skipTest("Filesystem merges source name case.")
                else:
                    (self.project.source / "inputs/a.py").unlink()
                before = self._tree()
                trace = Mock()
                operations = (
                    partial(workspace.add_project_sources,
                            self.project.root, [self.original],
                            selected_files={str(self.original): [candidate]},
                            trace=trace),
                    partial(workspace.sync_project_sources, self.project,
                            decisions={
                                f"sources/inputs/{candidate}": "import"
                            },
                            trace=trace),
                )
                for operation in operations:
                    with self.assertRaisesRegex(ValueError, "path alias"):
                        operation()
                    self.assertEqual(self._tree(), before)
                    self.assertEqual(trace.mock_calls, [])
                source.unlink()
                if mode == "untracked":
                    target.unlink()

    def test_sync_preflights_new_paths_before_applying_any_decision(self):
        """Selected new originals cannot publish invalid ownership records."""

        for number, names in enumerate((
            ("notes:data.py",), ("New.py", "new.py"),
            ("é.py", "e\u0301.py"),
        )):
            with self.subTest(names=names):
                folder = self.original / f"new_{number}"
                self._write_sources(folder, names)
                decisions = {"sources/inputs/a.py": "replace"}
                for name in names:
                    decisions[f"sources/inputs/new_{number}/{name}"] = "import"
                (self.original / "a.py").write_text(
                    "updated", encoding="utf-8"
                )
                before = self._tree()
                trace = Mock()
                with self.assertRaises(ValueError):
                    workspace.sync_project_sources(
                        self.project, decisions=decisions, trace=trace
                    )
                self.assertEqual(self._tree(), before)
                self.assertEqual(trace.mock_calls, [])

    def test_sync_can_replace_a_deleted_owned_file_with_a_directory(self):
        """A tracked removal can clear the parent of an explicitly new file."""

        node = self.original / "node.py"
        node.write_text("old file", encoding="utf-8")
        workspace.add_project_sources(self.project.root, [self.original])
        node.unlink()
        node.mkdir()
        (node / "child.py").write_text("new child", encoding="utf-8")
        before = self._tree()
        trace = Mock()
        with self.assertRaisesRegex(ValueError, "file destinations"):
            workspace.sync_project_sources(self.project, decisions={
                "sources/inputs/node.py/child.py": "import",
            }, trace=trace)
        self.assertEqual(self._tree(), before)
        self.assertEqual(trace.mock_calls, [])
        result = workspace.sync_project_sources(self.project, decisions={
            "sources/inputs/node.py": "delete",
            "sources/inputs/node.py/child.py": "import",
        })
        self.assertEqual(result["deleted"], ["sources/inputs/node.py"])
        self.assertEqual(result["added"], ["sources/inputs/node.py/child.py"])
        copy = self.project.source / "inputs/node.py/child.py"
        self.assertEqual(copy.read_bytes(), b"new child")
        record = workspace._read_records(self.manifest)[0]
        self.assertNotIn("node.py", record["files"])
        self.assertIn("node.py/child.py", record["files"])

    def test_sync_cannot_clear_an_untracked_parent_file(self) -> None:
        """New descendants cannot displace local files without ownership."""

        node = self.original / "node.py"
        node.mkdir()
        (node / "child.py").write_text("new child", encoding="utf-8")
        (self.project.source / "inputs/node.py").write_text(
            "local file", encoding="utf-8"
        )
        before = self._tree()
        trace = Mock()
        with self.assertRaisesRegex(ValueError, "parent is not a directory"):
            workspace.sync_project_sources(self.project, decisions={
                "sources/inputs/node.py/child.py": "import",
            }, trace=trace)
        self.assertEqual(self._tree(), before)
        self.assertEqual(trace.mock_calls, [])

    def test_version_storage_is_preflighted_before_replacing_copies(self):
        """A reserved-directory alias cannot leave an earlier replacement."""

        for name in ("a.py", "b.py"):
            (self.original / name).write_text("updated", encoding="utf-8")
        (self.project.source / ".KILIN_VERSIONS").mkdir()
        before = self._tree()
        trace = Mock()
        with self.assertRaisesRegex(ValueError, "path alias"):
            workspace.sync_project_sources(self.project, decisions={
                "sources/inputs/a.py": "replace",
                "sources/inputs/b.py": "keep_both",
            }, trace=trace)
        self.assertEqual(self._tree(), before)
        self.assertEqual(trace.mock_calls, [])

    def test_missing_version_paths_remain_reserved_for_their_history(self):
        """A newly retained copy cannot reuse a saved but absent version."""

        payload = deepcopy(self.valid)
        digest = sha256(b"a.py").hexdigest()
        saved = {
            "file": "a.py",
            "path": f".kilin_versions/inputs/a__v0002__{digest[:12]}.py",
            "sha256": digest,
        }
        payload["sources"][0]["versions"] = [saved]
        self._save(payload)
        (self.original / "a.py").write_text("updated", encoding="utf-8")
        workspace.sync_project_sources(self.project, decisions={
            "sources/inputs/a.py": "keep_both",
        })
        record = workspace._read_records(self.manifest)[0]
        self.assertEqual(record["versions"][0], saved)
        self.assertEqual(len(record["versions"]), 2)
        self.assertNotEqual(record["versions"][1]["path"], saved["path"])
        self.assertFalse((self.project.source / saved["path"]).exists())
        retained = self.project.source / record["versions"][1]["path"]
        self.assertEqual(retained.read_bytes(), b"a.py")

    def test_new_archive_cannot_descend_through_a_missing_saved_version(self):
        """Absent history still owns its path as a file, never a directory."""

        folder = self.original / "nested"
        folder.mkdir()
        (folder / "a.py").write_text("nested", encoding="utf-8")
        workspace.add_project_sources(self.project.root, [self.original])
        payload = json.loads(self.manifest.read_text(encoding="utf-8"))
        payload["sources"][0]["versions"] = [{
            "file": "nested", "path": ".kilin_versions/inputs/nested",
            "sha256": "0" * 64,
        }]
        self._save(payload)
        (folder / "a.py").write_text("updated", encoding="utf-8")
        before = self._tree()
        trace = Mock()
        with self.assertRaisesRegex(ValueError, "file destinations"):
            workspace.sync_project_sources(self.project, decisions={
                "sources/inputs/nested/a.py": "keep_both",
            }, trace=trace)
        self.assertEqual(self._tree(), before)
        self.assertEqual(trace.mock_calls, [])

    def test_version_collision_after_preflight_preserves_untracked_bytes(self):
        """An occupied archive is neither adopted nor removed on failure."""

        original_archive = workspace._archive_source_version
        occupied = []

        def reserve_untracked(root, version, copy):
            path = root / "sources" / version["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"untracked version")
            occupied.append(path)
            return original_archive(root, version, copy)

        before = self.manifest.read_bytes()
        (self.original / "a.py").write_text("updated", encoding="utf-8")
        with patch("kilin.workspace._archive_source_version",
                   side_effect=reserve_untracked):
            with self.assertRaises(FileExistsError):
                workspace.sync_project_sources(self.project, decisions={
                    "sources/inputs/a.py": "keep_both",
                })
        self.assertEqual(occupied[0].read_bytes(), b"untracked version")
        self.assertEqual(self.manifest.read_bytes(), before)
        self.assertEqual((self.project.source / "inputs/a.py").read_bytes(),
                         b"a.py")

    def test_only_selected_effective_paths_participate_in_alias_checks(self):
        """A valid subset and independent source folders keep their names."""

        first = self.root / "first"
        second = self.root / "second"
        self._write_sources(first, ("A.py", "a.py"))
        self._write_sources(second, ("a.py", "e\u0301.py"))
        workspace.add_project_sources(
            self.project.root, [first, second], selected_files={
                str(first): ["A.py"], str(second): ["a.py", "e\u0301.py"],
            },
        )
        records = workspace._read_records(self.manifest)
        self.assertEqual(records[1]["files"], ["A.py"])
        self.assertEqual(records[2]["files"], ["a.py", "e\u0301.py"])
        self.assertFalse((self.project.source / "first/a.py").exists())
        self.assertTrue((self.project.source / "second/e\u0301.py").is_file())

    def test_empty_inventory_with_optional_versions_is_valid(self) -> None:
        """A current record may retain an origin without copied files."""

        for versions in (None, []):
            with self.subTest(versions=versions):
                payload = deepcopy(self.valid)
                record = payload["sources"][0]
                record.update(files=[], stamps={})
                if versions is not None:
                    record["versions"] = versions
                self._save(payload)
                before = self._tree()
                self.assertEqual(
                    workspace._read_records(self.manifest), [record]
                )
                self.assertEqual(self._tree(), before)

    def test_missing_originals_and_copies_do_not_invalidate_schema(self):
        """Recorded identity does not depend on either live filesystem tree."""

        (self.original / "a.py").unlink()
        (self.original / "b.py").unlink()
        self.original.rmdir()
        (self.project.source / "inputs/a.py").unlink()
        before = self._tree()
        self.assertEqual(
            workspace._read_records(self.manifest), self.valid["sources"]
        )
        changes = workspace.find_source_changes(self.project)
        self.assertEqual(changes["deleted"], ["sources/inputs/b.py"])
        self.assertEqual(self._tree(), before)

    def test_partial_stamps_survive_preservation_until_explicit_copy(self):
        """A preserved copy cannot supply its own missing import baseline."""

        payload = deepcopy(self.valid)
        record = payload["sources"][0]
        del record["stamps"]["a.py"]
        self._save(payload)
        copied = self.project.source / "inputs/a.py"
        copied.write_text("local edit", encoding="utf-8")
        workspace.add_project_sources(self.project.root, [self.original])
        observed = workspace._read_records(self.manifest)[0]
        self.assertEqual(observed["files"], ["a.py", "b.py"])
        self.assertEqual(observed["stamps"], record["stamps"])
        self.assertEqual(copied.read_text(encoding="utf-8"), "local edit")

        workspace.add_project_sources(
            self.project.root, [self.original], replace_existing=True,
            selected_files={str(self.original): ["a.py"]},
        )
        observed = workspace._read_records(self.manifest)[0]
        self.assertEqual(set(observed["stamps"]), {"a.py", "b.py"})
        self.assertEqual(observed["stamps"]["b.py"], record["stamps"]["b.py"])
        self.assertEqual(
            copied.read_bytes(), (self.original / "a.py").read_bytes()
        )

    def test_failed_first_stamp_persists_a_complete_current_record(self):
        """A completed copy retains ownership even if stamping then fails."""

        with patch("kilin.workspace._copy_stamp", side_effect=OSError("stat")):
            with self.assertRaisesRegex(OSError, "stat"):
                workspace.add_project_sources(
                    self.project.root, [self.extra]
                )
        records = workspace._read_records(self.manifest)
        added = next(row for row in records if row["name"] == "extra.py")
        self.assertEqual(added, {
            "original": str(self.extra), "name": "extra.py", "kind": "file",
            "files": ["extra.py"], "stamps": {},
        })
        self.assertEqual((self.project.source / "extra.py").read_bytes(),
                         self.extra.read_bytes())
        workspace.add_project_sources(self.project.root, [self.extra])
        self.assertEqual(workspace._read_records(self.manifest)[1], added)

    def test_reimport_rejects_changed_original_kind_before_copying(self):
        """A replaced original cannot redefine the stored file identity."""

        workspace.add_project_sources(self.project.root, [self.extra])
        self.extra.unlink()
        self.extra.mkdir()
        (self.extra / "other.py").write_text("replacement", encoding="utf-8")
        for populated in (True, False):
            if not populated:
                (self.extra / "other.py").unlink()
            before = self._tree()
            for operation in (
                partial(workspace.preview_project_sources,
                        self.project, [self.extra]),
                partial(workspace.add_project_sources,
                        self.project.root, [self.extra], trace=TraceConfig(
                            enabled=True, failure_policy="raise"
                        )),
            ):
                with self.assertRaisesRegex(ValueError, "source kind changed"):
                    operation()
                self.assertEqual(self._tree(), before)

    def test_folder_record_never_selects_a_replacement_as_a_direct_file(self):
        """Explicit selection follows the saved kind rather than disk shape."""

        folder = self.project.source / "inputs"
        for path in folder.iterdir():
            path.unlink()
        folder.rmdir()
        folder.write_text("untracked replacement", encoding="utf-8")
        report = scan_repository(
            self.project.source, extensions=self.project.profile.extensions,
        )
        selected = workspace.include_explicit_imports(self.project, report)
        self.assertNotIn("inputs", selected["selected_files"])

    def test_direct_versions_survive_without_original_or_active_copy(self):
        """Historical file identity remains explicit after active removal."""

        workspace.add_project_sources(self.project.root, [self.extra])
        self.extra.write_text("updated source", encoding="utf-8")
        workspace.sync_project_sources(self.project, decisions={
            "sources/extra.py": "keep_both",
        })
        versions = workspace.list_source_versions(self.project)
        self.assertEqual(len(versions), 1)
        workspace.remove_workspace_sources(self.project, ["sources/extra.py"])
        self.extra.unlink()
        records = workspace._read_records(self.manifest)
        retained = next(row for row in records if row["name"] == "extra.py")
        self.assertEqual(retained["kind"], "file")
        self.assertEqual(retained["files"], [])
        self.assertEqual(retained["stamps"], {})
        self.assertEqual(
            workspace.list_source_versions(self.project), versions
        )
        self.assertEqual(
            (self.project.root / versions[0]["version"]).read_bytes(), b"extra"
        )

    def test_direct_version_cannot_claim_another_original_filename(self):
        """A file record cannot acquire another file's retained history."""

        workspace.add_project_sources(self.project.root, [self.extra])
        payload = json.loads(self.manifest.read_text(encoding="utf-8"))
        payload["sources"][1]["versions"] = [{
            "file": "unrelated.py",
            "path": ".kilin_versions/extra.py/history.py",
            "sha256": "0" * 64,
        }]
        self._save(payload)
        self._reject_at_boundaries("version file")

    def test_invalid_version_records_are_rejected(self) -> None:
        """A version has a file, a path of its own and a digest."""

        version = {
            "file": "a.py", "path": ".kilin_versions/inputs/a__v0001.py",
            "sha256": "a" * 64,
        }
        for versions in (
            {}, "a.py", [None], [{"file": "a.py"}],
            [{**version, "unknown": True}],
            [{**version, "file": None}],
            [{**version, "path": None}],
            [{**version, "path": ".kilin_versions/other/a.py"}],
            [version, version],
            [{**version, "sha256": None}],
            [{**version, "sha256": "a" * 63}],
            [{**version, "sha256": "A" * 64}],
        ):
            with self.subTest(versions=versions):
                payload = deepcopy(self.valid)
                payload["sources"][0]["versions"] = versions
                self._save(payload)
                self._reject_at_boundaries("workspace source version")

    def test_wrong_documents_are_rejected(self) -> None:
        """The file is one object with a version and a list of sources."""

        for text, message in (
            ("{broken", "property name"),
            ("[]", "format version"), ("{}", "format version"),
            ('{"version": 2}', "source list"),
            ('{"version": 2, "sources": null}', "source list"),
            ('{"version": 2, "sources": {}}', "source list"),
            ('{"version": 2, "sources": [null]}', "source entry"),
            ('{"version": 2, "sources": [4]}', "source entry"),
        ):
            with self.subTest(text=text):
                self.manifest.write_text(text, encoding="utf-8")
                self._reject_at_boundaries(message)

    def test_wrong_values_of_a_source_are_rejected(self) -> None:
        """No operation corrects a value or takes it for another one."""

        stamp = {"size": 1, "mtime_ns": 1}
        for field, message, values in (
            ("original", "source entry", (5, None, "", " ", "/a\0b")),
            ("name", "source entry", (5, None)),
            ("name", "source name", (
                "", ".", "..", "../outside", "sub/a.py", "sub\\a.py",
                "C:a.py", "a\0b", ".kilin_versions",
            )),
            ("files", "files inventory", (
                "a.py", None, [4], [""], ["."], ["./a.py"], ["/a.py"],
                ["../a.py"], ["sub/../../a.py"], ["sub//a.py"],
                ["sub\\a.py"], ["C:/a.py"], ["C:a.py"], ["a.py\0"],
                ["a.py", "a.py"],
            )),
            ("stamps", "copy stamps", (
                [], {"other.py": stamp}, {"a.py": 1}, {"a.py": {"size": 1}},
                *({"a.py": {**stamp, "size": size}}
                  for size in (-1, 1.5, True, "1")),
            )),
        ):
            for value in values:
                with self.subTest(field=field, value=value):
                    payload = deepcopy(self.valid)
                    payload["sources"][0][field] = value
                    self._save(payload)
                    self._reject_at_boundaries(message)

    def test_records_do_not_share_a_name_or_an_original(self) -> None:
        """A copy has one owner; a file added alone keeps its own name."""

        record = self.valid["sources"][0]
        for other, message in (
            ({**record, "original": "/other"}, "Duplicate or conflicting"),
            ({**record, "name": "other"}, "Duplicate or conflicting"),
            ({"original": str(self.extra), "name": "extra.py", "kind": "file",
              "files": ["other.py"], "stamps": {}}, "files inventory"),
        ):
            with self.subTest(other=other):
                self._save({"version": 2, "sources": [record, other]})
                self._reject_at_boundaries(message)


if __name__ == "__main__":
    unittest.main()
