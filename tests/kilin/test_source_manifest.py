"""Exercise accepted semantic metadata with real, model-free workspaces."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from configparser import ConfigParser
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import kilin
from kilin.conversation_ownership import ConversationFileLock
from kilin.project_layout import source_scan_exclusions
from kilin.repository import scan_repository
from kilin.source_manifest import (
    SOURCE_MANIFEST_FILE, SOURCE_ORGANIZATION_FORMAT, RelationEdit,
    RelationKey, ResolveSourceEdit, RoleEdit, SourceManifestConflict,
    SourceRole, apply_source_manifest, initialize_source_manifest,
    inspect_source_manifest, preview_source_manifest, read_source_manifest,
)
from kilin.source_organization import parse_source_organization
from kilin.workspace import SOURCE_MANIFEST_VERSION


class TestSourceManifest(unittest.TestCase):
    """Verify durable editing independently of source readers and models."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project = kilin.initialize_project(self.root / "p", "reviewing")
        self.path = self.project.root / SOURCE_MANIFEST_FILE
        self.a = "manuscript.md"
        self.b = "other.md"
        self.c = "refs.bib"
        for name in (self.a, self.b, self.c):
            (self.project.source / name).write_text("content\n",
                                                   encoding="utf-8")

    def data(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def write(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8")

    def edit(self, *edits, **options):
        preview = preview_source_manifest(self.project, edits, **options)
        return apply_source_manifest(self.project, preview)

    def reconcile(self):
        return self.edit()

    def role(self, name):
        return next(row for row in read_source_manifest(self.project)
                    .manifest.files if row.path == name)

    def change_root(self, directory):
        profile = self.project.root / "profile.ini"
        parser = ConfigParser()
        parser.read(profile, encoding="utf-8")
        parser.set("project", "source", str(directory))
        with profile.open("w", encoding="utf-8") as stream:
            parser.write(stream)

    def test_initialization_and_read_only_open(self):
        before = self.path.read_bytes()
        info = kilin.project_type_catalog()["reviewing"]
        snapshot = read_source_manifest(self.project)
        self.assertEqual(snapshot.sha256, sha256(before).hexdigest())
        self.assertEqual(snapshot.manifest.revision, 0)
        identity = snapshot.manifest.organization.derived_from
        self.assertEqual(identity.sha256, info.sha256)
        self.assertEqual(identity.project_type_version, info.version)
        self.assertEqual(identity.schema_version, info.schema_version)
        self.assertEqual(identity.origin, info.origin)
        self.assertEqual(identity.project_type, info.type_id)
        self.assertEqual(snapshot.manifest.files, ())
        self.assertEqual(snapshot.manifest.source_root.path, "sources")
        with self.assertRaises(FrozenInstanceError):
            snapshot.manifest.revision = 42
        self.assertEqual(kilin.open_project(self.project.root), self.project)
        inspected = inspect_source_manifest(self.project)
        self.assertEqual(inspected.pending, tuple(sorted((self.a, self.b,
                                                         self.c))))
        self.assertEqual(inspected.active_files, ())
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(self.path.with_name(".source_manifest.json.lock")
                         .exists())

    def test_reconcile_materializes_defaults_then_idempotent(self):
        result = self.reconcile()
        self.assertTrue(result.changed)
        self.assertEqual(result.snapshot.manifest.revision, 1)
        self.assertEqual(self.role(self.a), SourceRole(self.a, "unassigned",
                                                     "default"))
        before = self.path.read_bytes(), self.path.stat().st_mtime_ns
        result = self.reconcile()
        self.assertFalse(result.changed)
        self.assertEqual(result.snapshot, read_source_manifest(self.project))
        self.assertEqual(before, (self.path.read_bytes(),
                                  self.path.stat().st_mtime_ns))
        self.assertEqual(inspect_source_manifest(self.project).pending, ())

    def test_accepted_role_and_multiple_parents_survive_reopen(self):
        result = self.edit(
            RoleEdit(self.a, "primary"), RoleEdit(self.c, "bibliography"),
            RelationEdit(self.c, self.a, "bibliography_for"),
            RelationEdit(self.c, self.b, "bibliography_for"),
            RelationEdit(self.b, self.a, "related_to"),
        )
        self.assertEqual(result.snapshot.manifest.revision, 1)
        self.assertEqual(self.role(self.a).origin, "user")
        self.assertEqual(self.role(self.b).role, "unassigned")
        self.assertEqual(len(result.snapshot.manifest.relations), 3)
        self.assertEqual(result.snapshot, read_source_manifest(
            kilin.open_project(self.project.root)))
        self.assertFalse(self.edit(RelationEdit(
            self.a, self.b, "related_to")).changed)
        cleared = self.edit(RoleEdit(self.a))
        self.assertEqual(cleared.snapshot.manifest.revision, 2)
        self.assertEqual(self.role(self.a), SourceRole(self.a, "unassigned",
                                                     "default"))

    def test_invalid_edits_leave_all_metadata_and_source_bytes(self):
        self.reconcile()
        before = self.path.read_bytes()
        profile = (self.project.root / "profile.ini").read_bytes()
        original = (self.project.source / self.a).read_bytes()
        invalid = (
            RoleEdit(self.a, "not-declared"),
            RoleEdit("../file.md", "primary"),
            RoleEdit("missing.md", "primary"), RoleEdit("/file.md", "primary"),
            RoleEdit("C:/file.md", "primary"), RoleEdit("a\\b.md", "primary"),
            RoleEdit("./file.md", "primary"), RoleEdit("a//b.md", "primary"),
            RoleEdit("a/../b.md", "primary"), RoleEdit("a.md ", "primary"),
            RoleEdit("a\0.md", "primary"),
            RelationEdit(self.a, self.a, "attached_to"),
            RelationEdit(self.a, self.b, "unknown"),
            RelationEdit(self.a, "missing.md", "attached_to"),
            RelationEdit(self.a, self.b, "attached_to", "invalid"),
            ResolveSourceEdit(self.a),
        )
        for command in invalid:
            with self.subTest(command=command), self.assertRaises(ValueError):
                self.edit(RoleEdit(self.b, "reference"), command)
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.edit(RelationEdit(self.a, self.b, "attached_to"),
                      RelationEdit(self.b, self.c, "supplement_to"),
                      RelationEdit(self.c, self.a, "bibliography_for"))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual((self.project.root / "profile.ini").read_bytes(),
                         profile)
        self.assertEqual((self.project.source / self.a).read_bytes(), original)
        # Validate the final batch rather than its intermediate graph.
        result = self.edit(RelationEdit(self.a, self.b, "attached_to"),
                           RelationEdit(self.b, self.a, "attached_to"),
                           RelationEdit(self.a, self.b, "attached_to",
                                        "unlink"))
        self.assertEqual(len(result.snapshot.manifest.relations), 1)

    def test_suppression_and_manual_precedence(self):
        self.edit(RelationEdit(self.c, self.a, "bibliography_for"))
        data = self.data()
        # As if a detector had found the link: only its origin differs.
        data["relations"][0].update(origin="rule", rule="latex_bibliography")
        self.write(data)
        removal = RelationEdit(self.c, self.a, "bibliography_for", "unlink")
        key = RelationKey(self.c, self.a, "bibliography_for")
        result = self.edit(removal)
        self.assertEqual(result.snapshot.manifest.relations, ())
        self.assertEqual(result.snapshot.manifest.suppressed_automatic, (key,))
        self.assertFalse(self.reconcile().changed)
        self.assertFalse(self.edit(removal).changed)
        # A deliberate manual link is allowed without discarding the
        # suppression that guards future automatic discovery.
        self.edit(RelationEdit(self.c, self.a, "bibliography_for"))
        inspected = inspect_source_manifest(self.project)
        self.assertEqual(inspected.active_relations[0].origin, "user")
        self.assertEqual(inspected.snapshot.manifest.suppressed_automatic,
                         (key,))
        restored = self.edit(RelationEdit(
            self.c, self.a, "bibliography_for", "restore_suppression"))
        self.assertEqual(restored.snapshot.manifest.suppressed_automatic, ())
        self.assertEqual(len(restored.snapshot.manifest.relations), 1)

    def test_removal_and_reappearance_requires_explicit_resolution(self):
        self.edit(RoleEdit(self.a, "primary"),
                  RelationEdit(self.c, self.a, "bibliography_for"))
        source = self.project.source / self.a
        source.write_text("replacement\n", encoding="utf-8")
        self.assertFalse(self.reconcile().changed)
        source.unlink()
        inspected = inspect_source_manifest(self.project)
        self.assertEqual(inspected.inactive_files[0].path, self.a)
        self.assertEqual(inspected.active_relations, ())
        removed = self.reconcile()
        self.assertEqual(removed.snapshot.manifest.unresolved[0].reason,
                         "removed")
        source.write_text("new source", encoding="utf-8")
        inspected = inspect_source_manifest(self.project)
        self.assertIn(self.a, inspected.pending)
        self.assertFalse(self.reconcile().changed)
        with self.assertRaisesRegex(ValueError, "Resolve retained"):
            self.edit(RoleEdit(self.a, "primary"))
        restored = self.edit(ResolveSourceEdit(self.a, restore=True))
        self.assertEqual(restored.snapshot.manifest.unresolved, ())
        self.assertEqual(self.role(self.a).role, "primary")
        self.assertEqual(len(inspect_source_manifest(self.project)
                             .active_relations), 1)
        source.unlink()
        self.reconcile()
        source.write_text("another source", encoding="utf-8")
        reset = self.edit(ResolveSourceEdit(self.a))
        self.assertEqual(reset.snapshot.manifest.relations, ())
        self.assertEqual(self.role(self.a).role, "unassigned")

    def test_changed_root_is_rejected_without_reactivating_sources(self):
        self.edit(RoleEdit(self.a, "primary"),
                  RelationEdit(self.c, self.a, "bibliography_for"))
        new = self.root / "new-corpus"
        new.mkdir()
        for name in (self.a, self.c, "fresh.md"):
            (new / name).write_text("different\n", encoding="utf-8")
        self.change_root(new)
        before = {p: p.read_bytes() for p in self.root.rglob("*")
                  if p.is_file()}
        for operation in (lambda: inspect_source_manifest(self.project),
                          self.reconcile):
            with self.subTest(operation=operation):
                with self.assertRaisesRegex(ValueError, "sources"):
                    operation()
        with self.assertRaises(TypeError):
            self.edit(rebind=True)
        self.assertEqual(before, {p: p.read_bytes()
                                  for p in self.root.rglob("*")
                                  if p.is_file()})

    def test_other_formats_and_root_bindings_are_rejected(self):
        self.edit(RoleEdit(self.a, "primary"))
        baseline = self.data()
        invalid = [
            {"format": "kilin-source-manifest-v1"},
            {"unresolved": [{"path": self.a, "reason": "root_rebound"}]},
        ]
        invalid.extend({"source_root": root} for root in (
            {"base": "absolute", "path": self.root.as_posix()},
            {"base": "project", "path": "."},
            {"base": "project", "path": "documents"},
            {"base": "project", "path": "./sources"},
            {"base": "project", "path": "sources/"},
            {"base": "project", "path": "sources", "old": True},
        ))
        for changes in invalid:
            with self.subTest(changes=changes):
                self.write({**baseline, **changes})
                before = {p: p.read_bytes() for p in self.root.rglob("*")
                          if p.is_file()}
                with self.assertRaises(ValueError):
                    read_source_manifest(self.project)
                with self.assertRaises(ValueError):
                    self.reconcile()
                self.assertEqual(before, {p: p.read_bytes()
                                          for p in self.root.rglob("*")
                                          if p.is_file()})

    def test_relative_binding_survives_workspace_move(self):
        self.edit(RoleEdit(self.a, "primary"))
        relocated = self.root / "relocated"
        self.project.root.rename(relocated)
        reopened = kilin.open_project(relocated)
        view = inspect_source_manifest(reopened)
        self.assertTrue(view.binding_matches)
        self.assertIn(SourceRole(self.a, "primary", "user"), view.active_files)
        self.assertFalse(preview_source_manifest(reopened).changed)

    def test_settings_are_captured_and_explicitly_adopted(self):
        self.edit(RoleEdit(self.a, "primary"))
        accepted = read_source_manifest(self.project).manifest.organization
        new = replace(accepted.declaration, default_role="reference")
        info = kilin.project_type_catalog()["reviewing"]
        fake_info = replace(info, version="0.2.0", sha256="f" * 64)
        definition = replace(kilin.project_type("reviewing"),
                             source_organization=new)
        (self.project.source / "fresh.md").write_text("text", encoding="utf-8")
        with (patch("kilin.source_manifest.project_type_catalog",
                    return_value={"reviewing": fake_info}),
              patch("kilin.source_manifest.project_type",
                    return_value=definition)):
            self.reconcile()
            self.assertEqual(self.role("fresh.md").role, "unassigned")
            self.assertEqual(read_source_manifest(self.project).manifest
                             .organization, accepted)
            updated = self.edit(adopt_type_defaults=True)
            self.assertEqual(updated.snapshot.manifest.organization
                             .derived_from.sha256, "f" * 64)
            self.assertEqual(self.role(self.a).role, "primary")
            self.assertEqual(self.role(self.b).role, "unassigned")
            self.edit(RoleEdit(self.a))
            self.assertEqual(self.role(self.a).role, "reference")

    def test_settings_mapping_and_relation_behavior_conflict(self):
        self.edit(RoleEdit(self.a, "primary"),
                  RelationEdit(self.b, self.a, "supplement_to"))
        before = self.path.read_bytes()
        new = parse_source_organization({
            "roles": ["document"], "default_role": "document",
            "relation_types": {"supplement_to": {"behavior": "association"}},
        })
        with self.assertRaisesRegex(ValueError, "Map or resolve used role"):
            self.edit(organization=new)
        mapping = {"primary": "document", "unassigned": "document"}
        with self.assertRaisesRegex(ValueError,
                                    "Map or resolve used relation"):
            self.edit(organization=new, role_mapping=mapping)
        self.assertEqual(self.path.read_bytes(), before)
        result = self.edit(organization=new, role_mapping=mapping,
                           relation_mapping={"supplement_to": "supplement_to"})
        self.assertEqual(self.role(self.a).role, "document")
        self.assertEqual(result.snapshot.manifest.relations[0].key,
                         RelationKey(*sorted((self.a, self.b)),
                                     "supplement_to"))
        self.assertEqual(read_source_manifest(self.project), result.snapshot)
        self.assertFalse(self.reconcile().changed)

    def test_unclear_settings_and_mappings_are_refused(self):
        self.edit(RoleEdit(self.a, "primary"),
                  RelationEdit(self.b, self.a, "supplement_to"),
                  RelationEdit(self.b, self.a, "attached_to"))
        before = self.path.read_bytes()
        same = {"organization": read_source_manifest(self.project).manifest
                .organization.declaration}
        for options, message in (
            ({"adopt_type_defaults": 1}, "booleans"),
            ({"adopt_detector_versions": None}, "booleans"),
            ({**same, "adopt_type_defaults": True}, "either"),
            ({"organization": {"roles": ["primary"]}}, "either"),
            ({"role_mapping": {"primary": "reference"}}, "explicit"),
            ({**same, "role_mapping": [("primary", "reference")]},
             "must be mappings"),
            ({**same, "role_mapping": {"reader": "primary"}},
             "unknown source roles"),
            ({**same, "role_mapping": {"primary": "reader"}},
             "undeclared destination roles"),
            ({**same, "relation_mapping": {"cites": "attached_to"}},
             "unknown source relations"),
            ({**same, "relation_mapping": {"attached_to": "cites"}},
             "undeclared destinations"),
            # Two links between the same files would become one.
            ({**same, "relation_mapping": {"supplement_to": "attached_to"}},
             "merges"),
        ):
            with self.subTest(options=options), \
                    self.assertRaisesRegex(ValueError, message):
                self.edit(**options)
        self.assertEqual(self.path.read_bytes(), before)

    def test_detector_change_does_not_discard_automatic_edge(self):
        self.edit(RelationEdit(self.c, self.a, "bibliography_for"))
        data = self.data()
        data["relations"][0].update(origin="rule", rule="latex_bibliography")
        self.write(data)
        organization = replace(read_source_manifest(self.project).manifest
                               .organization.declaration, automatic_rules=())
        before = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "automatic edges"):
            self.edit(organization=organization)
        self.assertEqual(self.path.read_bytes(), before)
        self.edit(RelationEdit(self.c, self.a, "bibliography_for", "unlink"))
        result = self.edit(organization=organization)
        self.assertEqual(len(result.snapshot.manifest.suppressed_automatic), 1)

    def test_revision_digest_and_selection_conflicts(self):
        first = preview_source_manifest(self.project, (RoleEdit(self.a,
                                                               "primary"),))
        stale = preview_source_manifest(self.project, (RoleEdit(self.b,
                                                               "primary"),))
        apply_source_manifest(self.project, first)
        before = self.path.read_bytes()
        with self.assertRaises(SourceManifestConflict):
            apply_source_manifest(self.project, stale)
        self.assertEqual(self.path.read_bytes(), before)
        no_op = preview_source_manifest(self.project)
        self.path.write_bytes(before + b"\n")
        with self.assertRaises(SourceManifestConflict):
            apply_source_manifest(self.project, no_op)
        latest = preview_source_manifest(self.project)
        (self.project.source / "new.md").write_text("text", encoding="utf-8")
        with self.assertRaisesRegex(SourceManifestConflict, "selection"):
            apply_source_manifest(self.project, latest)

    def test_thread_and_process_ownership(self):
        preview = preview_source_manifest(self.project)
        with ConversationFileLock(self.path):
            with self.assertRaises(SourceManifestConflict):
                apply_source_manifest(self.project, preview)
            script = (
                "import kilin,sys\n"
                "p=kilin.open_project(sys.argv[1])\n"
                "v=kilin.preview_source_manifest(p)\n"
                "try:\n"
                "    kilin.apply_source_manifest(p,v)\n"
                "except kilin.SourceManifestConflict:\n"
                "    print('conflict')\n"
                "else:\n"
                "    raise AssertionError('unexpected writer')\n"
            )
            result = subprocess.run([sys.executable, "-c", script,
                                     str(self.project.root)],
                                    capture_output=True, text=True, timeout=60,
                                    check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("conflict", result.stdout)
        self.assertTrue(apply_source_manifest(self.project, preview).changed)

    def test_atomic_failure_and_committed_trace_failure(self):
        preview = preview_source_manifest(self.project)
        before = self.path.read_bytes()
        with patch("kilin.source_manifest.atomic_write_text",
                   side_effect=OSError("write failed")):
            with self.assertRaises(OSError):
                apply_source_manifest(self.project, preview)
        self.assertEqual(self.path.read_bytes(), before)
        trace = Mock()
        trace.emit.side_effect = OSError("trace failed")
        result = apply_source_manifest(self.project, preview, trace=trace)
        self.assertTrue(result.changed)
        self.assertIn("trace failed", result.trace_error)
        self.assertEqual(read_source_manifest(self.project), result.snapshot)
        event = trace.emit.call_args
        self.assertEqual(event.args, ("source_organization.committed",))
        self.assertEqual(event.kwargs["data"]["previous_revision"], 0)
        self.assertEqual(event.kwargs["data"]["revision"], 1)
        self.assertEqual(event.kwargs["data"]["sha256"],
                         result.snapshot.sha256)
        trace.reset_mock()
        self.assertFalse(apply_source_manifest(
            self.project, preview_source_manifest(self.project),
            trace=trace).changed)
        trace.emit.assert_not_called()

    def test_missing_and_corrupt_manifest_are_not_silently_replaced(self):
        self.path.unlink()
        self.assertEqual(kilin.open_project(self.project.root), self.project)
        self.assertFalse(self.path.exists())
        with self.assertRaisesRegex(FileNotFoundError,
                                    "initialize explicitly"):
            read_source_manifest(self.project)
        initialized = initialize_source_manifest(self.project)
        self.assertTrue(initialized.changed)
        self.assertEqual(initialized.snapshot.manifest.revision, 1)
        self.assertFalse(initialize_source_manifest(self.project).changed)
        valid = self.path.read_text(encoding="utf-8").rstrip()
        for text, message in (
            ('{"format":"old"}', ""), ("[]", ""), ("{", ""), ("null", ""),
            (valid[:-1] + ', "files": {}}', "Repeated keys in .*: 'files'"),
        ):
            with self.subTest(text=text):
                self.path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    initialize_source_manifest(self.project)
                with self.assertRaisesRegex(ValueError, message):
                    preview_source_manifest(self.project)
                self.assertEqual(self.path.read_text(encoding="utf-8"), text)
        with patch("kilin.source_manifest._MAX_BYTES", 8):
            self.path.write_bytes(b" " * 9)
            with self.assertRaisesRegex(ValueError, "size limit"):
                read_source_manifest(self.project)

    def test_strict_schema_and_inspectable_orphan_records(self):
        self.edit(RoleEdit(self.a, "primary"),
                  RelationEdit(self.c, self.a, "bibliography_for"))
        baseline = self.data()
        for field, value in (("format", "old"), ("revision", True),
                             ("revision", -1), ("revision", 1.0),
                             ("files", []), ("unresolved", {}),
                             ("unexpected", "field")):
            with self.subTest(field=field, value=value):
                self.write({**baseline, field: value})
                with self.assertRaises(ValueError):
                    read_source_manifest(self.project)
        self.write({**baseline, "relations": baseline["relations"] * 2})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_source_manifest(self.project)
        data = self.data()
        data["relations"] = baseline["relations"]
        data["files"][self.a]["role"] = "old_role"
        data["relations"][0]["target"] = "missing.md"
        self.write(data)
        view = inspect_source_manifest(self.project)
        self.assertIn(self.a, view.pending)
        self.assertEqual(len(view.inactive_relations), 1)
        self.assertEqual(view.snapshot.manifest.files[0].role, "old_role")
        self.edit(RoleEdit(self.a, "primary"))
        self.assertEqual(self.role(self.a).role, "primary")
        self.assertEqual(len(inspect_source_manifest(self.project)
                             .inactive_relations), 1)

    def test_dangling_endpoint_cannot_be_activated_by_new_file(self):
        self.edit(RelationEdit(self.c, self.a, "bibliography_for"))
        raw = self.data()
        raw["relations"][0]["target"] = "future.md"
        self.write(raw)
        (self.project.source / "future.md").write_text("new content",
                                                       encoding="utf-8")
        result = self.reconcile()
        self.assertIn("future.md", inspect_source_manifest(self.project)
                      .pending)
        self.assertEqual(result.snapshot.manifest.unresolved[0].reason,
                         "missing_assignment")
        self.assertEqual(inspect_source_manifest(self.project)
                         .active_relations, ())
        self.edit(ResolveSourceEdit("future.md", restore=True))
        self.assertEqual(len(inspect_source_manifest(self.project)
                             .active_relations), 1)

    def test_rule_and_relation_ids_outside_vocabulary_are_inactive(self):
        self.edit(RelationEdit(self.c, self.a, "bibliography_for"))
        raw = self.data()
        for changes in ({"type": "other"},
                        {"origin": "rule", "rule": "unknown_rule"}):
            changed = dict(raw, relations=[{**raw["relations"][0], **changes}])
            self.write(changed)
            view = inspect_source_manifest(self.project)
            self.assertEqual(view.active_relations, ())
            self.assertEqual(len(view.inactive_relations), 1)
        self.write(raw)

    def test_saved_graph_rejects_cycles_and_noncanonical_associations(self):
        self.edit(RelationEdit(self.a, self.b, "attached_to"))
        raw = self.data()
        edge = raw["relations"][0]
        reverse = {**edge, "source": self.b, "target": self.a}
        self.write({**raw, "relations": [edge, reverse]})
        with self.assertRaisesRegex(ValueError, "cycle"):
            read_source_manifest(self.project)
        self.write({**raw, "relations": [{**reverse, "type": "related_to"}]})
        with self.assertRaisesRegex(ValueError, "canonical"):
            read_source_manifest(self.project)

    def test_metadata_links_and_aliased_paths_fail_closed(self):
        self.reconcile()
        real = self.root / "real.json"
        self.path.rename(real)
        try:
            self.path.symlink_to(real)
        except OSError:
            self.skipTest("Filesystem does not permit symlinks.")
        with self.assertRaises(ValueError):
            read_source_manifest(self.project)
        with self.assertRaises(ValueError):
            initialize_source_manifest(self.project)
        self.path.unlink()
        real.rename(self.path)
        lock = self.path.with_name(".source_manifest.json.lock")
        lock.unlink()
        lock.symlink_to(self.path)
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.edit(RoleEdit(self.a, "primary"))
        self.assertEqual(self.path.read_bytes(), before)
        data = self.data()
        data["files"][self.a.upper()] = data["files"][self.a]
        self.write(data)
        with self.assertRaisesRegex(ValueError, "alias"):
            read_source_manifest(self.project)

    def test_incomplete_scan_is_not_a_deletion_list(self):
        self.reconcile()
        before = self.path.read_bytes()
        with patch("kilin.source_manifest.scan_repository",
                   return_value={"complete": False, "selected_files": []}):
            with self.assertRaisesRegex(ValueError, "Incomplete source scan"):
                self.reconcile()
        self.assertEqual(self.path.read_bytes(), before)

    def test_preview_cannot_be_reused_for_another_workspace_or_forged(self):
        preview = preview_source_manifest(self.project)
        other = kilin.initialize_project(self.root / "other", "reviewing")
        with self.assertRaisesRegex(SourceManifestConflict,
                                    "another workspace"):
            apply_source_manifest(other, preview)
        forged = replace(preview, after=replace(preview.after, revision=99))
        with self.assertRaises(SourceManifestConflict):
            apply_source_manifest(self.project, forged)
        self.assertEqual(read_source_manifest(self.project)
                         .manifest.revision, 0)


class TestCreationAndFormat(unittest.TestCase):
    """Test transaction integration, physical selection and metadata owners."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def test_all_creation_paths_accept_actual_selected_inventory(self):
        source = self.root / "original"
        source.mkdir()
        (source / "a.py").write_text("value = 1", encoding="utf-8")
        svg = source / "image.svg"
        svg.write_text("<svg/>", encoding="utf-8")
        projects = (
            kilin.prepare_sources_workspace([source / "a.py", svg], "code",
                                            self.root / "import"),
            kilin.prepare_project_workspace(source, "code",
                                            self.root / "mirror"),
        )
        for project in projects:
            with self.subTest(project=project.root):
                view = inspect_source_manifest(project)
                self.assertEqual(view.pending, ())
                self.assertEqual(view.snapshot.manifest.revision, 0)
                self.assertEqual({item.path for item in view.active_files},
                                 set(view.selected))
                self.assertTrue(all(r.origin == "default"
                                    for r in view.active_files))
        project = projects[0]
        self.assertIn("image.svg", inspect_source_manifest(project).selected)
        result = apply_source_manifest(project, preview_source_manifest(
            project, (RelationEdit("image.svg", "a.py", "attached_to"),)))
        self.assertEqual(len(result.snapshot.manifest.relations), 1)

    def test_creation_failure_rolls_back_semantic_manifest_and_sources(self):
        origin = self.root / "a.py"
        origin.write_text("x = 1", encoding="utf-8")
        destination = self.root / "destination"
        with patch("kilin.source_manifest.atomic_create_text",
                   side_effect=OSError("manifest creation failed")):
            with self.assertRaisesRegex(OSError, "manifest creation"):
                kilin.prepare_sources_workspace([origin], "code", destination)
        self.assertFalse(destination.exists())
        self.assertEqual(origin.read_text(encoding="utf-8"), "x = 1")
        # Failure after the semantic file was published is also journaled.
        with patch("kilin.project.atomic_create_text",
                   side_effect=OSError("profile publication failed")):
            with self.assertRaisesRegex(OSError, "profile publication"):
                kilin.initialize_project(destination, "code")
        self.assertFalse(destination.exists())

    def test_canonical_scans_preserve_metadata_named_user_files(self):
        project = kilin.initialize_project(self.root / "project", "code")
        nested = project.source / "nested"
        nested.mkdir()
        for name in (SOURCE_MANIFEST_FILE, ".source_manifest.json.lock"):
            (nested / name).write_text("nested user data", encoding="utf-8")
        lock = project.root / ".source_manifest.json.lock"
        lock.write_text("stable lock", encoding="utf-8")
        report = scan_repository(project.source, extensions=[".json", ".lock"],
                                 exclude_paths=source_scan_exclusions(
                                     project.root, project.source))
        self.assertEqual(set(report["selected_files"]), {
            "nested/source_manifest.json", "nested/.source_manifest.json.lock",
        })
        for source in (project.root, nested, self.root):
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, "sources"):
                    source_scan_exclusions(project.root, source)
        # The standalone scanner has no project-specific metadata policy.
        outer = scan_repository(self.root, extensions=[".json", ".lock"])
        self.assertIn("project/source_manifest.json", outer["selected_files"])
        self.assertIn("project/sources/nested/source_manifest.json",
                      outer["selected_files"])

    def test_independent_format_owner_and_public_exports(self):
        info = kilin.version_info()["persistent_formats"]
        self.assertEqual(info["source_organization"],
                         SOURCE_ORGANIZATION_FORMAT)
        self.assertEqual(info["managed_source_manifest"],
                         SOURCE_MANIFEST_VERSION)
        self.assertIs(kilin.preview_source_manifest, preview_source_manifest)
        self.assertIs(kilin.SourceManifestConflict, SourceManifestConflict)
