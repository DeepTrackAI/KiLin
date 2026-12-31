"""Verify the headless semantic source protocol with real core metadata.

No Qt, model downloads or physical indexing are needed to edit organization.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from kilin.gui.engine import ChatEngine
from kilin.rag import RAGSession, SourceMetadataRefresh
from kilin.source_manifest import (
    SOURCE_MANIFEST_FILE, RoleEdit, SourceLifecycleResult,
    apply_source_manifest, inspect_source_manifest, preview_source_manifest,
    read_source_manifest,
)
from kilin.workspace import prepare_sources_workspace


class TestEngineSourceOrganization(unittest.TestCase):
    """Exercise transactions, lifecycle outcomes and failure boundaries."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        originals = []
        for name in ("manuscript.md", "supplement.md"):
            source = self.root / name
            source.write_text("Evidence.\n", encoding="utf-8")
            originals.append(source)
        self.project = prepare_sources_workspace(
            originals, "reviewing", self.root / "project"
        )
        self.manifest = self.project.root / SOURCE_MANIFEST_FILE
        self.events = []
        self.engine = ChatEngine(self.root, self.events.append)
        self.session = Mock(spec=RAGSession)
        self.session.project = self.project
        self.session.refresh_source_metadata.side_effect = lambda: (
            SourceMetadataRefresh(inspect_source_manifest(self.project),
                                  (), ())
        )
        self.engine.session = self.session
        self.addCleanup(self.engine.close)
        self.request_id = 0

    def command(self, operation, **fields):
        self.request_id += 1
        request = {"operation": operation, "project": str(self.project.root),
                   "request_id": self.request_id, **fields}
        self.engine.source_organization(request)
        reply = self.events[-1]
        self.assertEqual(reply["event"], "source_organization")
        self.assertEqual(reply["request_id"], request["request_id"])
        self.assertEqual(reply["operation"], operation)
        json.dumps(reply, allow_nan=False)
        return reply

    def preview(self, edits=None, **fields):
        snapshot = read_source_manifest(self.project)
        return self.command(
            "preview", revision=snapshot.manifest.revision,
            sha256=snapshot.sha256, edits=edits if edits is not None else [
                {"kind": "role", "path": "manuscript.md",
                 "role": "under_review"},
            ], **fields,
        )

    def test_preview_apply_preserves_source_bytes_and_avoids_indexing(self):
        before = self.manifest.read_bytes()
        originals = {p.name: p.read_bytes()
                     for p in self.project.source.iterdir() if p.is_file()}
        inspected = self.command("inspect")["inspection"]
        self.assertEqual(inspected["pending_roles"],
                         ["manuscript.md", "supplement.md"])
        preview = self.preview([
            {"kind": "role", "path": "manuscript.md", "role": "under_review"},
            {"kind": "role", "path": "supplement.md",
             "role": "supplementary"},
            {"kind": "relation", "source": "supplement.md",
             "target": "manuscript.md", "relation": "supplement_to",
             "action": "link"},
        ])
        self.assertTrue(preview["changed"], preview)
        self.assertEqual(self.manifest.read_bytes(), before)
        self.session.refresh_source_metadata.assert_not_called()
        applied = self.command("apply", preview_id=preview["preview_id"])
        self.assertNotIn("error", applied)
        self.assertTrue(applied["changed"])
        self.assertEqual(applied["source_organization"],
                         preview["proposed_source_organization"])
        committed = read_source_manifest(self.project)
        self.assertEqual(applied["revision"], committed.manifest.revision)
        self.assertEqual(applied["sha256"], committed.sha256)
        self.assertEqual(applied["inspection"]["pending_roles"], [])
        self.assertEqual(applied["inspection"]["revision"],
                         applied["revision"])
        self.assertEqual(originals, {p.name: p.read_bytes()
                                     for p in self.project.source.iterdir()
                                     if p.is_file()})
        self.session.refresh_source_metadata.assert_called_once_with()
        self.session.refresh_sources.assert_not_called()
        self.session.close.assert_not_called()
        self.assertEqual(self.events[-2]["event"], "question_suggestions")
        repeat = self.command("apply", preview_id=preview["preview_id"])
        self.assertTrue(repeat["conflict"])
        self.assertEqual(read_source_manifest(self.project), committed)

    def test_noop_apply_preserves_exact_revision_and_bytes(self):
        before = read_source_manifest(self.project)
        content = self.manifest.read_bytes()
        preview = self.preview([])
        self.assertFalse(preview["changed"])
        applied = self.command("apply", preview_id=preview["preview_id"])
        self.assertFalse(applied["changed"])
        self.assertEqual(applied["sha256"], before.sha256)
        self.assertEqual(applied["revision"], before.manifest.revision)
        self.assertEqual(self.manifest.read_bytes(), content)
        self.session.refresh_sources.assert_not_called()

    def test_stale_revision_and_same_revision_byte_edit(self):
        snapshot = read_source_manifest(self.project)
        preview = self.preview()
        self.manifest.write_bytes(self.manifest.read_bytes() + b"\n")
        current = self.manifest.read_bytes()
        rejected = self.command("apply", preview_id=preview["preview_id"])
        self.assertTrue(rejected["conflict"])
        rejected = self.command("preview", revision=snapshot.manifest.revision,
                                sha256=snapshot.sha256)
        self.assertTrue(rejected["conflict"])
        self.assertEqual(self.manifest.read_bytes(), current)
        self.session.refresh_source_metadata.assert_not_called()

    def test_inventory_change_invalidates_preview(self):
        preview = self.preview()
        before = self.manifest.read_bytes()
        (self.project.source / "added.md").write_text("new", encoding="utf-8")
        rejected = self.command("apply", preview_id=preview["preview_id"])
        self.assertTrue(rejected["conflict"])
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_new_preview_and_wrong_token_invalidate_previous_preview(self):
        first = self.preview()["preview_id"]
        second = self.preview()["preview_id"]
        self.assertNotEqual(first, second)
        before = self.manifest.read_bytes()
        self.assertTrue(self.command("apply", preview_id=first)["conflict"])
        self.assertTrue(self.command("apply", preview_id=second)["conflict"])
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_wrong_project_busy_and_invalid_payload_do_not_write(self):
        before = self.manifest.read_bytes()
        for fields in ({"project": str(self.root / "wrong")},
                       {"request_id": True}, {"manifest": {}},
                       {"operation": ["inspect"]}):
            with self.subTest(fields=fields):
                self.engine.source_organization({
                    "operation": "initialize", "request_id": 1,
                    "project": str(self.project.root), **fields,
                })
                self.assertIn("error", self.events[-1])
        for edits in (None, [{"kind": "resolve", "path": "manuscript.md",
                              "restore": 1}],
                      [{"kind": "role", "path": "../outside.md",
                        "role": "under_review"}],
                      [{"kind": "role", "path": "manuscript.md",
                        "role": "under_review", "extra": 1}]):
            with self.subTest(edits=edits):
                snapshot = read_source_manifest(self.project)
                result = self.command(
                    "preview", revision=snapshot.manifest.revision,
                    sha256=snapshot.sha256, edits=edits,
                )
                self.assertIn("error", result)
        self.engine._answering = True
        self.assertIn("error", self.command("reconcile"))
        self.engine._answering = False
        self.assertEqual(self.manifest.read_bytes(), before)
        self.session.refresh_source_metadata.assert_not_called()

    def test_malformed_edits_say_what_is_wrong(self):
        relation = {"kind": "relation", "source": "supplement.md",
                    "target": "manuscript.md", "relation": "supplement_to",
                    "action": "add"}
        for edit, reason in (
            ("role", "Each source edit must be an object."),
            ({"kind": "role", "path": 1, "role": "under_review"},
             "Invalid role edit."),
            ({"kind": "role", "path": "manuscript.md", "role": 1},
             "Invalid role edit."),
            ({**relation, "action": True}, "Invalid relation edit."),
            ({"kind": "resolve", "path": None, "restore": True},
             "Invalid source resolution edit."),
            ({"kind": "rename", "path": "manuscript.md"},
             "Unknown or malformed source edit."),
        ):
            with self.subTest(edit=edit):
                self.assertEqual(self.preview([edit])["error"], reason)
        for fields in ({"revision": -1}, {"revision": True},
                       {"sha256": "0" * 63}, {"sha256": None}):
            with self.subTest(fields=fields):
                self.assertEqual(
                    self.command("preview", **{
                        "revision": 0, "sha256": "0" * 64, **fields,
                    })["error"],
                    "Expected source revision and SHA-256 digest.")

    def test_rebind_request_is_rejected_without_changes(self):
        before = {p: p.read_bytes() for p in self.project.root.rglob("*")
                  if p.is_file()}
        for value in (False, True):
            with self.subTest(rebind=value):
                result = self.preview(rebind=value)
                self.assertIn("error", result)
                self.assertNotIn("preview_id", result)
        self.assertEqual(before, {p: p.read_bytes()
                                  for p in self.project.root.rglob("*")
                                  if p.is_file()})
        self.session.refresh_source_metadata.assert_not_called()
        self.session.refresh_sources.assert_not_called()

    def test_initialize_is_explicit_and_never_repairs_corruption(self):
        self.manifest.unlink()
        self.assertIn("error", self.command("inspect"))
        self.assertIn("error", self.command("reconcile"))
        self.assertFalse(self.manifest.exists())
        initialized = self.command("initialize")
        self.assertTrue(initialized["changed"])
        self.assertEqual(initialized["revision"], 1)
        before = self.manifest.read_bytes()
        unchanged = self.command("initialize")
        self.assertFalse(unchanged["changed"])
        self.assertEqual(self.manifest.read_bytes(), before)
        self.manifest.write_text("broken", encoding="utf-8")
        self.assertIn("error", self.command("initialize"))
        self.assertEqual(self.manifest.read_text(encoding="utf-8"), "broken")

    def test_reconcile_reports_new_pending_roles_and_preserves_default(self):
        (self.project.source / "new.md").write_text("new", encoding="utf-8")
        reply = self.command("reconcile")
        self.assertTrue(reply["changed"])
        self.assertEqual(reply["new_pending_roles"], ["new.md"])
        self.assertIn("new.md", reply["inspection"]["pending_roles"])
        self.assertEqual(reply["added_files"], [{"path": "new.md",
                          "role": "unassigned", "origin": "default"}])
        self.session.refresh_sources.assert_not_called()
        self.assertFalse(self.command("reconcile")["changed"])

    def test_durable_commit_survives_metadata_refresh_failure(self):
        preview = self.preview()
        self.session.refresh_source_metadata.side_effect = OSError("refresh")
        applied = self.command("apply", preview_id=preview["preview_id"])
        self.assertTrue(applied["changed"])
        self.assertNotIn("error", applied)
        self.assertIn("refresh", applied["refresh_error"])
        self.assertEqual(applied["sha256"],
                         read_source_manifest(self.project).sha256)
        self.assertEqual(applied["inspection"]["sha256"], applied["sha256"])
        self.assertTrue(self.command("apply", preview_id=preview[
            "preview_id"])["conflict"])

    def test_trace_failure_is_not_commit_failure(self):
        preview = self.preview()
        with patch.object(self.engine.project_trace, "emit",
                          side_effect=OSError("recording")):
            result = self.command("apply", preview_id=preview["preview_id"])
        self.assertTrue(result["changed"])
        self.assertIn("recording", result["trace_error"])
        self.assertNotIn("error", result)
        self.assertEqual(result["sha256"],
                         read_source_manifest(self.project).sha256)

    def test_concurrent_core_edit_requires_new_preview(self):
        preview = self.preview()
        concurrent = preview_source_manifest(self.project, (
            RoleEdit("supplement.md", "background"),
        ))
        result = apply_source_manifest(self.project, concurrent)
        self.assertTrue(self.command("apply", preview_id=preview[
            "preview_id"])["conflict"])
        self.assertEqual(read_source_manifest(self.project), result.snapshot)

    def test_lifecycle_observation_invalidates_preview_before_index_failure(
        self,
    ):
        preview = self.preview()
        result = SourceLifecycleResult(error="semantic reconciliation failed")

        def refresh(project, *, on_organization):
            self.assertEqual(project, self.project)
            on_organization(result)
            raise OSError("physical indexing failed")

        self.session.refresh_sources.side_effect = refresh
        with self.assertRaisesRegex(OSError, "physical indexing"):
            self.engine._refresh_source_indexes(self.project, "refresh")
        lifecycle = self.events[-1]
        self.assertEqual(lifecycle["event"], "source_organization_lifecycle")
        self.assertEqual(lifecycle["error"], result.error)
        self.assertTrue(self.command("apply", preview_id=preview[
            "preview_id"])["conflict"])
