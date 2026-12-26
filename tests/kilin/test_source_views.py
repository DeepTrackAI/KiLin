"""Resolve source views without models, catalogs or implicit file I/O."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import kilin
from kilin.source_manifest import (
    RelationEdit, RoleEdit, SourceManifestSnapshot, SourceRoot,
    SourceRole,
    apply_source_manifest, inspect_source_manifest, preview_source_manifest,
)
from kilin.source_views import (
    SourceFileState, SourceGroup, SourceInventory, SourcePolicy,
    SourceScope, SourceViewConflict, UnavailableMember,
    capture_source_inventory, read_source_bytes, resolve_source_view,
    validate_source_view,
)
from kilin.tools import (
    EvidenceLimits, RetrievalRequest, RetrievalResult, SourceGroupCoverage,
    group_coverage,
)
from tests.kilin.retrievals._support import chunk
from tests.kilin._project_type_support import _organized_type
from tests.kilin._rag_support import _source_first_session as _session


class TestSourceViews(unittest.TestCase):
    """Preserve exact membership under different effective policies."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project = kilin.initialize_project(self.root / "p", "reviewing")
        self.a = Path("a.md")
        self.b = Path("b.md")
        self.peer = Path("other.md")
        self.si = Path("supplement.md")
        self.nested = Path("nested.md")
        self.bib = Path("refs.BIB")
        self.missing_text = Path("unreadable.md")
        self.retained = Path("earlier.md")
        self.paths = (self.a, self.b, self.peer, self.si, self.nested,
                      self.bib, self.missing_text, self.retained)
        for path in self.paths:
            (self.project.source / path).write_bytes(
                f"source: {path.as_posix()}\n".encode("utf-8")
            )
        self.edit(
            RoleEdit(self.a.as_posix(), "primary"),
            RoleEdit(self.b.as_posix(), "primary"),
            RoleEdit(self.peer.as_posix(), "reference"),
            RoleEdit(self.si.as_posix(), "supplementary"),
            RoleEdit(self.nested.as_posix(), "supplementary"),
            # An explicit scientific role cannot turn a .bib into a paper.
            RoleEdit(self.bib.as_posix(), "reference"),
            RoleEdit(self.missing_text.as_posix(), "supplementary"),
            RoleEdit(self.retained.as_posix(), "primary"),
            RelationEdit(self.si.as_posix(), self.a.as_posix(),
                         "supplement_to"),
            RelationEdit(self.si.as_posix(), self.b.as_posix(),
                         "supplement_to"),
            RelationEdit(self.nested.as_posix(), self.si.as_posix(),
                         "supplement_to"),
            RelationEdit(self.bib.as_posix(), self.a.as_posix(),
                         "bibliography_for"),
            RelationEdit(self.bib.as_posix(), self.b.as_posix(),
                         "bibliography_for"),
            RelationEdit(self.missing_text.as_posix(), self.a.as_posix(),
                         "supplement_to"),
            RelationEdit(self.peer.as_posix(), self.a.as_posix(),
                         "related_to"),
        )
        self.inspection = self.inspect()
        self.inventory = self.capture(self.inspection)
        self.policy = SourcePolicy(
            target_roles=("primary",),
            related_evidence=("supplement_to",),
            related_lookup=("bibliography_for",), grouped=True,
        )
        self.scope = SourceScope("restricted", (self.a, self.b))

    def edit(self, *edits):
        return apply_source_manifest(
            self.project, preview_source_manifest(self.project, edits)
        )

    def inspect(self):
        inspected = inspect_source_manifest(self.project)
        # Simulate the independently captured managed-version inventory.
        return replace(inspected,
                       retained_versions=(self.retained.as_posix(),))

    def capture(self, inspection, *, indexed=None, generation="c" * 64):
        files = {
            name: {"sha256": sha256(
                (self.project.source / name).read_bytes()
            ).hexdigest()}
            for name in inspection.selected
        }
        if indexed is None:
            indexed = set(map(Path, inspection.selected)) - {
                self.a, self.missing_text,
            }
        return capture_source_inventory(
            inspection, {"files": files}, indexed, generation,
        )

    def view(self, policy=None, scope=None):
        return resolve_source_view(
            self.inspection, self.inventory, policy or self.policy,
            scope if scope is not None else self.scope,
        )

    def test_shared_members_keep_two_independent_anchors(self):
        view = self.view()
        self.assertEqual(view.targets, (self.a, self.b))
        self.assertEqual(view.candidates, (self.a, self.b))
        first, second = view.groups
        self.assertEqual(first.anchor, self.a)
        self.assertEqual(first.evidence, (self.a, self.si, self.missing_text))
        self.assertEqual(second.evidence, (self.b, self.si))
        self.assertEqual(first.lookup, (self.bib,))
        self.assertEqual(second.lookup, (self.bib,))
        self.assertEqual(view.lookup, (self.bib,))
        self.assertEqual(view.evidence.count(self.si), 1)
        self.assertNotIn(self.nested, view.evidence)
        self.assertNotIn(self.bib, view.evidence)
        self.assertNotIn(self.retained, view.candidates)
        self.assertIn(UnavailableMember(self.a, "unindexed"),
                      first.unavailable)
        self.assertIn(UnavailableMember(self.missing_text, "unindexed"),
                      first.unavailable)
        self.assertEqual(view.operation.revision,
                         self.inspection.snapshot.manifest.revision)
        self.assertEqual(view.operation.manifest_sha256,
                         self.inspection.snapshot.sha256)
        self.assertEqual(view.operation.selected_generation,
                         self.inventory.generation)

    def test_different_policies_and_associations_remain_independent(self):
        no_links = self.view(SourcePolicy(target_roles=("primary",)))
        self.assertEqual(no_links.evidence, (self.a, self.b))
        self.assertEqual(no_links.lookup, ())
        association = self.view(SourcePolicy(
            related_evidence=("related_to",),
            related_lookup=("bibliography_for",),
        ), SourceScope())
        self.assertEqual(association.candidates, (self.a, self.b, self.peer))
        groups = {group.anchor: group for group in association.groups}
        self.assertIn(self.peer, groups[self.a].evidence)
        self.assertIn(self.a, groups[self.peer].evidence)
        self.assertNotIn(self.b, groups[self.peer].evidence)
        self.assertEqual(groups[self.peer].lookup, ())
        self.assertNotEqual(no_links.operation, association.operation)
        evidence_only = self.view(SourcePolicy(
            related_evidence=("bibliography_for",),
        ))
        self.assertNotIn(self.bib, evidence_only.evidence)
        self.assertEqual(evidence_only.lookup, ())

    def test_separate_target_candidate_and_related_role_filters(self):
        view = self.view(SourcePolicy(
            target_roles=("primary",), candidate_roles=("reference",),
            related_evidence=("supplement_to",), evidence_roles=(),
            related_lookup=("bibliography_for",),
            lookup_roles=("reference",),
        ), SourceScope("preferred", (self.a,)))
        self.assertEqual(view.targets, (self.a,))
        self.assertEqual(view.candidates, (self.peer,))
        self.assertEqual(view.groups[0].evidence, (self.a,))
        self.assertEqual(view.groups[0].lookup, (self.bib,))
        self.assertEqual(view.groups[1].anchor, self.peer)
        self.assertNotIn(self.b, view.evidence)
        # Restriction limits anchors even if other candidate roles match.
        restricted = self.view(view.operation.policy,
                               SourceScope("restricted", (self.a,)))
        self.assertEqual(restricted.candidates, ())
        self.assertEqual(restricted.evidence, (self.a,))

    def test_explicit_lookup_allows_physical_nonpaper_targets(self):
        for path in (self.bib, self.si, self.retained):
            with self.subTest(path=path):
                scope = SourceScope("restricted", (path,))
                with self.assertRaisesRegex(ValueError, "ineligible"):
                    self.view(SourcePolicy(), scope)
                lookup = self.view(SourcePolicy(purpose="lookup"), scope)
                self.assertEqual(lookup.targets, (path,))
                self.assertEqual(lookup.evidence, ())
                self.assertEqual(lookup.lookup, (path,))
                self.assertEqual(lookup.candidates, ())

    def test_preferred_lookup_also_offers_the_other_files(self):
        view = self.view(SourcePolicy(purpose="lookup"),
                         SourceScope("preferred", (self.si, self.bib)))
        self.assertEqual(view.targets[:2], (self.si, self.bib))
        self.assertEqual(set(view.targets), set(self.paths))
        self.assertEqual(len(view.targets), len(self.paths))

    def test_an_unresolved_file_brings_no_other_file_with_it(self):
        policy = SourcePolicy(purpose="lookup",
                              related_lookup=("supplement_to",))
        scope = SourceScope("restricted", (self.si,))
        self.assertEqual(self.view(policy, scope).lookup,
                         (self.si, self.nested))
        (self.project.source / self.si).unlink()
        self.edit()
        (self.project.source / self.si).write_bytes(b"another source")
        self.edit()
        inspected = self.inspect()
        view = resolve_source_view(inspected, self.capture(inspected),
                                   policy, scope)
        self.assertEqual(view.lookup, (self.si,))

    def test_restricted_empty_and_invalid_scope_never_widen(self):
        empty = self.view(scope=SourceScope("restricted"))
        self.assertEqual(empty.targets, ())
        self.assertEqual(empty.candidates, ())
        self.assertEqual(empty.groups, ())
        self.assertEqual(empty.evidence, ())
        self.assertNotEqual(empty.operation, self.view().operation)
        for path in (Path("absent.md"), Path("A.md")):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "unselected"):
                    self.view(scope=SourceScope("restricted", (path,)))

    def test_missing_and_unresolved_members_do_not_grant_access(self):
        (self.project.source / self.si).unlink()
        self.edit()
        inspected = self.inspect()
        inventory = self.capture(inspected)
        view = resolve_source_view(inspected, inventory,
                                   self.policy, self.scope)
        self.assertNotIn(self.si, view.evidence)
        for group in view.groups:
            self.assertIn(UnavailableMember(self.si, "unselected"),
                          group.unavailable)
        excluded = resolve_source_view(
            inspected, inventory, replace(self.policy, evidence_roles=()),
            self.scope,
        )
        self.assertNotIn(UnavailableMember(self.si, "unselected"),
                         excluded.unavailable)
        (self.project.source / self.si).write_bytes(b"different source")
        self.edit()
        inspected = self.inspect()
        view = resolve_source_view(inspected, self.capture(inspected),
                                   self.policy, self.scope)
        self.assertNotIn(self.si, view.evidence)
        self.assertIn(UnavailableMember(self.si, "unresolved"),
                      view.unavailable)
        # The replacement remains explicitly inspectable as a physical file.
        raw = resolve_source_view(
            inspected, self.capture(inspected), SourcePolicy(purpose="raw"),
            SourceScope("restricted", (self.si,)),
        )
        self.assertEqual(raw.lookup, (self.si,))
        self.assertEqual(raw.evidence, ())

    def test_unknown_policy_identifiers_use_saved_vocabulary(self):
        for policy in (
            SourcePolicy(target_roles=("future_role",)),
            SourcePolicy(candidate_roles=("future_role",)),
            SourcePolicy(evidence_roles=("future_role",)),
            SourcePolicy(lookup_roles=("future_role",)),
            SourcePolicy(related_evidence=("future_relation",)),
            SourcePolicy(related_lookup=("future_relation",)),
        ):
            with self.subTest(policy=policy):
                with self.assertRaisesRegex(ValueError, "unaccepted"):
                    self.view(policy)

    def test_external_type_vocabulary_is_used_without_builtin_role_names(self):
        from kilin.project_type import _parse_project_type
        from kilin._source_manifest import (
            RelationKey, SourceRelation, manifest_data, parse_manifest,
        )

        config = _parse_project_type("custom", _organized_type(),
                                     bind_tools=False)
        original = self.inspection.snapshot.manifest
        organization = replace(
            original.organization,
            derived_from=replace(original.organization.derived_from,
                                 project_type="custom", origin="user"),
            declaration=config.source_organization,
        )
        manifest = replace(
            original, organization=organization,
            files=(SourceRole("a.md", "article", "user"),
                   SourceRole("refs.BIB", "references", "user")),
            relations=(SourceRelation(
                RelationKey("refs.BIB", "a.md", "citations_for"), "user",
            ),),
        )
        manifest = parse_manifest(manifest_data(manifest))
        inspection = replace(
            self.inspection,
            snapshot=SourceManifestSnapshot(manifest, "d" * 64),
            selected=("a.md", "refs.BIB"), retained_versions=(),
        )
        inventory = self.capture(inspection)
        intent = config.intents["explain"]
        policy = SourcePolicy(
            target_roles=("article",),
            related_evidence=intent.related_evidence,
            related_lookup=intent.related_lookup,
        )
        view = resolve_source_view(inspection, inventory, policy)
        self.assertEqual(view.targets, (self.a,))
        self.assertEqual(view.evidence, (self.a,))
        self.assertEqual(view.lookup, (self.bib,))
        self.assertEqual(view.operation.policy, policy)

    def test_pure_resolution_uses_no_scanner_catalog_or_file_io(self):
        with (
            patch.object(Path, "open", side_effect=AssertionError),
            patch.object(Path, "resolve", side_effect=AssertionError),
            patch("kilin.project_type.project_type_catalog",
                  side_effect=AssertionError),
        ):
            view = self.view()
            validate_source_view(view, self.inspection, self.inventory,
                                 self.policy, self.scope)
        with self.assertRaises(FrozenInstanceError):
            view.targets = ()
        with self.assertRaises(FrozenInstanceError):
            view.groups[0].evidence = ()
        with self.assertRaises(FrozenInstanceError):
            view.operation.policy.grouped = False
        with self.assertRaises(FrozenInstanceError):
            view.operation.inventory.files[0].sha256 = None

    def test_operation_conflicts_include_exact_semantic_bytes(self):
        view = self.view()
        manifest_path = self.project.root / "source_manifest.json"
        manifest_path.write_bytes(manifest_path.read_bytes() + b"\n")
        current = self.inspect()
        self.assertEqual(current.snapshot.manifest.revision,
                         view.operation.revision)
        self.assertNotEqual(current.snapshot.sha256,
                            view.operation.manifest_sha256)
        with self.assertRaisesRegex(SourceViewConflict, "restart"):
            validate_source_view(view, current, self.inventory,
                                 self.policy, self.scope)
        for inventory, policy, scope in (
            (replace(self.inventory, index_generation="d" * 64),
             self.policy, self.scope),
            (self.inventory, replace(self.policy, grouped=False), self.scope),
            (self.inventory, self.policy, SourceScope("restricted")),
        ):
            with self.subTest(inventory=inventory, policy=policy, scope=scope):
                with self.assertRaisesRegex(SourceViewConflict, "restart"):
                    validate_source_view(view, self.inspection, inventory,
                                         policy, scope)
        # Historical identity is also captured, not inferred from filenames.
        with self.assertRaisesRegex(SourceViewConflict, "restart"):
            validate_source_view(
                view, replace(self.inspection, retained_versions=()),
                self.inventory, self.policy, self.scope,
            )

    def test_a_view_whose_file_lost_its_role_is_a_conflict(self):
        view = self.view()
        self.edit(RoleEdit(self.b.as_posix(), "reference"))
        with self.assertRaisesRegex(SourceViewConflict, "no longer valid"):
            validate_source_view(view, self.inspect(), self.inventory,
                                 self.policy, self.scope)

    def test_operation_conflicts_include_physical_contents_and_selection(self):
        view = self.view()
        (self.project.source / self.b).write_bytes(b"updated source")
        changed = self.capture(self.inspection)
        self.assertNotEqual(changed.generation, self.inventory.generation)
        with self.assertRaises(SourceViewConflict):
            validate_source_view(view, self.inspection, changed,
                                 self.policy, self.scope)
        (self.project.source / "new.md").write_bytes(b"new source")
        inspected = self.inspect()
        with self.assertRaisesRegex(SourceViewConflict, "inventory changed"):
            resolve_source_view(inspected, self.inventory, self.policy,
                                self.scope)
        fresh = self.capture(inspected)
        # No role is inferred from today's default for an unreconciled path.
        resolved = resolve_source_view(inspected, fresh, SourcePolicy())
        self.assertNotIn(Path("new.md"), resolved.targets)

    def test_capture_rejects_stale_index_and_missing_digest(self):
        for files, indexed in (
            ({"outside.md": {"sha256": "a" * 64}}, ()),
            ({}, (Path("outside.md"),)),
        ):
            with self.subTest(files=files, indexed=indexed):
                with self.assertRaises(SourceViewConflict):
                    capture_source_inventory(self.inspection, {"files": files},
                                             indexed, "c" * 64)
        with self.assertRaisesRegex(ValueError, "content digest"):
            capture_source_inventory(self.inspection, {"files": {}},
                                     (self.a,), "c" * 64)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            capture_source_inventory(
                self.inspection, {"files": {"a.md": {"sha256": "bad"}}},
                (), "c" * 64,
            )
        unknown = capture_source_inventory(self.inspection, {"files": {}},
                                           (), "c" * 64)
        view = resolve_source_view(self.inspection, unknown, self.policy,
                                   self.scope)
        self.assertIn(UnavailableMember(self.a, "raw_unavailable"),
                      view.unavailable)

    def test_raw_read_checks_membership_digest_and_containment(self):
        view = self.view()
        self.assertEqual(read_source_bytes(
            self.project.root, self.project.source, view, self.bib,
        ), (self.project.source / self.bib).read_bytes())
        with patch.object(Path, "read_bytes", side_effect=AssertionError):
            for path in (self.nested, Path("unselected.md"), Path("A.md")):
                with self.subTest(path=path):
                    with self.assertRaises(SourceViewConflict):
                        read_source_bytes(self.project.root,
                                          self.project.source, view, path)
        (self.project.source / self.bib).write_bytes(b"changed bibliography")
        with self.assertRaisesRegex(SourceViewConflict, "bytes changed"):
            read_source_bytes(self.project.root, self.project.source, view,
                              self.bib)
        outside = self.root / "outside.md"
        outside.write_bytes(b"outside")
        source = self.project.source / self.bib
        source.unlink()
        try:
            source.symlink_to(outside)
        except (OSError, NotImplementedError):
            return
        with patch.object(Path, "read_bytes", side_effect=AssertionError):
            with self.assertRaises(SourceViewConflict):
                read_source_bytes(self.project.root, self.project.source,
                                  view, self.bib)

    def test_external_root_is_not_a_raw_read_authorization(self):
        external = SourceRoot("absolute", self.root.as_posix())
        snapshot = SourceManifestSnapshot(
            replace(self.inspection.snapshot.manifest, source_root=external),
            "a" * 64,
        )
        inspected = replace(self.inspection, snapshot=snapshot,
                            source_root=external)
        with self.assertRaisesRegex(ValueError, "project sources"):
            resolve_source_view(inspected, self.inventory,
                                SourcePolicy(purpose="raw"), self.scope)
        view = self.view()
        with patch.object(Path, "read_bytes", side_effect=AssertionError):
            with self.assertRaisesRegex(SourceViewConflict, "Source root"):
                read_source_bytes(self.project.root, self.root, view, self.a)
        with self.assertRaisesRegex(SourceViewConflict, "project sources"):
            resolve_source_view(replace(self.inspection, source_root=external),
                                self.inventory)

    def test_coverage_never_claims_unread_anchor_or_duplicate_chunk(self):
        view = self.view()
        shared = chunk("shared", "original supplement", path=str(self.si))
        passages = (shared,)
        coverage = tuple(group_coverage(group, passages)
                         for group in view.groups)
        result = RetrievalResult(passages, (self.si,), {"complete": False},
                                 coverage, view)
        self.assertIs(result.passages[0], shared)
        self.assertEqual(result.passages[0].path, self.si)
        self.assertEqual(result.sources, (self.si,))
        self.assertTrue(all(not row.anchor_represented for row in coverage))
        self.assertTrue(all(row.represented == (self.si,)
                            for row in coverage))
        self.assertEqual(coverage[0].omitted, (self.bib,))
        self.assertEqual(coverage[1].omitted, (self.b, self.bib))
        self.assertEqual(json.loads(json.dumps(result.coverage))["groups"],
                         [row.data() for row in coverage])
        with self.assertRaisesRegex(ValueError, "Duplicate physical"):
            RetrievalResult((shared, shared), (self.si,), {}, coverage, view)
        with self.assertRaisesRegex(ValueError, "requires group coverage"):
            RetrievalResult(passages, (self.si,), {}, (), view)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            RetrievalResult(passages, (self.si,), {}, (
                SourceGroupCoverage(view.groups[0], ()),
            ), view)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            RetrievalResult((chunk("bad", path=str(self.nested)),),
                            (self.nested,), {}, (), view)
        with self.assertRaisesRegex(ValueError, "Unindexed"):
            SourceGroupCoverage(view.groups[0], (self.a,))
        with self.assertRaisesRegex(ValueError, "represented physical"):
            RetrievalResult(passages, (self.a, self.si), {}, coverage, view)
        bib_passages = (chunk("bib", "lookup", path=str(self.bib)),)
        bib_coverage = tuple(group_coverage(group, bib_passages)
                             for group in view.groups)
        with self.assertRaisesRegex(ValueError, "eligible evidence"):
            RetrievalResult(bib_passages, (self.bib,), {}, bib_coverage, view)

    def test_a_result_must_agree_with_its_view(self):
        view = self.view()
        shared = chunk("shared", "original supplement", path=str(self.si))
        groups = tuple(group_coverage(group, (shared,))
                       for group in view.groups)
        valid = {"passages": (shared,), "sources": (self.si,),
                 "coverage": {}, "groups": groups, "view": view}
        self.assertEqual(RetrievalResult(**valid).groups, groups)
        for changes, message in (
            ({"groups": list(groups)}, "tuple of SourceGroupCoverage"),
            ({"groups": view.groups}, "tuple of SourceGroupCoverage"),
            ({"groups": (*groups, groups[0])}, "Duplicate group"),
            ({"view": None}, "requires a resolved view"),
            ({"view": None, "groups": (), "coverage": {"groups": []}},
             "requires a resolved view"),
            ({"view": view.operation}, "resolved SourceView"),
            ({"passages": [shared]}, "index generation"),
            ({"passages": (chunk("a", path=str(self.a)),)},
             "index generation"),
            ({"coverage": {"groups": []}}, "Conflicting"),
        ):
            with self.subTest(changes=list(changes), message=message), \
                    self.assertRaisesRegex(ValueError, message):
                RetrievalResult(**{**valid, **changes})
        with self.assertRaisesRegex(ValueError, "requires a SourceGroup"):
            SourceGroupCoverage(self.a, ())
        with self.assertRaisesRegex(ValueError, "nonmembers"):
            SourceGroupCoverage(view.groups[0], (self.peer,))

    def test_operations_and_views_check_themselves(self):
        view = self.view()
        absent = Path("absent.md")
        preferred = self.view(scope=SourceScope("preferred", (self.a,)))
        for record, changes, message in (
            (view.operation, {"revision": -1}, "revision"),
            (view.operation, {"revision": True}, "revision"),
            (view.operation, {"source_root": "sources"}, "declaration"),
            (view.operation, {"retained_versions": (absent,)},
             "must be selected"),
            (view.operation,
             {"scope": SourceScope("restricted", (absent,))}, "unselected"),
            (view, {"operation": view.operation.scope}, "SourceOperation"),
            (view, {"groups": list(view.groups)}, "tuple of SourceGroup"),
            (view, {"groups": view.groups[::-1]}, "ordered anchors"),
            (view, {"targets": view.targets[:1],
                    "candidates": view.candidates[:1],
                    "groups": view.groups[:1]}, "restricted scope"),
            (preferred, {"operation": replace(
                preferred.operation,
                scope=SourceScope("preferred", (self.nested,)),
            )}, "must remain targets"),
        ):
            with self.subTest(record=type(record).__name__,
                              message=message), \
                    self.assertRaisesRegex(ValueError, message):
                replace(record, **changes)

    def test_request_keeps_view_and_rejects_incompatible_strategy(self):
        view = self.view()
        request = RetrievalRequest("memory", EvidenceLimits(3, 1, 3, 1000),
                                   view=view)
        self.assertIs(request.view, view)
        self.assertEqual(request.source_scope, self.scope)
        with self.assertRaisesRegex(ValueError, "differs"):
            replace(request, scope=())
        with self.assertRaisesRegex(ValueError, "requires source_first"):
            replace(request, strategy="hybrid")
        session = _session()
        stale = replace(self.inventory, index_generation="d" * 64)
        with patch.object(session, "_source_operation_state",
                          return_value=(self.inspection, stale)):
            with self.assertRaises(SourceViewConflict):
                session._retrieve_for_tool(request)
        session.embedding_session.embed_query.assert_not_called()

    def test_forged_membership_does_not_validate_as_current_view(self):
        view = self.view()
        group = replace(view.groups[0], evidence=(self.a, self.nested))
        forged = replace(view, groups=(group, view.groups[1]))
        with self.assertRaises(SourceViewConflict):
            validate_source_view(forged, self.inspection, self.inventory,
                                 self.policy, self.scope)
        with self.assertRaisesRegex(ValueError, "unselected"):
            replace(view, groups=(replace(group, evidence=(
                self.a, Path("absent.md"),
            )), view.groups[1]))


class TestSourceViewDeclarations(unittest.TestCase):
    def test_scope_and_policy_validate_immutable_operands(self):
        for mode, paths in (
            ("unknown", ()), ("project", (Path("a.md"),)),
            ("preferred", ()), ("restricted", [Path("a.md")]),
            ("restricted", (Path("../outside.md"),)),
            ("restricted", (Path("C:\\outside.md"),)),
            ("restricted", (Path("a.md"), Path("A.md"))),
            ("restricted", (Path("a.md"), Path("a.md"))),
        ):
            with self.subTest(mode=mode, paths=paths):
                with self.assertRaises(ValueError):
                    SourceScope(mode, paths)
        for kwargs in (
            {"purpose": "publication"}, {"grouped": 1},
            {"target_roles": ["primary"]}, {"candidate_roles": ("",)},
            {"related_evidence": ("related_to", "related_to")},
            {"related_lookup": ("UPPER",)},
            {"purpose": "raw", "grouped": True},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    SourcePolicy(**kwargs)

    def test_inventory_is_order_stable_and_rejects_invalid_records(self):
        a = SourceFileState(Path("a.md"), "a" * 64, True)
        b = SourceFileState(Path("b.md"), "b" * 64)
        left = SourceInventory((b, a), "c" * 64)
        right = SourceInventory((a, b), "c" * 64)
        self.assertEqual(left, right)
        self.assertEqual(left.generation, right.generation)
        self.assertNotEqual(left.generation, replace(
            left, files=(a, replace(b, indexed=True)),
        ).generation)
        for files in ([a], (a, a), (a, "bad")):
            with self.subTest(files=files):
                with self.assertRaises(ValueError):
                    SourceInventory(files, "c" * 64)
        with self.assertRaises(ValueError):
            SourceFileState(Path("a.md"), None, True)
        with self.assertRaises(ValueError):
            SourceGroup(Path("a.md"), (Path("refs.bib"),), (Path("a.md"),))

    def test_groups_name_their_anchor_and_what_is_missing(self):
        a, b = Path("a.md"), Path("b.md")
        missing = UnavailableMember(b, "unindexed")
        self.assertEqual(
            SourceGroup(a, (a, b), (), (missing,)).unavailable, (missing,),
        )
        with self.assertRaisesRegex(ValueError, "Unknown"):
            UnavailableMember(b, "hidden")
        with self.assertRaisesRegex(ValueError, "include its anchor"):
            SourceGroup(a, (b,), ())
        for unavailable in ([missing], (b,), (missing, missing)):
            with self.subTest(unavailable=unavailable), \
                    self.assertRaisesRegex(ValueError, "unavailable"):
                SourceGroup(a, (a, b), (), unavailable)


if __name__ == "__main__":
    unittest.main()
