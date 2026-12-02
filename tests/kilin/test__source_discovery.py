"""Verify deterministic source discovery and durable manual precedence."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from configparser import ConfigParser
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import kilin
from kilin._latex_sources import (
    bibliography_names, discovery_text, resolve_companion,
)
from kilin._source_discovery import _DETECTOR_VERSIONS
from kilin.source_manifest import (
    RelationEdit, RelationKey, ResolveSourceEdit, RoleEdit,
    SourceManifestConflict, apply_source_manifest, inspect_source_manifest,
    preview_source_manifest, read_source_manifest,
)


class TestLatexSourceNames(unittest.TestCase):

    def test_literal_names_and_examples(self):
        text = r"""% \bibliography{ignored}
\addbibresource[location=local]{refs.bib}
\begin{verbatim}
\bibliography{example}
\end{verbatim}
\verb|\bibliography{inline}|
\\bibliography{escaped}
\bibliography{first, second, }
\newcommand{\mybib}{\bibliography{nested}}
\texttt{\bibliography{example}}
\\% \bibliography{comment_after_linebreak}
\addbibresource{\macro}
"""
        self.assertEqual(bibliography_names(discovery_text(text),
                                           top_level_only=True),
                         ("refs.bib", "first", "second", r"\macro"))

    def test_relative_resolution_is_selection_only(self):
        paper = Path("papers/draft.tex")
        local = Path("papers/refs.bib")
        other = Path("other/refs.bib")
        shared = Path("shared/refs.bib")
        selected = {local, other, shared}
        self.assertEqual(resolve_companion("refs", paper, selected),
                         (local, ""))
        self.assertEqual(resolve_companion("../shared/refs", paper,
                                           selected), (shared, ""))
        self.assertIn("ambiguous", resolve_companion(
            "refs", paper, {other, shared})[1])
        self.assertEqual(resolve_companion("refs", paper, {other}),
                         (other, ""))
        for name in ("./refs", "../missing/refs", "../../refs",
                     "/refs", "C:/refs", "https://host/refs", r"\macro",
                     ".", "..", "\x00refs"):
            with self.subTest(name=name):
                self.assertIsNone(resolve_companion(
                    name, paper, {other})[0])


class TestSourceDiscovery(unittest.TestCase):

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project = kilin.initialize_project(self.root / "p", "reviewing")
        self.manifest = self.project.root / "source_manifest.json"
        self.put("paper.tex", r"\bibliography{refs}")
        self.put("refs.bib", "@article{a, title={A}}")
        self.key = RelationKey("refs.bib", "paper.tex", "bibliography_for")

    def put(self, name, text):
        path = self.project.source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def preview(self, *edits, **options):
        return preview_source_manifest(self.project, edits, **options)

    def apply(self, *edits, **options):
        return apply_source_manifest(self.project,
                                     self.preview(*edits, **options))

    def keys(self):
        return {item.key for item in inspect_source_manifest(self.project)
                .active_relations}

    def test_shared_bibliography_and_compiled_companion(self):
        self.put("second.tex", r"\addbibresource{refs.bib}")
        self.put("paper.bbl", "compiled references")
        self.put("elsewhere/second.bbl", "unrelated compiled output")
        before = self.manifest.read_bytes()
        sources = {p: p.read_bytes()
                   for p in self.project.source.rglob("*") if p.is_file()}
        preview = self.preview(RoleEdit("paper.tex", "primary"))
        self.assertEqual(self.manifest.read_bytes(), before)
        expected = {
            self.key,
            RelationKey("refs.bib", "second.tex", "bibliography_for"),
            RelationKey("paper.bbl", "paper.tex", "bibliography_for"),
        }
        self.assertEqual({r.key for r in preview.discovery.added}, expected)
        self.assertEqual(preview.discovery.proposed, ())
        result = apply_source_manifest(self.project, preview)
        self.assertEqual(result.discovery, preview.discovery)
        self.assertEqual(self.keys(), expected)
        self.assertEqual({r.rule for r in result.snapshot.manifest.relations},
                         {"latex_bibliography"})
        records = result.snapshot.manifest
        self.assertEqual({r.origin for r in records.relations}, {"rule"})
        roles = {r.path: r.role for r in records.files}
        self.assertEqual(roles["paper.tex"], "primary")
        self.assertEqual(roles["refs.bib"], "unassigned")
        self.assertEqual(sources, {p: p.read_bytes() for p in sources})
        saved = self.manifest.read_bytes(), self.manifest.stat().st_mtime_ns
        self.assertFalse(self.apply().changed)
        self.assertEqual(saved, (self.manifest.read_bytes(),
                                 self.manifest.stat().st_mtime_ns))
        self.project = kilin.open_project(self.project.root)
        self.assertEqual(self.keys(), expected)

    def test_content_change_removes_only_rule_links(self):
        self.put("second.tex", r"\bibliography{refs}")
        self.apply()
        pin = RelationEdit("refs.bib", "paper.tex", "bibliography_for")
        self.apply(pin)
        self.put("paper.tex", "no bibliography")
        self.put("second.tex", "no bibliography")
        preview = self.preview()
        self.assertEqual([r.key.target for r in preview.discovery.removed],
                         ["second.tex"])
        self.assertEqual({r.key for r in preview.after.relations}, {self.key})
        self.assertEqual(preview.after.relations[0].origin, "user")
        apply_source_manifest(self.project, preview)
        self.assertEqual(self.keys(), {self.key})

    def test_suppression_survives_reopen_and_new_detector_version(self):
        self.apply()
        self.apply(RelationEdit("refs.bib", "paper.tex", "bibliography_for",
                                "unlink"))
        self.project = kilin.open_project(self.project.root)
        self.assertFalse(self.apply().changed)
        with patch.dict(_DETECTOR_VERSIONS, {"latex_bibliography": "2"}):
            mismatch = self.preview()
            self.assertFalse(mismatch.changed)
            self.assertEqual(mismatch.discovery.diagnostics[0].reason,
                             "detector_version_mismatch")
            adopted = self.apply(adopt_detector_versions=True)
            self.assertEqual(adopted.snapshot.manifest.suppressed_automatic,
                             (self.key,))
            self.assertEqual(self.keys(), set())
            restored = self.apply(RelationEdit(
                "refs.bib", "paper.tex", "bibliography_for",
                "restore_suppression"))
            self.assertEqual(restored.discovery.added[0].key, self.key)
        self.assertEqual(self.keys(), {self.key})

    def test_pr04_identity_requires_explicit_adoption(self):
        data = json.loads(self.manifest.read_text(encoding="utf-8"))
        data["organization"]["detector_versions"] = {
            "latex_bibliography": "not-implemented",
        }
        self.manifest.write_text(json.dumps(data), encoding="utf-8")
        first = self.apply()
        self.assertEqual(first.snapshot.manifest.relations, ())
        self.assertEqual(first.discovery.diagnostics[0].reason,
                         "detector_version_mismatch")
        before = read_source_manifest(self.project)
        preview = self.preview(adopt_detector_versions=True)
        self.assertEqual(preview.discovery.added[0].key, self.key)
        self.assertEqual(preview.after.organization.derived_from,
                         before.manifest.organization.derived_from)
        self.assertEqual(read_source_manifest(self.project), before)
        apply_source_manifest(self.project, preview)
        self.assertEqual(self.keys(), {self.key})

    def test_upgrade_previews_removed_edges_without_rewriting_manually(self):
        self.apply()
        self.put("paper.tex", "no bibliography")
        with patch.dict(_DETECTOR_VERSIONS, {"latex_bibliography": "2"}):
            self.assertFalse(self.apply().changed)
            self.assertEqual(self.keys(), {self.key})
            proposal = self.preview(adopt_detector_versions=True)
            self.assertEqual(proposal.discovery.removed[0].key, self.key)
            self.assertEqual(self.keys(), {self.key})
            apply_source_manifest(self.project, proposal)
            self.assertEqual(self.keys(), set())

    def test_proposals_are_not_persisted(self):
        declaration = read_source_manifest(self.project).manifest.organization
        rule = replace(declaration.declaration.automatic_rules[0],
                       mode="propose")
        settings = replace(declaration.declaration, automatic_rules=(rule,))
        result = self.apply(organization=settings)
        self.assertEqual(result.discovery.proposed[0].key, self.key)
        self.assertEqual(self.keys(), set())
        again = self.apply()
        self.assertFalse(again.changed)
        self.assertEqual(again.discovery.proposed, result.discovery.proposed)
        accepted = self.apply(RelationEdit(
            "refs.bib", "paper.tex", "bibliography_for"))
        self.assertEqual(accepted.discovery.proposed, ())
        self.assertEqual(accepted.snapshot.manifest.relations[0].origin,
                         "user")

    def test_manual_dependency_wins_over_detected_cycle(self):
        self.apply()
        result = self.apply(RelationEdit("paper.tex", "refs.bib",
                                         "attached_to"))
        self.assertEqual(result.discovery.removed[0].key, self.key)
        self.assertEqual(result.discovery.diagnostics[0].reason,
                         "dependency_cycle")
        self.assertEqual(self.keys(), {
            RelationKey("paper.tex", "refs.bib", "attached_to"),
        })
        self.assertFalse(self.apply().changed)

    def test_ambiguous_and_unselected_names_never_open_files(self):
        self.put("paper.tex", r"""\bibliography{dupe, missing, ../outside}
\addbibresource{https://host/remote.bib}
\bibliography{folder/not-selected}
""")
        self.put("a/dupe.bib", "a")
        self.put("b/dupe.bib", "b")
        (self.project.root / "outside.bib").write_text("outside")
        hidden = self.put(".git/not-selected.bib", "not selected")
        result = self.apply()
        self.assertEqual(self.keys(), set())
        problems = {d.detail for d in result.discovery.diagnostics}
        self.assertIn("dupe (ambiguous)", problems)
        self.assertIn("../outside (outside sources)", problems)
        self.assertIn("missing", problems)
        self.assertIn("folder/not-selected", problems)
        self.assertIn("https://host/remote.bib (invalid path)", problems)
        self.assertEqual(hidden.read_text(), "not selected")
        self.assertNotIn(".git/not-selected.bib", {
            r.path for r in result.snapshot.manifest.files})

    def test_stale_preview_rejects_changed_relationships(self):
        preview = self.preview()
        before = self.manifest.read_bytes()
        self.put("paper.tex", "no bibliography")
        with self.assertRaisesRegex(SourceManifestConflict, "preview changed"):
            apply_source_manifest(self.project, preview)
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_unreadable_source_preserves_previously_detected_link(self):
        self.apply()
        (self.project.source / "paper.tex").write_bytes(b"\xff")
        result = self.apply()
        self.assertFalse(result.changed)
        self.assertEqual(self.keys(), {self.key})
        self.assertEqual(result.discovery.diagnostics[0].reason,
                         "source_unavailable")
        with patch.dict(_DETECTOR_VERSIONS, {"latex_bibliography": "2"}):
            with self.assertRaisesRegex(ValueError, "unreadable active"):
                self.preview(adopt_detector_versions=True)

    def test_removed_source_requires_resolution_before_discovery(self):
        self.apply()
        (self.project.source / "refs.bib").unlink()
        self.apply()
        self.put("refs.bib", "new bibliography")
        self.assertFalse(self.apply().changed)
        self.assertEqual(self.keys(), set())
        self.apply(ResolveSourceEdit("refs.bib"))
        self.assertEqual(self.keys(), {self.key})

    def test_inactive_local_companion_blocks_basename_substitution(self):
        self.apply()
        (self.project.source / "refs.bib").unlink()
        self.apply()
        self.put("refs.bib", "replacement")
        self.put("other/refs.bib", "different bibliography")
        result = self.apply()
        self.assertEqual(self.keys(), set())
        self.assertEqual(result.discovery.diagnostics[0].reason,
                         "inactive_bibliography")
        self.assertEqual(result.discovery.diagnostics[0].detail, "refs.bib")
        self.apply(ResolveSourceEdit("refs.bib"))
        self.assertEqual(self.keys(), {self.key})

    def test_external_root_is_not_new_raw_authority(self):
        external = self.root / "external"
        external.mkdir()
        (external / "other.tex").write_text(r"\bibliography{other}")
        (external / "other.bib").write_text("external bibliography")
        profile = self.project.root / "profile.ini"
        parser = ConfigParser()
        parser.read(profile, encoding="utf-8")
        parser.set("project", "source", str(external))
        with profile.open("w", encoding="utf-8") as stream:
            parser.write(stream)
        before = {p: p.read_bytes() for p in self.root.rglob("*")
                  if p.is_file()}
        with patch("kilin._source_discovery.selected_source_file",
                   side_effect=AssertionError("Unexpected source read")):
            with self.assertRaisesRegex(ValueError, "sources"):
                self.apply()
        self.assertEqual(before, {p: p.read_bytes()
                                  for p in self.root.rglob("*")
                                  if p.is_file()})

    def test_disabled_rules_do_not_read_latex(self):
        declaration = read_source_manifest(self.project).manifest.organization
        settings = replace(declaration.declaration, automatic_rules=())
        with patch("kilin._source_discovery.selected_source_file",
                   side_effect=AssertionError("Unexpected source read")):
            result = self.apply(organization=settings)
        self.assertEqual(result.discovery.added, ())
        self.assertEqual(result.discovery.diagnostics, ())


if __name__ == "__main__":
    unittest.main()
