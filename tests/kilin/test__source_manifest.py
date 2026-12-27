"""Check what a saved source manifest may hold, without any project.

A manifest can be edited by hand or damaged. Then it is refused as a whole,
so that no role and no link is used that nobody accepted.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
import unittest
from unittest.mock import patch

from kilin import _source_manifest
from kilin._source_manifest import (
    SOURCE_ORGANIZATION_FORMAT, RelationKey, canonical_path, check_aliases,
    manifest_data, parse_manifest, relation_key,
)
from kilin.source_organization import DEFAULT_SOURCE_ORGANIZATION


def _record() -> dict:
    """Return a small valid manifest that has every kind of entry."""

    return {
        "format": SOURCE_ORGANIZATION_FORMAT,
        "revision": 3,
        "source_root": {"base": "project", "path": "sources"},
        "organization": {
            "derived_from": {
                "project_type": "reviewing",
                "project_type_version": "1.0.0",
                "schema_version": 1,
                "origin": "distribution",
                "sha256": "a" * 64,
            },
            "roles": ["primary", "unassigned"],
            "default_role": "unassigned",
            "relation_types": {
                "attached_to": {"behavior": "dependency"},
                "bibliography_for": {"behavior": "dependency"},
                "related_to": {"behavior": "association"},
            },
            "automatic_rules": [{
                "id": "bibliography", "detector": "latex_bibliography",
                "relation": "bibliography_for", "mode": "apply",
            }],
            "detector_versions": {"latex_bibliography": "1"},
        },
        "files": {
            "old.md": {"role": "primary", "origin": "user"},
            "paper.tex": {"role": "primary", "origin": "user"},
            "refs.bib": {"role": "unassigned", "origin": "default"},
        },
        "relations": [{
            "source": "paper.tex", "target": "refs.bib",
            "type": "related_to", "origin": "user", "rule": None,
        }, {
            "source": "refs.bib", "target": "paper.tex",
            "type": "bibliography_for", "origin": "rule",
            "rule": "bibliography",
        }],
        "suppressed_automatic": [{
            "source": "refs.bib", "target": "old.md",
            "type": "bibliography_for",
        }],
        "unresolved": [{"path": "old.md", "reason": "removed"}],
    }


class TestSavedManifest(unittest.TestCase):

    def test_a_valid_record_is_kept_as_it_is(self) -> None:
        record = _record()
        self.assertEqual(manifest_data(parse_manifest(record)), record)
        self.assertEqual(record, _record())

    def test_one_wrong_entry_makes_the_manifest_invalid(self) -> None:
        identity = ("organization", "derived_from")
        rule = ("organization", "automatic_rules")
        for *where, value, message in (
            ("format", "kilin-source-manifest-v1", "Unsupported"),
            ("revision", -1, "revision"),
            ("source_root", "path", "elsewhere", "Source root"),
            (*identity, "schema_version", True, "identity"),
            (*identity, "origin", "internet", "identity"),
            (*identity, "sha256", "A" * 64, "identity"),
            (*identity, "project_type_version", "one", "version"),
            ("organization", "default_role", "reader", "role"),
            ("organization", "relation_types", {
                "bibliography_for": {"behavior": "dependency"},
            }, "generic relations"),
            ("organization", "detector_versions", {}, "Detector"),
            ("organization", "detector_versions", "latex_bibliography",
             "1\n", "text"),
            (*rule, [], "Detector"),
            ("files", "paper.tex", "origin", "model", "role origin"),
            ("files", "paper.tex", "role", "Main paper", "role"),
            ("files", "../paper.tex",
             {"role": "primary", "origin": "user"}, "Noncanonical"),
            ("files", "Paper.tex",
             {"role": "primary", "origin": "user"}, "alias"),
            ("relations", 0, "rule", "bibliography", "provenance"),
            ("relations", 0, "origin", "model", "provenance"),
            ("relations", 1, "rule", None, "rule"),
            ("relations", 0, "target", "paper.tex", "itself"),
            ("unresolved", 0, "reason", "unknown", "reason"),
            ("unresolved", 0, "path", "new.md", "no retained assignment"),
        ):
            with self.subTest(where=where, value=value):
                record = deepcopy(_record())
                *parents, last = where
                entry = record
                for key in parents:
                    entry = entry[key]
                entry[last] = value
                with self.assertRaisesRegex(ValueError, message):
                    parse_manifest(record)

    def test_too_many_entries_are_refused(self) -> None:
        for limit, number in (("_MAX_FILES", 3), ("_MAX_LINKS", 2),
                              ("_MAX_DECLARATIONS", 3)):
            with self.subTest(limit=limit):
                with patch.object(_source_manifest, limit, number):
                    parse_manifest(_record())
                with patch.object(_source_manifest, limit, number - 1), \
                        self.assertRaisesRegex(ValueError, "excessive"):
                    parse_manifest(_record())

    def test_missing_and_additional_fields_are_refused(self) -> None:
        for field in _record():
            with self.subTest(field=field):
                record = _record()
                del record[field]
                with self.assertRaisesRegex(ValueError, "Invalid fields"):
                    parse_manifest(record)
        with self.assertRaisesRegex(ValueError, "Invalid fields"):
            parse_manifest({**_record(), "note": "text"})


class TestPathsAndLinks(unittest.TestCase):

    def test_paths_must_be_the_same_on_every_system(self) -> None:
        for path in ("a.md", "papers/Årsrapport 2024.md", "a/b/c.tar.gz"):
            with self.subTest(path=path):
                self.assertEqual(canonical_path(path), path)
        for path in ("", "/a.md", "a//b.md", "a/./b.md", "a/../b.md",
                     "C:/a.md", "a\\b.md", "a\nb.md", "nul.md", "a?.md",
                     "folder ./a.md", "a" * 5000, None):
            with self.subTest(path=path), self.assertRaises(ValueError):
                canonical_path(path)

    def test_names_that_another_system_mixes_up_are_refused(self) -> None:
        check_aliases(("a.md", "a.md", "b/a.md", "b/c.md"))
        for first, second in (
            ("a.md", "A.md"), ("Papers/a.md", "papers/b.md"),
            ("caf\u00e9.md", "cafe\u0301.md"),
        ):
            with self.subTest(first=first), \
                    self.assertRaisesRegex(ValueError, "alias"):
                check_aliases((first, second))

    def test_ends_of_an_association_have_one_order(self) -> None:
        settings = DEFAULT_SOURCE_ORGANIZATION
        ordered = RelationKey("a.md", "b.md", "related_to")
        self.assertEqual(relation_key(
            "b.md", "a.md", "related_to", settings, normalize=True,
        ), ordered)
        with self.assertRaisesRegex(ValueError, "canonical"):
            relation_key("b.md", "a.md", "related_to", settings)
        # The order of a dependency has a meaning and is never changed.
        self.assertEqual(relation_key(
            "b.md", "a.md", "attached_to", settings, normalize=True,
        ), RelationKey("b.md", "a.md", "attached_to"))


if __name__ == "__main__":
    unittest.main()
