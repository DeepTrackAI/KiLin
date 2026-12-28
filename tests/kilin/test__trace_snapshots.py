"""Test references from one trace record to an earlier one.

The tests of the trace logger show which records are saved as references.
These follow such references, and refuse those that do not fit.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin._trace_configuration import (
    CONFIGURATION_CONTENT_REFERENCE, configuration_content_bytes,
    configuration_content_reference, resolve_configuration_reference,
)
from kilin._trace_snapshots import (
    SEMANTIC_SNAPSHOT_REFERENCE, SOURCE_SNAPSHOT_REFERENCE,
    is_snapshot_reference, resolve_semantic_reference,
    resolve_source_reference, semantic_snapshot, snapshot_bytes,
    snapshot_reference, source_snapshot,
)

_SCAN = "source.scan.completed"
_COMMIT = "source_organization.committed"


class TestSnapshotReferences(unittest.TestCase):

    def setUp(self) -> None:
        self.scan = {"selected_files": ["a.md"], "entries": [{"path": "a.md"}],
                     "complete": True}
        self.commit = {"source_organization": {"version": 1}, "operation": 7}
        self.settings = {name: {} for name in (
            "profile", "effort_levels", "router_models", "search_depth",
            "source_cards", "tools",
        )} | {"behavior": {"project": "/old", "intents": []}}

    def test_a_reference_names_an_earlier_record(self) -> None:
        reference = {"sequence": 4, "sha256": "0" * 64}
        self.assertTrue(is_snapshot_reference(reference, 5))
        for wrong in (
            None, [], {}, {"sequence": 4}, {**reference, "more": 1},
            {**reference, "sequence": 0}, {**reference, "sequence": 5},
            {**reference, "sequence": True}, {**reference, "sequence": 4.0},
            {**reference, "sha256": 0},
        ):
            with self.subTest(wrong=wrong):
                self.assertFalse(is_snapshot_reference(wrong, 5))

    def _source_reference(self) -> dict:
        encoded = snapshot_bytes(source_snapshot(_SCAN, self.scan))
        return {"complete": True, "duration": 3, **snapshot_reference(
            SOURCE_SNAPSHOT_REFERENCE, 4, encoded,
        )}

    def _semantic_reference(self) -> dict:
        encoded = snapshot_bytes(semantic_snapshot(_COMMIT, self.commit))
        return {"operation": 8, **snapshot_reference(
            SEMANTIC_SNAPSHOT_REFERENCE, 4, encoded,
        )}

    def test_references_are_replaced_by_what_they_name(self) -> None:
        """The record keeps its own fields and gets those of the other."""

        self.assertEqual(
            resolve_source_reference(
                _SCAN, self._source_reference(), 5, (4, self.scan),
            ),
            {**self.scan, "duration": 3},
        )
        self.assertEqual(
            resolve_semantic_reference(
                _COMMIT, self._semantic_reference(), 5,
                (4, _COMMIT, self.commit),
            ),
            {**self.commit, "operation": 8},
        )
        encoded = configuration_content_bytes(self.settings)
        resolved = resolve_configuration_reference(
            configuration_content_reference(4, encoded, "/new"), 5,
            (4, self.settings),
        )
        self.assertEqual(resolved, {
            **self.settings, "behavior": {"project": "/new", "intents": []},
        })
        self.assertEqual(self.settings["behavior"]["project"], "/old")

    def test_references_that_do_not_fit_are_refused(self) -> None:
        """Another record, another content, or a snapshot beside it."""

        source, semantic = self._source_reference(), self._semantic_reference()
        settings = configuration_content_reference(
            4, configuration_content_bytes(self.settings), "/new",
        )
        changed = {**self.settings, "profile": {"seed": 1}}
        for resolve, details, latest, message in (
            (resolve_source_reference, source, None, "latest"),
            (resolve_source_reference, source, (3, self.scan), "latest"),
            (resolve_source_reference, source,
             (4, {**self.scan, "entries": []}), "digest"),
            (resolve_source_reference, {**source, "entries": []},
             (4, self.scan), "Invalid"),
            (resolve_source_reference, {**source, "complete": False},
             (4, self.scan), "complete"),
            (resolve_semantic_reference, semantic, None, "latest"),
            (resolve_semantic_reference, semantic,
             (3, _COMMIT, self.commit), "latest"),
            (resolve_semantic_reference, semantic,
             (4, _COMMIT, {"source_organization": {}}), "digest"),
            (resolve_semantic_reference,
             {**semantic, "source_organization": {}},
             (4, _COMMIT, self.commit), "Invalid"),
            (resolve_semantic_reference, {**semantic, "error": "failed"},
             (4, _COMMIT, self.commit), "complete"),
            (resolve_configuration_reference, settings, None, "latest"),
            (resolve_configuration_reference, settings,
             (3, self.settings), "latest"),
            (resolve_configuration_reference, settings, (4, changed),
             "digest"),
            (resolve_configuration_reference, {**settings, "more": 1},
             (4, self.settings), "Invalid"),
        ):
            with self.subTest(resolve=resolve.__name__, message=message,
                              latest=latest):
                arguments = (
                    (details, 5, latest)
                    if resolve is resolve_configuration_reference else
                    (_SCAN if resolve is resolve_source_reference
                     else _COMMIT, details, 5, latest)
                )
                with self.assertRaisesRegex(ValueError, message):
                    resolve(*arguments)
        self.assertIn(CONFIGURATION_CONTENT_REFERENCE, settings)


if __name__ == "__main__":
    unittest.main()
