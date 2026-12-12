"""Construct and inspect semantic snapshot fixtures.

Use the source snapshot recording infrastructure with independent semantic
operation payloads to exercise exact historical reconstruction.

"""

import unittest

from kilin._trace_snapshots import (
    SEMANTIC_SNAPSHOT_EVENTS, SEMANTIC_SNAPSHOT_REFERENCE,
)
from tests.kilin.system_testing import _trace_support as sources


REFERENCE = SEMANTIC_SNAPSHOT_REFERENCE
OBSERVED = sources.SEMANTIC
COMMITTED = "source_organization.committed"
RECONCILED = "source_organization.reconciled"
APPLIED = "gui.source_organization.apply.completed"


def semantic_details(kind, value=1):
    """Supply exact shared state with deliberately independent outcomes."""

    observed = sources.observation(OBSERVED, value)
    if kind == OBSERVED:
        return observed
    return {
        "source_organization": observed["source_organization"],
        "revision": value,
        "previous_revision": value - 1,
        "sha256": "b" * 64,
        "command_id": kind,
        "extra": {"kind": kind, "text": "KíLín", "null": None},
    }


def semantic_nodes(payload):
    """Read only semantic operation nodes in their allocation order."""

    return sorted([
        node for session in payload["sessions"].values()
        for node in session.get("operations", {}).values()
        if node["event"]["event_type"] in SEMANTIC_SNAPSHOT_EVENTS
    ], key=lambda node: node["event"]["sequence"])


class SemanticSnapshotFixture(unittest.TestCase):
    """Record semantic snapshots using the source trace fixture."""

    def setUp(self):
        fixture = sources.SourceSnapshotFixture()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture

    def _emit(self, logger, kind, value=1, **kwargs):
        data = semantic_details(kind, value)
        logger.emit(kind, component="semantic_fixture", data=data, **kwargs)
        return data

    def _nodes(self):
        return semantic_nodes(self.fixture._raw())
