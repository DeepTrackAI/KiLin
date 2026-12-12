"""Exercise the independent desktop preview path and stale reply handling.

Node tests exercise the production browser functions. Qt tests use a
mocked worker pool, so they do not create an application or load models.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import asdict
import importlib
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import Mock, patch

from kilin.rag import Evidence
from tests.kilin.gui._frontend_support import extract_function, run_node

_APP = Path(__file__).resolve().parents[3] / "kilin/gui/web/app.js"


class TestReferencePreviewFrontend(unittest.TestCase):

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_preview_requests_are_correlated_to_the_exact_displayed_turn(self):
        source = _APP.read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const requests = [];
const bridge = { previewReference: (...args) => requests.push(args) };
let activeConversationId = "a";
let openProjectPath = "/project";
let reading = { id: "b" };
let activeReference = null;
let referenceRequestId = 0;
const byId = () => ({});
const classes = { add: () => {}, remove: () => {} };
const button = { classList: classes };
const holder = { classList: classes, append: () => {} };
const makeSourcePreview = () => ({
  note: {}, close: { addEventListener: () => {} },
  preview: { remove: () => {}, scrollIntoView: () => {} },
});
"""
        for name in (
            "clearSourcePreview", "openReference", "matchesReference",
        ):
            script += extract_function(source, name)
        script += r"""
const item = (id) => ({ dataset: { turnIndex: "0", conversationId: id } });
const reply = (id, uuid, request) => ({ project: "/project",
  conversation_id: id, turn_uuid: uuid, turn_index: 0, citation: 1,
  request_id: request });
const evidence = { citation: 1 };
openReference(item("b"), evidence, button, holder, "uuid-b");
assert.deepEqual(requests[0], ["b", "uuid-b", 0, 1, 1]);
assert.ok(matchesReference(reply("b", "uuid-b", 1)));
assert.ok(!matchesReference(reply("a", "uuid-a", 1)));
assert.ok(!matchesReference(reply("b", "wrong", 1)));
// Collapse then reopen the same citation: an earlier reply cannot win.
openReference(item("b"), evidence, button, holder, "uuid-b");
assert.equal(activeReference, null);
openReference(item("b"), evidence, button, holder, "uuid-b");
assert.ok(!matchesReference(reply("b", "uuid-b", 1)));
assert.ok(matchesReference(reply("b", "uuid-b", 2)));
// Change the view before the saved file arrives. The old DOM is rejected.
reading = { id: "c" };
assert.ok(!matchesReference(reply("b", "uuid-b", 2)));
openReference(item("b"), evidence, button, holder, "uuid-b");
assert.equal(requests.length, 2);
// The currently generating chat uses exactly the same slot.
reading = null;
openReference(item("a"), evidence, button, holder, "uuid-a");
assert.deepEqual(requests[2], ["a", "uuid-a", 0, 1, 3]);
assert.ok(matchesReference(reply("a", "uuid-a", 3)));
openProjectPath = "/different";
assert.ok(!matchesReference(reply("a", "uuid-a", 3)));
console.log("reference correlation passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("reference correlation passed", result.stdout)

    def test_success_and_error_use_the_same_correlation_guard(self):
        source = _APP.read_text(encoding="utf-8")
        self.assertIn("if (!matchesReference(data)) return;",
                      extract_function(source, "renderSourcePreview"))
        start = source.index('data.event === "reference_error"')
        end = source.index("data.event ===", start + 1)
        self.assertIn("if (matchesReference(data))", source[start:end])


class TestDesktopReferenceBridge(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            cls.window = importlib.import_module("kilin.gui.window")
        except ModuleNotFoundError as error:
            if error.name and error.name.startswith("PySide6"):
                raise unittest.SkipTest("PySide6 is not installed") from error
            raise

    def setUp(self):
        self.bridge = self.window.ChatBridge()
        self.events = []
        self.commands = []
        self.bridge.event.connect(self.events.append)
        self.bridge.commandRequested.connect(self.commands.append)
        # Never launch a thread in tests without a native application.
        self.bridge._preview_pool = Mock()
        self.root = Path("/project")
        self.a = self.turn("a", "a.pdf", 2)
        self.b = self.turn("b", "b.pdf", 7)
        self.bridge._capture_reference_event({
            "event": "opened", "project": str(self.root),
            "active_conversation_id": "active", "turns": [self.a],
        })
        self.bridge._preview_turns.set_viewed("viewed", [self.b])

    @staticmethod
    def turn(identifier, name, page):
        evidence = Evidence(1, Path(name), 2, 2, None, name, page=page,
                            kind="pdf_page", section=f"Page {page}")
        return {
            "conversation_turn_uuid": identifier * 32,
            "evidence": [dict(asdict(evidence), path=name)],
        }

    def test_viewed_preview_is_queued_locally_not_sent_to_engine(self):
        self.bridge.previewReference("viewed", "b" * 32, 0, 1, 1)
        self.assertEqual(self.commands, [])
        job = self.bridge._preview_pool.start.call_args.args[0]
        self.assertEqual(job._evidence.path, Path("b.pdf"))
        self.assertEqual(job._evidence.page, 7)
        self.assertEqual(self.events, [])
        # Exercise the actual runnable separately from Qt signal delivery.
        complete = Mock()
        job._complete = complete
        with patch.object(self.window, "_preview_saved_evidence",
                          return_value={"page": 7}) as reader:
            job.run()
        reader.assert_called_once_with(job._cache, self.root, job._evidence)
        result = complete.call_args.args[0]
        self.bridge._deliver_reference(result)
        self.assertEqual(json.loads(self.events[-1])["page"], 7)
        self.assertEqual(json.loads(self.events[-1])["conversation_id"],
                         "viewed")

    def test_new_request_and_project_close_discard_late_results(self):
        self.bridge.previewReference("viewed", "b" * 32, 0, 1, 1)
        first = dict(self.bridge._preview_request)
        self.bridge.previewReference("active", "a" * 32, 0, 1, 2)
        second = dict(self.bridge._preview_request)
        self.bridge._deliver_reference({**first, "event": "reference_error"})
        self.assertEqual(self.events, [])
        old_cache = self.bridge._preview_cache
        self.bridge._clear_reference_project()
        self.assertIsNot(self.bridge._preview_cache, old_cache)
        self.bridge._deliver_reference({
            **second, "event": "reference_preview",
        })
        self.assertEqual(self.events, [])
        self.assertIsNone(self.bridge.project_root)
        self.assertEqual(self.commands, [])

    def test_invalid_identity_is_preview_local_error_without_read(self):
        self.bridge.previewReference("viewed", "a" * 32, 0, 1, 1)
        self.bridge._preview_pool.start.assert_not_called()
        self.assertEqual(self.commands, [])
        error = json.loads(self.events[-1])
        self.assertEqual(error["event"], "reference_error")
        self.assertEqual(error["request_id"], 1)

    def test_worker_failure_is_correlated_and_never_an_answer_error(self):
        self.bridge.previewReference("active", "a" * 32, 0, 1, 1)
        job = self.bridge._preview_pool.start.call_args.args[0]
        job._complete = Mock()
        with patch.object(self.window, "_preview_saved_evidence",
                          side_effect=RuntimeError("reader failed")):
            job.run()
        result = job._complete.call_args.args[0]
        self.bridge._deliver_reference(result)
        self.assertEqual(json.loads(self.events[-1])["event"],
                         "reference_error")
        self.assertEqual(result["conversation_id"], "active")
        self.assertEqual(self.commands, [])

    def test_answer_completion_does_not_replace_viewed_snapshot(self):
        self.bridge._capture_reference_event({
            "event": "answered", "turn": self.turn("c", "c.pdf", 4),
        })
        self.bridge.previewReference("viewed", "b" * 32, 0, 1, 1)
        job = self.bridge._preview_pool.start.call_args.args[0]
        self.assertEqual(job._evidence.path, Path("b.pdf"))
        self.bridge.previewReference("active", "c" * 32, 1, 1, 2)
        job = self.bridge._preview_pool.start.call_args.args[0]
        self.assertEqual(job._evidence.path, Path("c.pdf"))
