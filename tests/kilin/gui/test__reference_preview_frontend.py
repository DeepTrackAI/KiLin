"""Exercise the preview of a cited source in the page, and late replies.

The tests run the functions of the page with Node.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import shutil
import unittest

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
