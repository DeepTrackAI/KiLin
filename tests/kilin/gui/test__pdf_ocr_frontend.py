"""Exercise the PDF recognition control using the production page functions.

The GUI exposes the setting only for accepted PDF sources, preserves a
hidden preference and uses the existing indexing save/rollback workflow.
Node runs the real functions without the Qt or OCR runtime.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import extract_function, run_node

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"


class TestPdfOcrFrontend(unittest.TestCase):

    def test_controls_and_event_wiring(self):
        page = (_WEB / "index.html").read_text(encoding="utf-8")
        start = page.index('data-settings-tab="indexing"')
        section = page[start:page.index('id="settings-memory"', start)]
        self.assertIn('id="pdf-ocr-settings"', section)
        self.assertIn('id="pdf-ocr-mode"', section)
        self.assertIn('data-settings-key="project.profile.ocr_mode"', section)
        self.assertIn('id="pdf-ocr-diagnostics"', section)
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        self.assertIn('ocr_mode: byId("pdf-ocr-mode").value',
                      extract_function(source, "collectSettings"))
        self.assertIn('byId("extensions").addEventListener("input", '
                      'showPdfOcrFields);', source)
        self.assertIn('if (data.pdf_ocr) pdfOcrStatus = data.pdf_ocr;',
                      extract_function(source, "showSettings"))
        self.assertIn('pdfOcrStatus.diagnostics',
                      extract_function(source, "renderWorkspace"))

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_visibility_validation_and_confirmed_settings(self):
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const fields = {};
const byId = (id) => (fields[id] ||= {
  id, value: "", dataset: {}, textContent: "", children: [],
  classes: new Set(),
  classList: { toggle(name, on) {
    fields[id].classes[on ? "add" : "delete"](name);
  } },
  replaceChildren(...children) { this.children = children; },
  append(item) { this.children.push(item); },
});
const document = { createElement: () => ({textContent: ""}) };
let ready = false, busy = false, applyingIndexing = false;
let profile = {extensions: [".txt"], ocr_mode: "auto",
  max_file_bytes: 1000, target_tokens: 300, max_tokens: 400,
  overlap_tokens: 40};
let pdfOcrStatus = { available: false, selected_pdf_count: 0,
  recognized_documents: 0, recognized_pages: 0, diagnostics: [] };
const supportedExtensions = new Set([".pdf", ".txt"]);
const showIndexingCapabilities = () => {};
const showMemoryPolicy = () => {};
const calls = [], asked = [];
let answer = false;
const askKilin = async (title) => { asked.push(title); return answer; };
const setBusy = (value) => { busy = value; };
const bridge = {applyIndexingSettings: (value) =>
  calls.push(JSON.parse(value))};
"""
        for name in (
            "fileTypes", "projectFileTypes", "pdfOcrApplies",
            "showPdfOcrFields", "showIndexingFields", "indexingEdits",
            "indexingProblem", "keepNewProjectValue",
        ):
            script += extract_function(source, name)
        script += "async " + extract_function(source, "saveIndexingEdits")
        script += r"""
(async () => {
showIndexingFields();
const panel = byId("pdf-ocr-settings"), mode = byId("pdf-ocr-mode");
assert.ok(panel.classes.has("hidden"));
assert.equal(mode.value, "auto");
byId("extensions").value = ".pdf";
showPdfOcrFields();
assert.ok(!panel.classes.has("hidden"));
assert.match(byId("pdf-ocr-availability").textContent, /unavailable/);
mode.dataset.before = "auto";
mode.value = "force";
await saveIndexingEdits({target: mode});
assert.equal(mode.value, "auto");
assert.deepEqual(calls, []);
assert.match(byId("model-download-status").textContent, /Always use OCR/);
byId("extensions").value = "";
showPdfOcrFields();
assert.ok(panel.classes.has("hidden"));
// Open a project accepting PDF sources, with previously recognized pages.
ready = true;
profile.extensions = [".txt", ".pdf"];
pdfOcrStatus = {available: true, selected_pdf_count: 1,
  recognized_documents: 1, recognized_pages: 2, diagnostics: [
    {path: "paper.pdf", page: 4, message: "Recognition incomplete."}
  ]};
showIndexingFields();
assert.ok(!panel.classes.has("hidden"));
assert.match(byId("pdf-ocr-summary").textContent, /2 pages recognized/);
assert.match(byId("pdf-ocr-diagnostics").children[0].textContent, /Page 4/);
mode.value = "off";
await saveIndexingEdits();
assert.equal(mode.value, "auto");
assert.deepEqual(asked, ["Rebuild the index?"]);
assert.deepEqual(calls, []);
answer = true;
mode.value = "off";
await saveIndexingEdits();
assert.deepEqual(calls, [{ocr_mode: "off"}]);
assert.equal(busy, true);
busy = false;
profile.ocr_mode = "off";
showIndexingFields();
pdfOcrStatus.available = false;
mode.value = "force";
await saveIndexingEdits();
assert.equal(mode.value, "off");
assert.equal(calls.length, 1);
// An explicit PDF import remains eligible without the ordinary suffix.
profile.extensions = [".txt"];
showIndexingFields();
assert.ok(!panel.classes.has("hidden"));
pdfOcrStatus.selected_pdf_count = 0;
showPdfOcrFields();
assert.ok(panel.classes.has("hidden"));
assert.equal(mode.value, "off");
console.log("OCR settings passed");
})().catch(error => { console.error(error); process.exit(1); });
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OCR settings passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
