"""Verify GUI rendering of source-classified OCR diagnostics with Node.

The production JavaScript functions run with small DOM stand-ins. Runtime
failures are grouped by the source layer; the GUI only presents the supplied
outcomes and their severity.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import extract_function, run_node
from tests.kilin.gui._page_support import PageFixture

_WEB = Path(__file__).resolve().parents[3] / "kilin/gui/web"


class TestDiagnosticsInThePage(PageFixture):

    def test_button_at_the_files_leads_to_the_details(self) -> None:
        self.page(r"""
const page_diagnostics = [{ path: "a.pdf", page: 3, severity: "warning",
  message: "No text was recognized." }];
send("opened", { ...E.opened,
  profile: { ...E.opened.profile, extensions: [".md", ".pdf"] },
  pdf_ocr: { ...E.opened.pdf_ocr, page_diagnostics } });
assert.ok(shown("pdf-ocr-warning"));
click("pdf-ocr-open-details");
assert.ok(shown("pdf-ocr-details") && at("pdf-ocr-details").open);
assert.equal(text("pdf-ocr-diagnostics"),
  "a.pdf · Page 3: Warning: No text was recognized.");
""")


    def test_each_warning_says_what_to_do(self) -> None:
        self.page(r"""
const profile = { ...E.opened.profile, extensions: [".md", ".pdf"] };
const open = (pdf_ocr, more = {}) => send("opened", { ...E.opened, profile,
  pdf_ocr: { ...E.opened.pdf_ocr, ...pdf_ocr }, ...more });
const repair = "Repair or update KíLín and open the project again.";
open({ environment_diagnostics: [{ message: "No engine", severity: "error",
  page_count: 2, sources: [{ path: "a.pdf", pages: [1, 2] }] }] });
assert.ok(text("pdf-ocr-warning").endsWith(repair));
assert.ok(text("pdf-ocr-availability").endsWith(repair));
for (const [count, files, pronoun] of [[1, "1 PDF", "it"],
                                       [2, "2 PDFs", "them"]]) {
  const words = `The saved text of ${files} is missing. `
    + `Open the project again to read ${pronoun}.`;
  open({ missing_cache_count: count });
  assert.equal(text("pdf-ocr-warning"), words);
  assert.ok(text("pdf-ocr-summary").endsWith(` ${words}`));
}
open({}, { source_read_failures: [{ path: "a.docx", message: "Damaged" }] });
assert.equal(shown("pdf-ocr-warning"), false);
assert.equal(text("source-read-warning"), "1 source could not be indexed. "
  + "Other sources remain available. Correct the files: KíLín reads them "
  + "again before your next question.");
""")


class TestPdfOcrDiagnosticFrontend(unittest.TestCase):

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_runtime_warning_is_grouped_and_info_does_not_flag_sources(self):
        source = (_WEB / "app.js").read_text(encoding="utf-8")
        script = r"""
const assert = require("node:assert/strict");
const fields = {};
const byId = (id) => (fields[id] ||= {
  id, value: "auto", textContent: "", children: [], classes: new Set(),
  classList: { toggle(name, on) {
    fields[id].classes[on ? "add" : "delete"](name);
  } },
  replaceChildren(...children) { this.children = children; },
  append(item) { this.children.push(item); },
});
const document = { createElement: () => ({textContent: ""}) };
const ready = true, profile = {ocr_mode: "auto"};
let workspacePaths = new Set(), skippedSourceFormats = new Set();
const pdfOcrApplies = () => true;
const shownInWorkspace = () => true;
const fileTree = () => ({directories: new Map([["sources", {}]]), files: []});
const allFiles = () => ["sources/a.pdf", "sources/b.pdf"];
const expandedFolders = new Set(), collapsedWorkspaceFolders = new Set();
const EDITABLE_FOLDERS = [];
const showFolderCount = () => {};
let sourceReasons = {};
const branch = (...args) => {
  sourceReasons = args[6];
  return {classList: {add() {}}, addEventListener() {},
    querySelectorAll: () => [], querySelector: () => ({append() {}})};
};
const markActiveConversationFile = () => {};
let pdfOcrStatus = { available: false, selected_pdf_count: 2,
  recognized_documents: 0, recognized_pages: 0, diagnostics: [],
  page_diagnostics: [], missing_cache_count: 0,
  environment_diagnostics: [{message: "No module named 'pypdfium2'",
    severity: "error", page_count: 3, sources: [
      {path: "a.pdf", pages: [1, 2]}, {path: "b.pdf", pages: [3]}
    ]}] };
"""
        for name in ("missingTextWarning", "showPdfOcrFields",
                     "renderWorkspace"):
            script += extract_function(source, name)
        script += r"""
showPdfOcrFields();
renderWorkspace([]);
let warning = byId("pdf-ocr-warning");
const details = byId("pdf-ocr-diagnostics");
assert.match(warning.textContent, /3 affected pages in 2 PDFs/);
assert.match(warning.textContent, /runtime failed during indexing/);
assert.doesNotMatch(warning.textContent, /need attention/);
assert.ok(!warning.classes.has("hidden"));
assert.ok(!byId("pdf-ocr-open-details").classes.has("hidden"));
assert.equal(sourceReasons["sources/a.pdf"], "OCR incomplete · runtime error");
assert.equal(sourceReasons["sources/b.pdf"], "OCR incomplete · runtime error");
assert.equal(details.children.filter(item =>
  item.textContent.includes("No module named")).length, 1);
assert.match(details.children[1].textContent, /a.pdf · Pages 1, 2/);
assert.match(details.children[2].textContent, /b.pdf · Pages 3/);
pdfOcrStatus.available = true;
pdfOcrStatus.environment_diagnostics = [];
pdfOcrStatus.page_diagnostics = [
  {path: "a.pdf", page: 1, message: "OCR recognized no text.",
   severity: "info"}
];
showPdfOcrFields();
renderWorkspace([]);
assert.ok(warning.classes.has("hidden"));
assert.ok(byId("pdf-ocr-open-details").classes.has("hidden"));
assert.equal(sourceReasons["sources/a.pdf"], undefined);
assert.match(details.children[0].textContent, /Info:/);
assert.match(byId("pdf-ocr-summary").textContent, /inspect them/);
pdfOcrStatus.page_diagnostics.push({path: "b.pdf", page: 2,
  message: "Invalid page dimensions", severity: "error"});
showPdfOcrFields();
renderWorkspace([]);
assert.ok(!warning.classes.has("hidden"));
assert.match(warning.textContent, /1 page needs attention in 1 PDF/);
assert.equal(sourceReasons["sources/a.pdf"], undefined);
assert.match(sourceReasons["sources/b.pdf"], /1 page needs attention/);
assert.match(details.children[0].textContent, /Page 2: Error:/);
console.log("OCR diagnostic rendering passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OCR diagnostic rendering passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
