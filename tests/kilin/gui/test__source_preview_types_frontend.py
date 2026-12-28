"""Exercise how the source preview follows the new project's file types.

Run the production ``projectFileTypes`` and ``skippedReason`` functions in
Node, and check that the preview and project creation use the same list, so
every file the user can tick is one creation accepts. Rendering is covered
only by the Qt/WebEngine smoke test and manual checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
import unittest

from tests.kilin.gui._frontend_support import (
    extract_function as _function,
    run_node,
)
from tests.kilin.gui._page_support import PageFixture

_ROOT = Path(__file__).resolve().parents[3]
_APP = _ROOT / "kilin/gui/web/app.js"


class TestFileTypesInThePage(PageFixture):

    def test_preview_offers_what_the_new_project_accepts(self) -> None:
        self.page(r"""
send("settings", { ...E.settings,
  profile: { ...E.settings.profile, extensions: [".md"] } });
at("extensions").value = ".log";
signals.pathsSelected(["/notes"]);
const [[sources, extensions]] = asked("previewSources");
assert.deepEqual(JSON.parse(sources), ["/notes"]);
assert.deepEqual(JSON.parse(extensions), [".md", ".log"]);
assert.deepEqual(collectSettings().extensions, [".md", ".log"]);
""")


class TestSourcePreviewTypesFrontend(unittest.TestCase):
    """Offer only files the new project accepts."""

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_types_and_reasons(self):
        """Merge the type's and the user's types; explain skipped files."""

        source = _APP.read_text(encoding="utf-8")
        functions = [
            _function(source, name)
            for name in (
                "fileTypes", "projectFileTypes", "isOversizedSkippedFile",
                "skippedReason",
            )
        ]
        script = r"""
const assert = require("node:assert/strict");
const field = { value: " .HTML, .md ,," };
const byId = (id) => {
  assert.equal(id, "extensions");
  return field;
};
const profile = { extensions: [".py", ".md"] };
const selectionReasonCodes = {
  FILE_TOO_LARGE: "file_too_large",
  FILE_TYPE_NOT_SELECTED: "file_type_not_selected",
};
"""
        script += "\n".join(functions)
        script += r"""
assert.deepEqual(projectFileTypes(), [".py", ".md", ".html"]);
assert.equal(
  skippedReason({ reason_code: "file_type_not_selected", reason: "x" }),
  "File type not included",
);
assert.equal(
  skippedReason({ reason_code: "file_too_large", reason: "x" }),
  "Above current limit · check to include",
);
assert.equal(
  skippedReason({ reason_code: "protected_file", reason: "protected" }),
  "protected",
);
console.log("preview types passed");
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("preview types passed", result.stdout)
