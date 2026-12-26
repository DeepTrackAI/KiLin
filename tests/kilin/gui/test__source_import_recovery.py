"""Exercise failed source previews and recovery at the GUI boundary."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.gui.engine import ChatEngine
from tests.kilin.gui._engine_support import FakeSession
from tests.kilin.gui._frontend_support import extract_function, run_node


class TestSourceImportRecovery(unittest.TestCase):
    """Preserve usable selections and discard inaccessible originals."""

    def test_engine_preview_can_recover_from_missing_file(self):
        """A failed preview does not poison subsequent valid requests."""
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            valid = root / "valid.txt"
            valid.write_text("Useful evidence.")
            missing = root / "missing.txt"
            events = []
            engine = ChatEngine(root, events.append)
            try:
                engine.preview([str(missing)], [".txt"], 1000)
                self.assertEqual(events[-1]["event"], "error")
                self.assertTrue(events[-1]["source_preview_failed"])
                engine.preview([str(missing), str(valid)], [".txt"], 1000)
                event = events[-1]
                self.assertEqual(event["event"], "preview")
                self.assertEqual(event["failed_sources"][0]["index"], 0)
                self.assertEqual(event["roots"][0]["path"], str(valid))
                engine.preview([str(valid)], [".txt"], 1000)
                self.assertEqual(events[-1]["event"], "preview")
                self.assertNotIn("failed_sources", events[-1])
            finally:
                engine.close()

    def test_existing_project_accepts_valid_selection_after_failure(self):
        """Use the real import command with isolated model sessions."""
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            original = root / "original.txt"
            original.write_text("Original source.")
            valid = root / "later.txt"
            valid.write_text("Later evidence.")
            missing = root / "missing.txt"
            events = []
            engine = ChatEngine(root, events.append)
            with patch("kilin.gui.engine.RAGSession", FakeSession):
                try:
                    engine.open_project([str(original)], "writing",
                                        str(root / "project"))
                    self.assertEqual(events[-1]["event"], "opened")
                    session = engine.session
                    engine.add_project_sources([str(missing)])
                    self.assertEqual(events[-1]["event"], "error")
                    engine.check_sources([str(missing), str(valid)])
                    plan = events[-1]
                    self.assertEqual(plan["event"], "sources_checked")
                    self.assertEqual(plan["sources"], [str(valid)])
                    engine.add_project_sources(plan["sources"])
                    self.assertEqual(events[-1]["event"], "opened")
                    self.assertIs(engine.session, session)
                    self.assertEqual({chunk.path.name for chunk in
                                      session.chunks}, {
                        "original.txt", "later.txt",
                    })
                    new = root / "next.txt"
                    new.write_text("More evidence.")
                    with (
                        patch.object(engine, "_refresh_sources",
                                     side_effect=RuntimeError("index failed")),
                        patch.object(engine, "_reopen_project_conversation",
                                     side_effect=RuntimeError("open failed")),
                    ):
                        engine.add_project_sources([str(new)])
                    self.assertTrue(session.closed)
                    self.assertIsNone(engine.session)
                    self.assertEqual(events[-2]["event"], "backend_failed")
                    self.assertEqual(events[-1]["event"], "error")
                finally:
                    engine.close()

    @unittest.skipUnless(shutil.which("node"), "Node.js is not available")
    def test_frontend_preserves_previous_checks_after_failure(self):
        """Run the production recovery functions in a small Node harness."""
        app = (Path(__file__).resolve().parents[3] / "kilin" / "gui"
               / "web" / "app.js")
        source = app.read_text(encoding="utf-8")
        script = "\n".join(extract_function(source, name) for name in (
            "forgetPreview", "discardFailedPreview", "receiveSourcePreview",
        ))
        script += r"""
const assert = require('node:assert/strict');
const selectedSources = ['good', 'missing'];
const previewRoots = new Map([['good', ['a', 'b']]]);
const previewSkipped = new Map();
const checkedFiles = new Map([['good', new Set(['b'])]]);
let warning = '';
let busy = true;
const renderPreview = () => {};
const setBusy = (value) => { busy = value; };
const showError = (message) => { warning = message; };
const clearError = () => { warning = ''; };
const isOversizedSkippedFile = () => false;
receiveSourcePreview({roots: [{path: 'good', files: ['a', 'b']}],
    failed_sources: [{index: 1, path: 'missing', message: 'denied'}]});
assert.deepEqual(selectedSources, ['good']);
assert.deepEqual([...checkedFiles.get('good')], ['b']);
assert.match(warning, /denied/);
assert.equal(busy, false);
selectedSources.push('missing', 'valid');
discardFailedPreview([{index: 1}], true);
assert.deepEqual(selectedSources, ['good']);
selectedSources.push('valid');
receiveSourcePreview({roots: [{path: 'good', files: ['a', 'b']},
    {path: 'valid', files: ['new']}]});
assert.deepEqual(selectedSources, ['good', 'valid']);
assert.deepEqual([...checkedFiles.get('good')], ['b']);
assert.deepEqual([...checkedFiles.get('valid')], ['new']);
assert.equal(warning, '');
"""
        result = run_node(script)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
