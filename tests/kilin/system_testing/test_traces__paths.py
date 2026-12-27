"""Find the traces of a recording without entering a linked folder."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing.traces import Recording, _trace_paths


class TestTracePaths(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def test_trace_discovery_prunes_junction_before_descent(self) -> None:
        linked = self.root / "logs/traces/linked"
        linked.mkdir(parents=True)
        (linked / "private.json").write_text("{}", encoding="utf-8")
        recording = Recording(self.root)
        with patch.object(Path, "is_junction", autospec=True,
                          side_effect=lambda path: path == linked):
            self.assertEqual(_trace_paths(recording), [])
        self.assertEqual(recording.issues[0].code, "trace.discovery")

    @unittest.skipUnless(os.name == "nt", "Windows junction fixture")
    def test_real_windows_junction_is_not_followed(self) -> None:
        outside = self.root / "outside"
        outside.mkdir()
        sentinel = outside / "private.json"
        sentinel.write_text("{}", encoding="utf-8")
        workspace = self.root / "workspace"
        linked = workspace / "logs/traces/linked"
        linked.parent.mkdir(parents=True)
        subprocess.run(["cmd", "/c", "mklink", "/J", str(linked),
                        str(outside)], check=True, capture_output=True)
        self.addCleanup(linked.rmdir)
        self.assertTrue(linked.is_junction())
        self.assertEqual(_trace_paths(Recording(workspace)), [])
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "{}")


if __name__ == "__main__":
    unittest.main()
