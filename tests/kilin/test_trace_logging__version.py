"""Verify that trace provenance identifies the executing application."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from importlib.metadata import PackageNotFoundError
import unittest
from unittest.mock import patch

import kilin
from kilin.trace_logging import _package_versions


class TestTraceVersion(unittest.TestCase):
    """Keep runtime provenance independent of stale install metadata."""

    def test_executing_version_is_authoritative(self):
        """Never consult installed distribution metadata for KíLín."""

        def installed(name):
            if name == "kilin":
                self.fail("Consulted stale KíLín distribution metadata")
            if name == "numpy":
                return "2.0.0"
            raise PackageNotFoundError(name)

        with patch.object(kilin, "__version__", "0.1.0b2"), patch(
            "kilin.trace_logging.version", side_effect=installed,
        ):
            versions = _package_versions()
        self.assertEqual(versions["kilin"], "0.1.0b2")
        self.assertEqual(versions["numpy"], "2.0.0")
        self.assertIsNone(versions["mlx-lm"])

    def test_actual_runtime_version(self):
        """Record the same application release that the public API exposes."""

        self.assertEqual(_package_versions()["kilin"], kilin.__version__)
