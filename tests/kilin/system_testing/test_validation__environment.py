"""Verify that recording validation identifies the inspecting runtime."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from importlib.metadata import PackageNotFoundError
from pathlib import Path
import platform
import sys
import unittest
from unittest.mock import call, patch

import kilin
from kilin.system_testing.traces import Recording, TraceEvent, ValidationIssue
from kilin.system_testing.validation import _environment_warnings


def _recording(*packages: dict) -> Recording:
    """Construct logger environments without creating a live project.

    Parameters
    ----------
    *packages: dict
        Package versions recorded by successive logger starts.

    Returns
    -------
    Recording
        Decoded trace-start events for environment inspection.

    """
    return Recording(Path("reference"), events=[
        TraceEvent(
            "logs/traces/project.json", "start",
            {"event_type": "trace.started", "sequence": sequence},
            {"environment": {
                "python": sys.version, "platform": platform.platform(),
                "packages": versions,
            }},
        )
        for sequence, versions in enumerate(packages, start=1)
    ])


class TestEnvironmentWarnings(unittest.TestCase):
    """Keep application and third-party version authorities distinct."""

    def test_stale_distribution_does_not_warn(self):
        """An executing checkout takes precedence over installed metadata."""
        recording = _recording({"kilin": "0.1.0b2", "numpy": "2.0.0"})
        with (
            patch.object(kilin, "__version__", "0.1.0b2"),
            patch("kilin.system_testing.validation.version",
                  side_effect={"kilin": "0.1.0b1",
                               "numpy": "2.0.0"}.__getitem__) as installed,
        ):
            warnings = _environment_warnings(recording)
        self.assertEqual(warnings, [])
        self.assertEqual(recording.issues, [])
        installed.assert_called_once_with("numpy")

    def test_historical_version_difference_remains(self):
        """Do not conceal a genuine difference to the inspecting runtime."""
        versions = {"kilin": "0.1.0b1"}
        recording = _recording(versions, versions)
        with (
            patch.object(kilin, "__version__", "0.1.0b2"),
            patch("kilin.system_testing.validation.version",
                  return_value="0.1.0b1") as installed,
        ):
            warnings = _environment_warnings(recording)
        self.assertEqual(warnings, [ValidationIssue(
            "environment.difference", "kilin: recorded 0.1.0b1; local 0.1.0b2",
        )])
        self.assertEqual(recording.issues, [])
        self.assertEqual(versions, {"kilin": "0.1.0b1"})
        installed.assert_not_called()

    def test_dependency_metadata_and_invalid_values(self):
        """Preserve dependency diagnostics, caching and input validation."""
        versions = {"numpy": "1.0.0", "mlx-lm": "1.0.0", "torch": None}
        recording = _recording(versions, versions, {"kilin": 1})
        with (
            patch("kilin.system_testing.validation.version", side_effect=[
                "2.0.0", PackageNotFoundError("mlx-lm"),
                PackageNotFoundError("torch"),
            ]) as installed,
        ):
            warnings = _environment_warnings(recording)
        self.assertEqual(warnings, [
            ValidationIssue("environment.difference",
                            "mlx-lm: recorded 1.0.0; local None"),
            ValidationIssue("environment.difference",
                            "numpy: recorded 1.0.0; local 2.0.0"),
        ])
        self.assertEqual(recording.issues, [ValidationIssue(
            "trace.environment", "Invalid package version.",
            "logs/traces/project.json", 3,
        )])
        self.assertEqual(installed.call_args_list, [
            call("numpy"), call("mlx-lm"), call("torch"),
        ])
