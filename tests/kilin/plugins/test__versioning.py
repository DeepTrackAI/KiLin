"""Exercise strict plugin implementation versions and API declarations."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
import unittest

from kilin.plugins._versioning import _is_semver, _require_semver
from kilin.tools import Tool, PLUGIN_API_VERSION
from kilin.tools._registry import _validate_descriptor


class TestPluginVersioning(unittest.TestCase):
    """Enforce independent, explicitly declared plugin versions."""

    def test_semver_accepts_valid_versions(self):
        """Keep valid prerelease and build identifiers without coercion."""

        for value in (
            "0.1.0", "0.0.0", "10.20.30", "1.2.3-0", "1.2.3-00a",
            "1.2.3-alpha.1", "1.2.3-beta.2+build.005", "1.2.3+00",
            "1.2.3--", "1.2.3-rc.0.1",
        ):
            with self.subTest(value=value):
                self.assertTrue(_is_semver(value))
                self.assertEqual(_require_semver(value, "test"), value)

    def test_semver_rejects_malformed_versions(self):
        """Reject malformed identifiers, nonstrings and PEP 440 syntax."""

        for value in (
            None, True, 1, 1.0, [], {}, "", "1.2", "v1.2.3", "dev",
            "01.2.3", "1.02.3", "1.2.03", "1.2.3-01", "1.2.3-",
            "1.2.3+", "1.2.3-alpha..1", "1.2.3+build.", "1.2.3\n",
            " 1.2.3", "1.2.3 ", "1.2.3-\u03b1", "1.\u0662.3", "0.1.0b2",
            "1.2.3-a_b", "1.2.3+one+two",
        ):
            with self.subTest(value=value):
                self.assertFalse(_is_semver(value))
                with self.assertRaisesRegex(ValueError, "Semantic Version"):
                    _require_semver(value, "test")

    def test_tool_requires_both_declarations(self):
        """Do not let the descriptor infer missing compatibility data."""

        values = dict(
            name="sample", summary="Sample tool.",
            parse_settings=lambda data, where: data,
            run=lambda settings, request, context: None,
            version="0.1.0", api_version=1,
        )
        for field in ("version", "api_version"):
            with self.subTest(field=field):
                incomplete = dict(values)
                del incomplete[field]
                with self.assertRaisesRegex(TypeError, field):
                    Tool(**incomplete)
        _validate_descriptor("sample", Tool(**values))

    def test_registry_rejects_invalid_version_and_api(self):
        """Reject invalid declarations before publishing a tool registry."""

        tool = Tool(
            name="sample", summary="Sample tool.",
            parse_settings=lambda data, where: data,
            run=lambda settings, request, context: None,
            version="0.1.0", api_version=1,
        )
        for value in ("dev", "0.1.0b2", "1.2.3-01", None, True):
            with self.subTest(version=value):
                with self.assertRaisesRegex(ValueError, "version"):
                    _validate_descriptor(
                        "sample", replace(tool, version=value),
                    )
        for value in (None, True, 1.0, "1", 0, PLUGIN_API_VERSION + 1):
            with self.subTest(api_version=value):
                with self.assertRaisesRegex(ValueError, "plugin API"):
                    _validate_descriptor(
                        "sample", replace(tool, api_version=value),
                    )
