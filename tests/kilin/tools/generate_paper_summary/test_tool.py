"""Test the packaged paper-summary tool without language models.

Check its registration, settings and packaged defaults, and that it stops
without a template or a paper.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import fields
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin.project_type import project_type
from kilin.tools import registered_tools
from kilin.tools._contract import ToolRequest
from kilin.tools._registry import TOOL_GENERATE_PAPER_SUMMARY
from kilin.tools._shared.references import ReferenceLayout
from kilin.tools.generate_paper_summary import (
    REFERENCE_LAYOUT,
    SHIPPED_TEMPLATES_DIR,
    SummarySettings,
    parse_settings,
    run,
    workspace_resources,
    _configuration as config,
)
from tests.kilin.tools._shared._support import tool_context
from tests.kilin.tools.generate_paper_summary._support import (
    TemplateFolderFixture,
)


class TestGeneratePaperSummary(TemplateFolderFixture):
    """Verify one independently configured tool package."""

    def test_tool_registry_points_to_package(self) -> None:
        """Resolve parser, runner and resource declarations by identity.

        """

        tool = registered_tools()[TOOL_GENERATE_PAPER_SUMMARY]
        self.assertIs(tool.parse_settings, parse_settings)
        self.assertIs(tool.run, run)
        self.assertIs(tool.workspace_resources, workspace_resources)

    def test_packaged_settings_defaults(self) -> None:
        """Preserve every existing default value after migration.

        """

        defaults = SummarySettings()
        self.assertEqual(defaults, parse_settings({}, "example"))
        self.assertEqual(
            defaults,
            SummarySettings(
                template="research_briefing",
                part_tokens=6000,
                repair_attempts=1,
                max_model_calls=20,
                confirmation="when_large",
                large_batches=3,
            ),
        )

    def test_project_type_overrides_tool_defaults(self) -> None:
        """Allow project settings to replace a subset of tool defaults.

        """

        changes = {
            "template": "technical_summary",
            "part_tokens": 8000,
            "repair_attempts": 2,
            "confirmation": "always",
        }
        settings = parse_settings(changes, "literature.custom")
        self.assertEqual(settings.template, "technical_summary")
        self.assertEqual(settings.part_tokens, 8000)
        self.assertEqual(settings.repair_attempts, 2)
        self.assertEqual(settings.confirmation, "always")
        self.assertFalse(hasattr(settings, "note_tokens"))

        names = [
            intent.tool.settings.template
            for intent in project_type("literature").intents.values()
            if intent.tool is not None
            and intent.tool.name == TOOL_GENERATE_PAPER_SUMMARY
        ]
        self.assertEqual(
            set(names),
            {
                "research_briefing",
                "popular_science_summary",
                "technical_summary",
                "experimental_protocol",
                "choose",
            },
        )

    def test_bad_project_settings(self) -> None:
        """Reject traversal, invalid values, policies and unknown keys.

        """

        for changes in (
            {"template": "../foo"},
            {"template": "a/b"},
            {"template": ""},
            {"note_tokens": True},
            {"part_tokens": 100},
            {"repair_attempts": -1},
            {"confirmation": "sometimes"},
            {"unknown": "value"},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    parse_settings(changes, "example")

    def test_complete_packaged_defaults_have_documentation(self) -> None:
        """Require a documentation entry for each configured tool key.

        """

        folder = SHIPPED_TEMPLATES_DIR.parent
        data = json.loads(
            (folder / "defaults.json").read_text(encoding="utf-8")
        )
        readme = (folder / "README.md").read_text(encoding="utf-8")
        for name, group in data.items():
            with self.subTest(section=name):
                self.assertIn(f"`{name}`", readme)
            for key in group:
                with self.subTest(key=f"{name}.{key}"):
                    self.assertIn(f"`{key}`", readme)
        self.assertEqual(
            {field.name for field in fields(SummarySettings)},
            {
                "template", "part_tokens",
                "repair_attempts", "max_model_calls",
                "confirmation", "large_batches", "target_roles",
                "evidence_roles", "related_evidence",
            },
        )

    def test_existing_numeric_and_language_defaults(self) -> None:
        """Protect the original algorithmic and estimate parameters.

        """

        self.assertEqual(config.BEGINNING_PASSAGES, 3)
        self.assertEqual(config.BEGINNING_CHARACTERS, 1500)
        self.assertEqual(config.REFERENCE_CHARACTERS, 40000)
        self.assertEqual(config.NUMBERED_ENTRIES_MIN, 5)
        self.assertEqual(config.DEFAULT_REFERENCE_ITEMS, (1, 3))
        self.assertEqual(config.EARLIER_SECTION_WORDS, 30)
        self.assertEqual(config.HEADLINE_TOKENS, 128)
        self.assertEqual(config.REFERENCES_TOKENS, 128)
        self.assertEqual(config.LIMIT_TOLERANCE, 0.1)
        self.assertEqual(config.MIN_TOTAL_WORDS, 50)
        self.assertEqual(config.PROMPT_TOKENS_PER_SECOND, 700.0)
        self.assertEqual(config.REPLY_TOKENS_PER_SECOND, 25.0)
        self.assertEqual(config.REPLY_SHARE, 0.6)
        self.assertIn("consortium", config.ORGANISATION_WORDS)

    def test_reference_layout_comes_from_tool_defaults(self) -> None:
        """Pass this tool's thresholds to the shared extractor.

        """

        self.assertEqual(
            REFERENCE_LAYOUT,
            ReferenceLayout(
                max_characters=config.REFERENCE_CHARACTERS,
                numbered_entries_min=config.NUMBERED_ENTRIES_MIN,
                running_line_repeats=config.RUNNING_LINE_REPEATS,
                running_line_words=config.RUNNING_LINE_WORDS,
                entry_min_words=config.ENTRY_MIN_WORDS,
            ),
        )
        self.assertIn("paper", config.COMMON_WORDS)

    def test_run_missing_template_stops_before_models(self) -> None:
        """Return a helpful error without selecting papers or models.

        """

        done = Mock()
        trace = SimpleNamespace(emit=Mock())
        context = tool_context(
            project_root=self.root, done=done, trace=trace,
        )
        request = ToolRequest("Make a paper summary", "Make a paper summary")
        with patch(
            "kilin.tools.generate_paper_summary.tool._choose_paper"
        ) as choose_paper:
            result = run(SummarySettings(), request, context)
        choose_paper.assert_not_called()
        done.assert_called_once()
        self.assertEqual(result.evidence, ())
        self.assertIn("Unknown report template", result.answer)
        trace.emit.assert_not_called()

    def test_run_when_paper_is_not_found(self) -> None:
        """Read selected project template but stop if paper unavailable.

        """

        source = SHIPPED_TEMPLATES_DIR / "research_briefing.md"
        (self.folder / source.name).write_bytes(source.read_bytes())
        done = Mock()
        context = tool_context(
            project_root=self.root, done=done, progress=Mock(),
            trace=SimpleNamespace(emit=Mock()),
        )
        request = ToolRequest("Summarize that paper", "Summarize that paper")
        with patch(
            "kilin.tools.generate_paper_summary.tool._choose_paper",
            return_value="No matching paper",
        ) as choose_paper:
            result = run(SummarySettings(), request, context)
        choose_paper.assert_called_once()
        self.assertEqual(result.answer, "No matching paper")
        self.assertEqual(result.evidence, ())
        done.assert_called_once()


if __name__ == "__main__":
    unittest.main()
