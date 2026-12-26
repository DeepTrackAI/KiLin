"""Test the links that the reference check gives for missing references.

Check links from the text of a reference, and that nothing is looked up
online before the user agrees.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

from kilin.tools.reference_check._resolution import offline_link
from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.reference_check._support import (
    PAPER,
    ReferenceCheckFixture,
)


class TestLinks(ReferenceCheckFixture):

    def test_titleless_missing_reference_links_in_report(self) -> None:
        original = (
            "Sporns, O. The human connectome: a structural description. "
            "PLoS\nComput. Biol. 1, e42 (2005)."
        )
        replacement = (
            "Smith J, Jones A, Brown B. Phys. Rev. Lett. "
            "1998;80(2):1234-1237."
        )
        self.chunks[0] = chunk(
            "p1", PAPER.replace(original, replacement), path="paper.md"
        )
        with patch(
            "kilin.tools.reference_check._resolution._json_request"
        ) as request:
            result, context = self._run(
                (Path("paper.md"), "named", False),
                question="Get web links for missing references of paper.md",
                interactive=False, verify=False, max_listed=20,
            )
        request.assert_not_called()
        context.ask_model.assert_not_called()
        self.assertEqual(result.summary["links"]["1"]["kind"], "search")
        url = result.summary["links"]["1"]["url"]
        self.assertIn("Smith%20Phys.%20Rev.%20Lett", url)
        self.assertIn("1998%2080%201234", url)
        report = (self.root / result.summary["report"]).read_text(
            encoding="utf-8"
        )
        self.assertEqual(report.count(url), 2)
        self.assertIn(url, result.answer)

    def test_short_journal_citation_still_receives_links(self) -> None:
        original = (
            "Sporns, O. The human connectome: a structural description. "
            "PLoS\nComput. Biol. 1, e42 (2005)."
        )
        self.chunks[0] = chunk(
            "p1", PAPER.replace(
                original, "Smith J. Phys Rev Lett 1998;80:1234."
            ), path="paper.md",
        )
        with patch(
            "kilin.tools.reference_check._resolution._json_request"
        ) as request:
            result, context = self._run(
                (Path("paper.md"), "named", False),
                question="Get links for missing references in paper.md",
                interactive=False, verify=False, max_listed=20,
            )
        request.assert_not_called()
        context.ask_model.assert_not_called()
        self.assertEqual(result.summary["unreadable"], 1)
        url = result.summary["links"]["1"]["url"]
        self.assertIn("Smith%20Phys%20Rev%20Lett%201998%2080%201234", url)
        report = (self.root / result.summary["report"]).read_text(
            encoding="utf-8"
        )
        self.assertEqual(report.count(url), 2)
        self.assertIn(url, result.answer)

    def test_very_compact_numbered_citation_is_not_discarded(self) -> None:
        original = (
            "Sporns, O. The human connectome: a structural description. "
            "PLoS\nComput. Biol. 1, e42 (2005)."
        )
        self.chunks[0] = chunk(
            "p1", PAPER.replace(original, "Nature 2020;12:22."),
            path="paper.md",
        )
        result, context = self._run(
            (Path("paper.md"), "named", False), verify=False,
            max_listed=20,
        )
        self.assertEqual(result.summary["references"], 5)
        self.assertEqual(result.summary["unreadable"], 1)
        url = result.summary["links"]["1"]["url"]
        self.assertIn("Nature%202020%2012%2022", url)
        self.assertIn(url, result.answer)
        context.ask_model.assert_not_called()
        report = (self.root / result.summary["report"]).read_text(
            encoding="utf-8"
        )
        self.assertEqual(report.count(url), 2)

    def test_missing_links_are_in_chat_and_report_without_network(
        self,
    ) -> None:
        with patch(
            "kilin.tools.reference_check._resolution._json_request"
        ) as network:
            result, context = self._run(
                (Path("paper.md"), "named", False), verify=False,
                max_listed=5,
            )
        network.assert_not_called()
        context.confirm.assert_not_called()
        self.assertEqual(len(result.summary["links"]), 3)
        self.assertIn("[Search Google Scholar](https://", result.answer)
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertEqual(report.count("**Link:** [Search Google Scholar]"), 3)
        self.assertIn("## Missing from the project", report)

    def test_link_request_does_not_invoke_claim_verification(self) -> None:
        question = "get web links for the missing references in paper.md"
        with patch(
            "kilin.tools.reference_check.tool.resolve_links",
        ) as resolver:
            resolver.side_effect = lambda entries, permission: {
                number: offline_link(number, entry)
                for number, entry in entries.items()
            }
            result, context = self._run(
                (Path("paper.md"), "named", False), question=question,
                choice="continue", max_listed=5,
            )
        context.confirm.assert_called_once()
        plan = context.confirm.call_args.args[0]
        self.assertEqual(plan.operation, "network")
        self.assertIn("Crossref", plan.summary)
        self.assertEqual(len(resolver.call_args.args[0]), 3)
        context.ask_model.assert_not_called()
        self.assertEqual(result.summary["claims_checked"], 0)
        self.assertIn("Online lookup approved", result.answer)

    def test_denied_and_unavailable_approval_stay_offline(self) -> None:
        question = "give me web links for missing references in paper.md"
        for choice, interactive in (
            ("cancel", True), ("continue", False), ("invalid", True)
        ):
            with self.subTest(choice=choice, interactive=interactive):
                with patch(
                    "kilin.tools.reference_check._resolution._json_request"
                ) as network:
                    result, context = self._run(
                        (Path("paper.md"), "named", False),
                        choice=choice, question=question,
                        interactive=interactive,
                    )
                network.assert_not_called()
                context.ask_model.assert_not_called()
                self.assertTrue(result.summary["links"])
                self.assertIn("Search Google Scholar", result.answer)
                self.assertIn("Online lookup", result.answer)

    def test_online_lookup_setting_still_asks_permission(self) -> None:
        with patch(
            "kilin.tools.reference_check._resolution._json_request"
        ) as network:
            result, context = self._run(
                (Path("paper.md"), "named", False), choice="cancel",
                online_lookup=True, verify=False,
            )
        network.assert_not_called()
        self.assertEqual(context.confirm.call_count, 1)
        self.assertIn("declined", result.summary["lookup_note"])


if __name__ == "__main__":
    unittest.main()
