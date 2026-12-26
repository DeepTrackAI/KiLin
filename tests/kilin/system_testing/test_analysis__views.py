"""Render the views of comparisons that come from recorded workspaces."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from html import unescape
from importlib.util import find_spec
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing import analysis
from tests.kilin.system_testing import _replay_support as replay_tests
from tests.kilin.system_testing import _analysis_support as support

VIEWS = (analysis.overview, analysis.question_explorer,
         analysis.operation_explorer, analysis.event_inventory_html,
         analysis.analysis_markdown)


def _text(html):
    """Text of a view, without its styles and tags."""
    html = re.sub(r"<style>.*?</style>", "", html, flags=re.DOTALL)
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", html)))


class TestViews(unittest.TestCase):
    """What a view says is what the comparison measured."""

    def setUp(self):
        fixture = replay_tests.ReplayFixture()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        self.experiment = fixture.experiment

    def _evidence(self, *answers):
        self.fixture._replay_with_evidence(*answers)
        return self.experiment.compare().data

    def test_reports_of_the_tests_have_every_part_of_a_real_one(self):
        data = self._evidence()
        made = support.report()
        self.assertEqual(made.keys(), data.keys())
        for key in ("original", "alignment", "summary", "final_state",
                    "embedding_evaluation"):
            with self.subTest(part=key):
                self.assertEqual(made[key].keys(), data[key].keys())
        for row in data["operations"]:
            special = {"question", "source_requests", "settings_provenance"}
            self.assertEqual(support.operation(1).keys(),
                             row.keys() - special)
            for stage in row["stages"]:
                self.assertEqual(support.stage("ask", 1, 1).keys(),
                                 stage.keys())
                self.assertEqual(stage.keys() - {"component", "event_type"},
                                 {"original", "replayed"})
        asked = next(row for row in data["operations"] if "question" in row)
        question = support.question(evidence=support.evidence())
        self.assertEqual(question.keys(), asked["question"].keys())
        for key in ("answer", "evidence", "remembered", "tool_comparison"):
            with self.subTest(part=key):
                self.assertEqual(question[key].keys(),
                                 asked["question"][key].keys())

    def test_overview_shows_measurements_and_recorded_state(self):
        data = self._evidence("Evidence [1]", "Other evidence [1]")
        before = json.dumps(data)
        text = _text(analysis.overview(data))
        count = data["alignment"]["matched_operations"]
        for expected in (
            "Alignment complete", f"Matched operations {count} "
            f"Original / replay: {count} / {count}",
            "Matched questions 1 0 exact saved answers",
            f'Token F1 {data["summary"]["token_f1"]["mean"]:.4f} '
            "1/1 available",
            "Embedding cosine n/a 0/1 available",
            "Evidence Jaccard 1.0000 1/1 available",
            "Q1 · What is the evidence? No No",
            "Paired measured total:", "Recorded plugin identities",
            "No differences reported for the matched operations.",
            "First observed divergence (not causal)",
        ):
            with self.subTest(text=expected):
                self.assertIn(expected, text)
        self.assertEqual(json.dumps(data), before)
        bars = re.findall(r"width:([0-9.]+)%", analysis.overview(data))
        # One bar for the answer, two for each command that took time.
        self.assertGreater(len(bars), count)
        self.assertEqual(max(float(width) for width in bars), 100.0)

    def test_answers_are_shown_with_their_difference_and_passages(self):
        data = self._evidence("Evidence [1]", "Other evidence [1]")
        html = analysis.question_explorer(data)
        text = _text(html)
        for expected in ("Q1 · What is the evidence? · F1", "different",
                         "-Evidence [1]", "+Other evidence [1]",
                         "Showing 1 of 1 matched questions.",
                         "retrieval.semantic.ranked", "source.txt"):
            with self.subTest(text=expected):
                self.assertIn(expected, text)
        self.assertIn('class="ks-diff-remove"', html)
        self.assertIn('class="ks-diff-add"', html)
        self.assertIn("Showing 1 of 1", _text(analysis.question_explorer(
            data, differences_only=True)))
        self.assertIn("<details open>", analysis.question_explorer(
            data, question=1))
        for number in (0, 2, True, "1"):
            with self.subTest(number=number), self.assertRaisesRegex(
                    ValueError, "one-based matched question index"):
                analysis.question_explorer(data, question=number)

    def test_equal_answers_are_no_difference(self):
        data = self._evidence()
        html = _text(analysis.question_explorer(data, differences_only=True))
        self.assertIn("Showing 0 of 1 matched questions.", html)
        html = _text(analysis.question_explorer(data))
        self.assertIn("Saved answer strings are identical.", html)
        self.assertIn("exact", html)

    def test_every_operation_and_event_is_listed(self):
        data = self._evidence()
        text = _text(analysis.operation_explorer(data))
        for row in data["operations"]:
            self.assertIn(f'{row["kind"]} · original '
                          f'#{row["original_sequence"]} → replay '
                          f'#{row["replayed_sequence"]}', text)
        text = _text(analysis.event_inventory_html(data))
        self.assertIn("Every recorded event-type count agrees.", text)
        for name, count in data["original"]["event_counts"].items():
            self.assertIn(f"{name} {count} {count}", text)

    def test_missing_replay_is_said_by_every_view(self):
        self.fixture.fixture._ask("Only here")
        self.fixture.engine.close()
        data = self.experiment.compare().data
        reason = data["alignment"]["reason"]
        views = {view.__name__: _text(view(data)) for view in VIEWS}
        for name in ("overview", "question_explorer"):
            with self.subTest(view=name):
                self.assertIn(reason, views[name])
        self.assertIn("No aligned committed question pairs.",
                      views["overview"])
        self.assertIn("No paired operations.", views["overview"])
        self.assertIn("Original — independently saved questions",
                      views["question_explorer"])
        self.assertIn("Only here · validated", views["question_explorer"])
        self.assertIn("No aligned operations.", views["operation_explorer"])
        self.assertIn("No aligned committed question pairs.",
                      views["analysis_markdown"])
        self.assertIn("does not exist.", views["analysis_markdown"])
        self.assertIn("Event type", views["event_inventory_html"])

    def test_later_inspection_is_not_shown_as_a_failure(self):
        self._evidence()
        self.fixture.engine.resume_project(str(self.experiment.workspace))
        self.fixture.engine.close()
        data = self.experiment.compare().data
        message = data["inspection"]["message"]
        text = _text(analysis.overview(data))
        self.assertIn("diverged (inspection only)", text)
        self.assertIn(message, text)
        self.assertIn("Original Unmatched", text)
        self.assertIn(message, _text(analysis.analysis_markdown(data)))
        self.assertIn("a · diverged (inspection only)", _text(
            analysis.batch_overview({"a": data})))

    def test_changed_settings_events_and_state_are_listed(self):
        self.fixture.fixture._ask("First")
        self.fixture.engine.close()
        self.fixture.engine.open_project(
            [str(self.fixture.fixture.root / "source.txt")], "writing",
            str(self.fixture.target))
        self.fixture.fixture._ask("First")
        self.fixture.engine.rename_conversation(
            self.fixture.engine.active_conversation.conversation_id, "Renamed")
        self.fixture.engine.close()
        data = self.experiment.compare().data
        self.assertEqual(data["alignment"]["status"], "diverged")
        differences = analysis.event_inventory(data)["differences"]
        self.assertTrue(differences)
        text = _text(analysis.event_inventory_html(data))
        markdown = analysis.analysis_markdown(data)
        for row in differences:
            line = (row["event_type"], row["original"], row["replayed"],
                    row["delta"])
            self.assertIn(" ".join(map(str, line)), text)
            self.assertIn(analysis._md_table((), [line])[-2], markdown)
        self.assertIn("**Alignment:** diverged", markdown)

    def test_saved_reports_and_their_errors_are_shown_together(self):
        data = self._evidence()
        text = _text(analysis.batch_overview(
            {"010_first": data}, {"020_second": "Unreadable"}))
        self.assertIn("Saved reports only; no current execution verified.",
                      text)
        self.assertIn("010_first · complete", text)
        self.assertIn("Report discovery errors Experiment Error 020_second "
                      "Unreadable", text)
        self.assertIn("No current comparison measurements available.", _text(
            analysis.batch_overview({}, runs=[])))


class TestAnswers(unittest.TestCase):
    """A saved answer is shown, but nothing in it can act."""

    def test_differences_that_no_line_shows_are_named(self):
        self.assertIn("identical", analysis._diff("a\n", "a\n"))
        self.assertIn("Both texts are required", analysis._diff("a", None))
        html = analysis._diff("same\nold <b>\n", "same\nnew\n")
        self.assertIn('<span class="ks-diff-remove">-old &lt;b&gt;\n</span>',
                      html)
        self.assertIn('<span class="ks-diff-add">+new\n</span>', html)
        self.assertIn(" same\n", html)

    def test_text_is_shown_as_it_is_without_a_markdown_reader(self):
        with patch.dict("sys.modules", {"mistune": None}):
            html = analysis._answer_html("**Bold** <script>")
        self.assertEqual(html, '<div class="ks-text">**Bold** '
                         "&lt;script&gt;</div>")
        self.assertIn("Unavailable", analysis._answer_html(None))

    @unittest.skipUnless(find_spec("mistune"), "mistune is optional")
    def test_links_images_and_html_of_an_answer_are_inert(self):
        html = analysis._answer_html(
            "**Bold** [label](https://example.org/a?b=1&c=2) "
            "![plot](https://example.org/plot.png) <script>x</script>\n\n"
            "| a | b |\n| --- | --- |\n| 1 | ~~2~~ |\n")
        self.assertIn("<strong>Bold</strong>", html)
        self.assertIn(
            "label <code>https://example.org/a?b=1&amp;c=2</code>", html)
        self.assertIn("[Image: plot — https://example.org/plot.png]", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("<del>2</del>", html)
        for tag in ("<a ", "<img", "<script"):
            self.assertNotIn(tag, html)


class TestSavedAnalysis(unittest.TestCase):
    """The visual summary stands beside the report that it describes."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.path = self.root / "010_first_comparison.json"
        self.path.write_text(json.dumps(support.report()), encoding="utf-8")
        self.target = self.root / "010_first_analysis.md"

    def test_summary_is_replaced_only_on_request(self):
        expected = analysis.analysis_markdown(support.report(), "010_first")
        self.assertEqual(analysis.save_analysis(self.path), self.target)
        self.assertEqual(self.target.read_text(encoding="utf-8"), expected)
        self.target.write_text("My notes", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            analysis.save_analysis(self.path)
        self.assertEqual(self.target.read_text(encoding="utf-8"), "My notes")
        analysis.save_analysis(self.path, overwrite=True)
        self.assertEqual(self.target.read_text(encoding="utf-8"), expected)
        self.assertEqual(sorted(self.root.iterdir()),
                         [self.target, self.path])

    def test_other_names_and_destinations_are_refused(self):
        other = self.root / "report.json"
        other.write_bytes(self.path.read_bytes())
        with self.assertRaisesRegex(ValueError, "_comparison.json"):
            analysis.save_analysis(other)
        self.target.mkdir()
        for overwrite in (False, True):
            with self.subTest(overwrite=overwrite), self.assertRaisesRegex(
                    ValueError, "Nonregular analysis destination"):
                analysis.save_analysis(self.path, overwrite=overwrite)
        self.assertEqual(list(self.target.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
