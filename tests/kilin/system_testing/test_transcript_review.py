"""Exercise the form for reviewers with a saved conversation.

The buttons and fields are simple stand-ins, so the tests run without
Jupyter. Where ``ipywidgets`` is installed, the same tests also use the real
ones.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import nullcontext
from dataclasses import replace
from importlib.util import find_spec
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kilin.system_testing import transcript_review, transcripts
from kilin.system_testing.suite import Suite
from kilin.system_testing.transcript_comments import (
    load_reviews, review_targets, save_review, update_comments,
)
from kilin.system_testing.transcript_review import TranscriptReview
from kilin.system_testing.transcripts import load_chats, ordered_turns
from tests.kilin.system_testing._transcript_support import (
    STEM, TranscriptRepository,
)


class _Widget:
    """Keep the values of a widget, and call what waits for a click."""

    def __init__(self, children=(), value="", **values):
        self.children, self.value = tuple(children), value
        self.disabled, self._waiting, self.titles = False, [], {}
        self.__dict__.update(values)
        if self.__dict__.get("options") and not value:
            self.value = self.options[0]

    def on_click(self, function):
        self._waiting.append(function)

    def click(self):
        for function in self._waiting:
            function(self)

    def set_title(self, number, title):
        self.titles[number] = title

    def __enter__(self):
        return self

    def __exit__(self, *_error):
        return False


class _Combobox(_Widget):
    """A field with proposals that starts empty."""

    def __init__(self, **values):
        super().__init__(**values)
        self.value = ""


WIDGETS = {
    "VBox": type("VBox", (_Widget,), {}), "Tab": type("Tab", (_Widget,), {}),
    "HTML": type("HTML", (_Widget,), {}), "Combobox": _Combobox,
    "Button": type("Button", (_Widget,), {}), "Layout": dict,
    "Checkbox": type("Checkbox", (_Widget,), {}),
    "Dropdown": type("Dropdown", (_Widget,), {}),
    "Output": type("Output", (_Widget,), {}),
    "Textarea": type("Textarea", (_Widget,), {})}


class TestReview(TranscriptRepository):

    def setUp(self):
        super().setUp()
        self.comments = self.root / "comments"
        self.enterContext(self._modules())

    def _modules(self):
        """Offer the stand-ins under the names of the real modules."""
        display = SimpleNamespace(Markdown=str, display=lambda page: None)
        return patch.dict(sys.modules, {
            "ipywidgets": SimpleNamespace(**WIDGETS),
            "IPython": SimpleNamespace(display=display),
            "IPython.display": display})

    def _open(self, user="anna"):
        review = TranscriptReview(Suite(self.root))
        review.username.value = user
        review.load.click()
        return review

    @staticmethod
    def _editor(review, kind=None):
        """Return the widgets of the second tab, or those of one kind."""
        widgets = review.body.children[1].children[1].children
        return [widget for widget in widgets if kind is None
                or type(widget).__name__ == kind]

    def _save(self, review):
        self._editor(review, "Button")[0].click()

    def test_comments_are_saved_and_erased(self):
        review = self._open()
        self.assertTrue(review.load.disabled)
        self.assertIn("Reviewing 900_demo as anna", review.status.value)
        fields = self._editor(review, "Textarea")
        self.assertEqual(len(fields), 5)
        fields[0].value, fields[1].value = "Overall", "First turn"
        self.assertEqual(load_reviews(self.comments, STEM), {})
        self._save(review)
        self.assertIn("Saved comments for anna", review.status.value)
        page = self.page.read_text(encoding="utf-8")
        self.assertIn("**anna:** Overall", page)
        self.assertIn("**anna:** First turn", page)
        fields = self._editor(review, "Textarea")
        self.assertEqual(fields[0].value, "Overall")
        for field in fields:
            field.value = ""
        self._save(review)
        self.assertEqual(load_reviews(self.comments, STEM), {})
        self.assertNotIn("**anna:**", self.page.read_text(encoding="utf-8"))
        review.body.children[0].click()
        self.assertFalse(review.load.disabled)
        self.assertEqual(review.body.children, ())

    def _comment(self):
        """Save comments on the experiment and on its first turn."""
        chats = load_chats(self.original)
        targets = review_targets(ordered_turns(chats))
        key = list(targets)[1]
        saved = update_comments({}, targets, {
            "experiment": "Overall", key: "First answer"})
        save_review(self.comments, STEM, "anna", saved, expected={})
        return chats, key, saved

    def test_only_confirmed_comments_become_current(self):
        chats, key, saved = self._comment()
        changed = [replace(chat, turns=tuple(
            dict(turn, answer="Changed answer")
            if turn["question"] == "Which method is used?" else turn
            for turn in chat.turns)) for chat in chats]
        with (patch.object(transcripts, "load_chats", lambda _: changed),
              patch.object(transcript_review, "load_chats",
                           lambda _: changed)):
            review = self._open()
            boxes = self._editor(review, "Checkbox")
            self.assertEqual(len(boxes), 2)
            self.assertIn("STALE", self._editor(review, "HTML")[1].value)
            boxes[1].value = True
            self._save(review)
        result = load_reviews(self.comments, STEM)["anna"]
        self.assertEqual(result["experiment"], saved["experiment"])
        self.assertNotEqual(result[key]["original_sha256"],
                            saved[key]["original_sha256"])
        page = self.page.read_text(encoding="utf-8")
        self.assertIn("**anna (STALE):** Overall", page)
        self.assertIn("**anna:** First answer", page)

    def test_comment_on_a_question_that_is_gone(self):
        chats, key, _ = self._comment()
        fewer = [replace(chat, turns=chat.turns[1:]) for chat in chats[:1]]
        with (patch.object(transcripts, "load_chats", lambda _: fewer),
              patch.object(transcript_review, "load_chats",
                           lambda _: fewer)):
            review = self._open()
            titles = [widget.value for widget in
                      self._editor(review, "HTML")]
            self.assertTrue(any("question no longer present" in title
                                for title in titles))
            self._editor(review, "Textarea")[-1].value = ""
            self._save(review)
        self.assertNotIn(key, load_reviews(self.comments, STEM)["anna"])

    def test_names_that_cannot_be_used(self):
        for user in ("", "Anna B", "../anna"):
            review = self._open(user)
            self.assertIn("lowercase letters", review.status.value)
            self.assertEqual(review.body.children, ())

    def test_reference_or_file_that_has_changed(self):
        review = self._open()
        self._editor(review, "Textarea")[0].value = "Overall"
        with patch.object(transcript_review, "load_chats", lambda _: []):
            self._save(review)
        self.assertIn("The reference has changed",
                      self._editor(review, "HTML")[-1].value)
        self.assertEqual(load_reviews(self.comments, STEM), {})
        self._comment()
        self._save(review)
        self.assertEqual(load_reviews(
            self.comments, STEM)["anna"]["experiment"]["text"], "Overall")
        self.assertNotIn("Saved", review.status.value)

    def test_comments_are_kept_if_the_page_cannot_be_written(self):
        review = self._open()
        self._editor(review, "Textarea")[0].value = "Overall"
        with patch.object(transcript_review, "export_transcripts",
                          side_effect=OSError("disk full")):
            self._save(review)
        self.assertIn("Comments saved, but not the transcript: disk full",
                      self._editor(review, "HTML")[-1].value)
        self.assertIn("anna", load_reviews(self.comments, STEM))

    def test_suite_without_references(self):
        self.original.rename(self.root / "elsewhere")
        review = TranscriptReview(Suite(self.root))
        self.assertTrue(review.load.disabled)
        self.assertIn("Nothing is recorded", review.status.value)


@unittest.skipUnless(find_spec("ipywidgets"), "ipywidgets is not installed.")
class TestReviewWithJupyter(TestReview):

    def _modules(self):
        """Use the real modules."""
        return nullcontext()


if __name__ == "__main__":
    unittest.main()
