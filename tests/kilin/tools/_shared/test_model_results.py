"""Test how short replies are read, and how missing parts are marked.

These checks verify the parsing contract, not the model's relevance
judgement. They require neither model weights nor indexed project files.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin._model_completion import IncompleteModelResponse
from kilin.tools import ToolResult
from kilin.tools._shared.model_results import (
    incomplete_notice, partial_result, reply_object, selected_numbers,
)


class TestSelectedNumbers(unittest.TestCase):
    """Only an explicit NONE is a valid zero-match result."""

    def test_valid_numbers_are_sorted_and_bounded(self) -> None:
        """Preserve deduplication and ignoring extra out-of-batch numbers."""

        self.assertEqual(selected_numbers("3, 1, 3, 99", {1, 2, 3}), [1, 3])
        self.assertEqual(selected_numbers("1\n2", {1, 2, 3}), [1, 2])
        self.assertEqual(selected_numbers(" NONE ", {1, 2, 3}), [])

    def test_empty_or_malformed_is_not_none(self) -> None:
        """Reject empty, prose, unclosed, and wholly out-of-range replies."""

        for reply in ("", "  ", "I need to think", "1,", "99", "1 or 2"):
            with self.subTest(reply=reply):
                with self.assertRaises(IncompleteModelResponse) as failure:
                    selected_numbers(reply, {1, 2})
                self.assertEqual(failure.exception.reason, "invalid_output")


class TestReplyObject(unittest.TestCase):

    def test_object_with_text_around_it(self) -> None:
        for reply in (
            '{"a": [1]}', 'Here it is:\n```json\n{"a": [1]}\n```\nDone.',
        ):
            with self.subTest(reply=reply):
                self.assertEqual(reply_object(reply), {"a": [1]})

    def test_no_object_that_can_be_read(self) -> None:
        for reply in ("", "none", "[1, 2]", '{"a": 1', '{"a": }', "{a} {b}"):
            with self.subTest(reply=reply):
                self.assertEqual(reply_object(reply), {})


class TestPartialResult(unittest.TestCase):

    def test_status_follows_from_what_was_completed(self) -> None:
        result = ToolResult("Answer.", (), {"name": "example"})
        self.assertIs(partial_result(result, []), result)
        failures = [{"item": "part 2", "message": "No reply."}]
        for completed, status in ((True, "partial"), (False, "incomplete")):
            with self.subTest(completed=completed):
                marked = partial_result(result, failures, completed=completed)
                self.assertEqual(marked.summary["status"], status)
                self.assertEqual(marked.summary["incomplete_items"], failures)
                self.assertIn("part 2", marked.answer)
                self.assertTrue(marked.answer.startswith("Answer."))
        self.assertEqual(result.summary, {"name": "example"})

    def test_notice_names_every_item(self) -> None:
        self.assertEqual(incomplete_notice([]), "")
        notice = incomplete_notice([
            {"item": "part 1", "message": "No reply."},
            {"item": "part 7", "message": "Too long."},
        ])
        for text in ("part 1", "No reply.", "part 7", "Too long."):
            self.assertIn(text, notice)


if __name__ == "__main__":
    unittest.main()
