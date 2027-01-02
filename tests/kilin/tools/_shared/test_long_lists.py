"""Test the offer to save a long list as a file."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin.tools._shared.long_lists import (
    CHAT_LIST_LIMIT,
    file_name,
    offer_export,
)
from tests.kilin.tools._shared._support import tool_context


class TestLongLists(unittest.TestCase):

    def setUp(self) -> None:
        """Prepare an empty project and a user who saves the list."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.context = tool_context(
            project_root=self.root, choose=Mock(return_value=0),
            trace=SimpleNamespace(emit=Mock()), trace_turn_id=None,
            progress=Mock(),
        )

    def _offer(self, count=CHAT_LIST_LIMIT + 1, **options):
        """Offer a list whose entries have citations.

        Parameters
        ----------
        count: int, optional
            Number of entries. Defaults to one too many for the chat.
        **options
            Options of ``offer_export``.

        Returns
        -------
        pathlib.Path | None
            The saved file.

        """

        return offer_export(
            self.context, count=count, what="mentions", name="list.md",
            markdown="# List\n\n- A line [1]\n- `rows[3]` [2, 13]\n",
            **options,
        )

    def test_saved_without_citations(self) -> None:
        validate = Mock()
        saved = self._offer(validate=validate)
        self.assertEqual(saved.as_posix(), "outputs/list.md")
        self.assertEqual(
            (self.root / saved).read_text(encoding="utf-8"),
            "# List\n\n- A line\n- `rows[3]`\n",
        )
        validate.assert_called_once_with()
        question, options = self.context.choose.call_args.args
        self.assertIn("21 mentions", question)
        self.assertEqual(len(options), 2)
        self.assertEqual(self._offer().as_posix(), "outputs/list-2.md")

    def test_not_saved(self) -> None:
        self.assertIsNone(self._offer(count=CHAT_LIST_LIMIT))
        self.context.choose.assert_not_called()
        for answer in (1, None):
            self.context.choose.return_value = answer
            with self.subTest(answer=answer):
                self.assertIsNone(self._offer())
        self.context.choose = None
        self.assertIsNone(self._offer())
        self.assertFalse((self.root / "outputs").exists())

    def test_sources_that_changed(self) -> None:
        with self.assertRaisesRegex(ValueError, "changed"):
            self._offer(validate=Mock(side_effect=ValueError("changed")))
        self.assertFalse((self.root / "outputs").exists())

    def test_file_names(self) -> None:
        for words, name in (
            ("Gradient descent", "mentions_gradient_descent.md"),
            ("  “MRI” / EEG! ", "mentions_mri_eeg.md"),
            ("α β", "mentions_list.md"), ("", "mentions_list.md"),
            ("a" * 60, f"mentions_{'a' * 40}.md"),
        ):
            with self.subTest(words=words):
                self.assertEqual(file_name("mentions", words), name)


if __name__ == "__main__":
    unittest.main()
