"""Test the check of the router in ``assets``, without a model."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Callable
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import kilin
from assets import router_check
from tests.kilin._llm_fakes import fake_llm


class TestRouterCheck(unittest.TestCase):

    def _run(
        self, choose: Callable[[str], str], *arguments: str,
    ) -> tuple[int, str, Mock]:
        """Let a function choose the intents; the session itself is real."""
        llm = fake_llm()

        def route(router, project, turns, question):
            self.assertIs(router.llm, llm)
            self.assertEqual((project.id, turns), ("code", []))
            return SimpleNamespace(intent=choose(question))

        output = StringIO()
        with patch.object(
            kilin, "create_llm", return_value=llm
        ) as create, patch(
            "kilin.answering.route_question", side_effect=route
        ), redirect_stdout(output):
            status = router_check.main(arguments)
        self.assertTrue(llm.closed)
        return status, output.getvalue(), create

    def test_every_question_counts(self) -> None:
        expected = {question: intent
                    for intent, question in router_check.cases()}
        status, output, _ = self._run(expected.get)
        self.assertEqual(status, 0)
        self.assertIn("12 of 12 routed as expected.", output)
        expected[next(iter(expected))] = "small_talk"
        status, output, _ = self._run(expected.get)
        self.assertEqual(status, 1)
        self.assertIn("11 of 12 routed as expected.", output)

    def test_model_of_the_arguments(self) -> None:
        *_, create = self._run(
            str, "--model", "group/router", "--backend", "torch")
        create.assert_called_once_with(
            "group/router", backend="torch", allow_download=False)


if __name__ == "__main__":
    unittest.main()
