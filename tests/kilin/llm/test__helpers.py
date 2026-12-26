"""Test the values that the modules of the package share."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from types import SimpleNamespace
import unittest

from kilin import chat
from kilin.llm import _helpers
from kilin.llm._helpers import _cjk_token_ids, _freeze_mapping


class TestFrozenMapping(unittest.TestCase):
    def test_nested_values_are_copied_and_sorted(self):
        values = {"b": [1, {"d": None, "c": 2.5}], "a": ("x", True)}
        frozen = _freeze_mapping(values)
        values["b"].append(3)
        self.assertEqual(frozen, (
            ("a", ("x", True)), ("b", (1, (("c", 2.5), ("d", None)))),
        ))
        hash(frozen)

    def test_only_data_with_names_is_accepted(self):
        for values, message in (({"a": object()}, "value data only"),
                                ({"a": [{1}]}, "value data only"),
                                ({1: "a"}, "must be strings"),
                                ({"a": {1: "b"}}, "must be strings")):
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, message):
                    _freeze_mapping(values)


class TestCjkTokens(unittest.TestCase):
    def test_vocabulary_that_cannot_be_read_blocks_nothing(self):
        for tokenizer in (
            SimpleNamespace(), SimpleNamespace(get_vocab=lambda: ["a"]),
            SimpleNamespace(get_vocab=lambda: {"\u4e2d": 1}),
            SimpleNamespace(get_vocab=lambda: {"\u4e2d": 1},
                            decode=lambda ids: None),
        ):
            with self.subTest(tokenizer=tokenizer):
                self.assertEqual(_cjk_token_ids(tokenizer), ())


class TestChatValidationHelpers(unittest.TestCase):
    """Test exact boundaries for the module's value validators."""

    def test_boolean_validation(self) -> None:
        """Allow only real Boolean objects."""

        self.assertTrue(_helpers._check_bool(True, "flag"))
        self.assertFalse(_helpers._check_bool(False, "flag"))
        for value in (0, 1, "true", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _helpers._check_bool(value, "flag")

    def test_temperature_validation(self) -> None:
        """Accept only finite, nonnegative numerical temperatures."""

        valid = (
            (0, 0.0),
            (-0.0, 0.0),
            (1, 1.0),
            (0.25, 0.25),
            (float("1e-300"), float("1e-300")),
        )
        for value, expected in valid:
            with self.subTest(value=value):
                self.assertEqual(_helpers._check_temperature(value), expected)

        invalid = (
            -1,
            True,
            None,
            "0.5",
            1j,
            float("nan"),
            float("inf"),
            float("-inf"),
            10**400,
        )
        for value in invalid:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite"):
                    _helpers._check_temperature(value)

    def test_token_limit_validation(self) -> None:
        """Permit None or positive integral non-Boolean limits."""

        self.assertIsNone(_helpers._check_max_new_tokens(None))
        self.assertEqual(_helpers._check_max_new_tokens(1), 1)
        self.assertEqual(_helpers._check_max_new_tokens(10**6), 10**6)
        for value in (0, -1, True, 3.0, "3"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _helpers._check_max_new_tokens(value)

    def test_system_prompt_validation(self) -> None:
        """Strip valid prompts and reject empty or non-text values."""

        self.assertIsNone(chat._check_system_prompt(None))
        self.assertEqual(chat._check_system_prompt("  Hi  "), "Hi")
        for value in ("", "  ", False, 2):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    chat._check_system_prompt(value)


if __name__ == "__main__":
    unittest.main()
