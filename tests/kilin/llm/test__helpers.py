"""Test the values that the modules of the package share."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin.llm import _helpers
from kilin.llm._helpers import _freeze_mapping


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


class TestSettingValues(unittest.TestCase):
    """Accept exactly the values that a setting can have."""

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


class TestContextSize(unittest.TestCase):
    """Find the size of the context in the configuration of a model."""

    def test_context_field_aliases_and_precedence(self) -> None:
        """Recognize explicit architecture-specific context field names."""

        fields = (
            "max_position_embeddings",
            "n_positions",
            "max_seq_len",
            "max_sequence_length",
            "seq_length",
        )
        for index, field in enumerate(fields):
            with self.subTest(field=field):
                config = {
                    name: 100 + offset
                    for offset, name in enumerate(fields)
                    if offset >= index
                }
                self.assertEqual(
                    _helpers._configured_context_size(config), 100 + index
                )
                self.assertEqual(
                    _helpers._configured_context_size(
                        SimpleNamespace(**config)
                    ),
                    100 + index,
                )
        self.assertEqual(
            _helpers._configured_context_size(
                {
                    "max_position_embeddings": "64",
                    "text_config": {"n_positions": 32},
                    "n_positions": 128,
                }
            ),
            32,
        )
        self.assertEqual(
            _helpers._configured_context_size(
                {
                    "max_position_embeddings": 64,
                    "text_config": {"max_position_embeddings": -1},
                }
            ),
            64,
        )


class TestTokenCount(unittest.TestCase):
    """Count the tokens of a text with the tokenizer of a model."""

    def test_retokenizes_text_with_supported_encoders(self) -> None:
        """Count decoded tokens with both encoder call signatures."""

        tokenizer = Mock()
        tokenizer.encode.return_value = [1, 2]
        self.assertEqual(_helpers._text_token_count(tokenizer, "answer"), 2)
        tokenizer.encode.assert_called_once_with(
            "answer", add_special_tokens=False
        )
        tokenizer.encode.reset_mock()
        tokenizer.encode.side_effect = [TypeError("keyword"), [1, 2, 3]]
        self.assertEqual(_helpers._text_token_count(tokenizer, "answer"), 3)
        self.assertEqual(tokenizer.encode.call_count, 2)
        tokenizer.encode.assert_any_call("answer")

    def test_token_count_returns_none_when_unavailable(self) -> None:
        """Treat supported tokenizer failures as unknown counts."""

        self.assertIsNone(_helpers._text_token_count(object(), "answer"))
        tokenizer = Mock()
        tokenizer.encode.side_effect = ValueError("encode")
        self.assertIsNone(_helpers._text_token_count(tokenizer, "answer"))
        tokenizer.encode.side_effect = TypeError("bad")
        self.assertIsNone(_helpers._text_token_count(tokenizer, "answer"))


if __name__ == "__main__":
    unittest.main()
