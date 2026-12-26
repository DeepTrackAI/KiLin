"""Test the values that the modules of the package share."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from types import SimpleNamespace
import unittest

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


if __name__ == "__main__":
    unittest.main()
