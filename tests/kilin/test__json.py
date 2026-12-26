"""Test the check for repeated keys in JSON files.

The tests of each reader check that it uses the hook.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
import unittest

from kilin._json import unique_keys


class TestUniqueKeys(unittest.TestCase):
    def read(self, text):
        return json.loads(text, object_pairs_hook=unique_keys("x.json"))

    def test_other_files_are_read_as_usual(self):
        text = '{"b": {"a": 1}, "a": [{"a": 2}, {"a": 3}], "": {}}'
        self.assertEqual(self.read(text), json.loads(text))
        self.assertEqual(list(self.read(text)), ["b", "a", ""])

    def test_the_message_names_the_file_and_every_repeated_key(self):
        for text, keys in (
            ('{"b": 1, "a": 1, "b": 2, "a": 1, "a": 3, "c": 0}', "'a', 'b'"),
            ('{"x": [{"a": 1, "a": 1}]}', "'a'"),
            ('{"": 1, "": 2}', "''"),
        ):
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    self.read(text)
                self.assertEqual(str(caught.exception),
                                 f"Repeated keys in x.json: {keys}.")
                # Readers replace the message of a JSONDecodeError.
                self.assertNotIsInstance(caught.exception,
                                         json.JSONDecodeError)


if __name__ == "__main__":
    unittest.main()
