"""Check that every language has what the code needs, and nothing else.

English is the reference. The comparison is also tried on small languages of
its own, because there is no other language yet.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import re
from types import ModuleType
import unittest
from unittest.mock import patch

from kilin import languages
from kilin.languages.completeness import differences

_ROOT = Path(__file__).resolve().parents[3]
# The words of the core, and those of each tool.
_PACKAGES = tuple(sorted(
    path.parent for path in (_ROOT / "kilin").rglob("languages/__init__.py")))


def _imported(path: Path) -> ModuleType:
    """Import a file or a folder of the package."""

    name = path.relative_to(_ROOT).with_suffix("").as_posix()
    return importlib.import_module(name.replace("/", "."))


def _languages(package: Path) -> list[Path]:
    """List the languages of a package, each a folder or a file."""

    return [path for path in sorted(package.iterdir())
            if path.stem not in ("__init__", "__pycache__", "completeness")]


def _files() -> list[Path]:
    """List all files with words, of every package and language."""

    return [
        path for package in _PACKAGES for language in _languages(package)
        for path in (sorted(language.glob("*.py")) if language.is_dir()
                     else [language])
        if path.name != "__init__.py"]


def _language(**words: object) -> ModuleType:
    """Make a file of a language."""

    module = ModuleType("words")
    vars(module).update(
        words, __all__=[name for name in words if name[0] != "_"])
    return module


class TestLanguages(unittest.TestCase):
    def test_every_language_is_complete(self) -> None:
        for package in _PACKAGES:
            for path in _languages(package):
                with self.subTest(language=path):
                    self.assertEqual(differences(
                        _imported(package / "en"), _imported(path)), [])

    def test_a_file_has_only_words(self) -> None:
        for path in _files():
            _, *body = ast.parse(path.read_text(encoding="utf-8")).body
            for node in body:
                with self.subTest(path=path, line=node.lineno):
                    if isinstance(node, ast.ImportFrom):
                        self.assertRegex(node.module or "", (
                            r"^(?:__future__|typing|kilin(?:\.\w+)*"
                            r"\.languages(?:\.\w+)*)$"))
                    elif isinstance(node, ast.Import):
                        self.assertEqual(node.names[0].name, "re")
                    elif isinstance(node, ast.Assign):
                        self.assertEqual(node.targets[0].id, "__all__")
                    else:
                        self.assertIsInstance(node, ast.AnnAssign)
                        self.assertTrue(node.target.id.isupper())

    def test_every_word_is_used(self) -> None:
        code = "\n".join(
            path.read_text(encoding="utf-8")
            for path in (_ROOT / "kilin").rglob("*.py"))
        for path in _files():
            for name in _imported(path).__all__:
                with self.subTest(path=path, name=name):
                    self.assertRegex(code, rf"\.{name}\b")

    def test_language_of_messages_and_of_documents(self) -> None:
        words = {"en": "English", "sv": "svenska"}
        self.assertEqual(languages.of_messages(words), "English")
        with patch.object(languages, "DOCUMENT_LANGUAGE", "sv"):
            self.assertEqual(languages.of_documents(words), "svenska")
            self.assertEqual(languages.of_messages(words), "English")
        # A plugin that does not have the language answers in English.
        with patch.object(languages, "MESSAGE_LANGUAGE", "de"):
            self.assertEqual(languages.of_messages(words), "English")
    def test_counted(self) -> None:
        forms = ("{number} chat", "{number} chats")
        for number, text in ((0, "0 chats"), (1, "1 chat"), (3, "3 chats")):
            self.assertEqual(languages.counted(number, forms), text)
        self.assertEqual(languages.counted(
            1, ("{number} chat in {project}", ""), project="Survey",
        ), "1 chat in Survey")


class TestDifferences(unittest.TestCase):
    ENGLISH = {
        "PLACE": "in {place}", "YES": re.compile(r"(?P<yes>yes)"),
        "COMMON": frozenset(("the",)), "NUMBERS": {"two": 2},
        "TYPE_WORDS": {"notebook": (".ipynb",)},
        "TITLES": {"open": "Not answered in {place}"},
        "CHATS": ("{number} chat", "{number} chats"),
    }

    def test_complete_language(self) -> None:
        self.assertEqual(differences(_language(**self.ENGLISH), _language(
            PLACE="{place}", YES=re.compile(r"(?P<yes>ja|jo)"),
            COMMON=frozenset(("den", "det")),
            NUMBERS={"tv\u00e5": 2, "tvenne": 2},
            TYPE_WORDS={"anteckningsbok": (".ipynb",)},
            TITLES={"open": "Obesvarat i {place}"},
            CHATS=("{number} chatt", "{number} chattar"), _PART="a")), [])

    def test_what_is_different(self) -> None:
        for name, value, text in (
            ("PLACE", "i {plats}", "PLACE has other places to fill in."),
            ("YES", re.compile("(ja)"), "YES has other groups."),
            ("YES", "ja", "YES is no Pattern."),
            ("COMMON", frozenset(), "COMMON is empty."),
            ("NUMBERS", {"tv\u00e5": 3}, "NUMBERS has other values."),
            ("TYPE_WORDS", {"bild": (".png",)},
             "TYPE_WORDS has other values."),
            ("TITLES", {"\u00f6ppet": ""}, "TITLES has other keys."),
            ("TITLES", {"open": "Obesvarat"},
             "TITLES with the key 'open' has other places to fill in."),
            ("CHATS", ("{number} chatt",),
             "CHATS has another number of texts."),
            ("CHATS", ("en chatt", "{number} chattar"),
             "CHATS has other places to fill in."),
            ("OTHER", "x", "OTHER is unknown."),
        ):
            with self.subTest(text=text):
                self.assertEqual(differences(
                    _language(**self.ENGLISH),
                    _language(**{**self.ENGLISH, name: value})), [text])
        self.assertEqual(
            differences(_language(YES="yes"), _language()),
            ["YES is missing."])

    def test_folder(self) -> None:
        self.assertEqual(differences(
            _language(answers=_language(YES="yes")),
            _language(answers=_language())), ["answers.YES is missing."])


if __name__ == "__main__":
    unittest.main()
