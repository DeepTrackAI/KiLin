"""Verify source-format eligibility independently of document extraction."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import errno
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from kilin.sources import sources
from tests.kilin.sources._support import fixture_path


class TestSourceFormats(unittest.TestCase):

    def test_installed_adapters_need_no_content_probe(self) -> None:
        """Leave supported readers responsible for actual format errors."""

        with patch.object(Path, "open", side_effect=AssertionError("read")):
            for name in ("document.PDF", "document.doc", "document.docx",
                         "notes.txt", "program.py", "page.html"):
                with self.subTest(name=name):
                    self.assertIsNone(sources._unsupported_format_reason(
                        Path(name)
                    ))

    def test_fallback_validates_the_entire_text_stream(self) -> None:
        """Accept unusual text suffixes but not invalid UTF-8 or NULs."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Include multibyte text across a block boundary and a BOM.
            text = "\ufeff" + "x" * (64 * 1024 - 4) + "\u00e5\n"
            for name in ("notes.odd", "README", ".env.local"):
                path = root / name
                path.write_bytes(text.encode("utf-8"))
                self.assertIsNone(sources._unsupported_format_reason(path))
                for invalid in (b"\xff", b"\x00", b"\xe2\x82"):
                    with self.subTest(name=name, invalid=invalid):
                        path.write_bytes(text.encode("utf-8") + invalid)
                        self.assertIn("unsupported source format",
                                      sources._unsupported_format_reason(
                                          path))

    def test_inspection_errors_are_not_unsupported_formats(self) -> None:
        """Propagate filesystem failures instead of silently omitting data."""

        with patch.object(Path, "open", side_effect=OSError("unreadable")):
            with self.assertRaisesRegex(OSError, "unreadable"):
                sources._unsupported_format_reason(Path("notes.odd"))

    def test_only_trouble_with_the_file_itself_leaves_it_out(self) -> None:
        """Stop for a fault of the computer, not for a damaged document."""

        for error, of_the_file in (
            # Libraries say "not a Word file" with an error without a number.
            (OSError("not an OLE2 structured storage file"), True),
            (ValueError("bad piece table"), True),
            (PermissionError(errno.EACCES, "denied"), True),
            (OSError(errno.EIO, "read error"), True),
            (OSError(errno.EMFILE, "too many open files"), False),
            (OSError(errno.ENOSPC, "no space left"), False),
        ):
            with self.subTest(error=error):
                failure = sources._read_failure(error, "Cannot read a.doc")
                self.assertEqual(str(failure), "Cannot read a.doc")
                self.assertIs(
                    type(failure),
                    sources._SourceContentError if of_the_file
                    else ValueError,
                )

    @unittest.skipUnless(find_spec("docx") and find_spec("pypdf"),
                         "Optional document readers unavailable")
    def test_a_damaged_document_does_not_stop_the_others(self) -> None:
        """Refuse only the damaged file, by its name."""

        word = fixture_path("sample.docx")
        content = word.read_bytes()
        with ZipFile(word) as parts:
            body = parts.getinfo("word/document.xml")
        packed = body.header_offset + 30 + len(body.filename)
        pdf = fixture_path("sample.pdf").read_bytes()
        self.assertIn(b"/Pages 7 0 R", pdf)
        for name, damaged in (
            ("cut.docx", content[:len(content) // 2]),
            ("gap.docx", content[:100] + content[110:]),
            ("packed.docx", content[:packed] + bytes(range(200, 250))
             + content[packed + 50:]),
            ("cut.pdf", pdf[:len(pdf) // 2]),
            ("pages.pdf", pdf.replace(b"/Pages 7 0 R", b"/Pages 7    ")),
        ):
            with self.subTest(name=name), TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / name).write_bytes(damaged)
                (root / "notes.txt").write_text("Dyes bleach.", "utf-8")
                refused = {}
                files = sources.read_repository_files(
                    {"repository": temporary,
                     "selected_files": [name, "notes.txt"]},
                    _on_unreadable=refused.__setitem__,
                )
                self.assertEqual([file.text for file in files],
                                 ["Dyes bleach."])
                self.assertEqual(list(refused), [Path(name)])
                self.assertIn(name, str(refused[Path(name)]))

    def test_low_level_reading_stays_strict(self) -> None:
        """A caller's explicit invalid scan remains a reader error."""

        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.odd"
            path.write_bytes(b"\xff")
            with self.assertRaisesRegex(ValueError, "not UTF-8"):
                sources.read_repository_files({
                    "repository": temporary,
                    "selected_files": [path.name],
                })


if __name__ == "__main__":
    unittest.main()
