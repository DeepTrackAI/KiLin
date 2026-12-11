"""Verify source-format eligibility independently of document extraction."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.sources import sources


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
