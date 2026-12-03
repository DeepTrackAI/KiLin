"""Verify licence checks for wheel and source distributions.

Each test builds minimal in-memory archives, so no packaging backend or
network access is needed to exercise failure handling.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from io import BytesIO
import unittest
import zipfile

from setup.check_pypi_distribution import verify_distributions


class TestBuiltDistributions(unittest.TestCase):
    """Reject incomplete or inconsistent release artefacts.

    """

    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.dist = self.root / "dist"
        self.dist.mkdir()
        (self.root / "pyproject.toml").write_text(
            '[project]\nversion = "0.1.0"\nreadme = "README.pypi.md"\n',
            encoding="utf-8",
        )
        (self.root / "README.md").write_bytes(b"# KiLin\n")
        (self.root / "README.pypi.md").write_bytes(b"# KiLin\n")
        self.licence = b"Apache License\nVersion 2.0, January 2004\n"
        (self.root / "LICENSE").write_bytes(self.licence)
        self.create_archives(self.licence, self.licence)

    def create_archives(
        self,
        wheel_licence: bytes | None,
        source_licence: bytes | None,
        *,
        wheel_licence_directory: str = "kilin-0.1.0.dist-info",
        source_licence_directory: str = "kilin-0.1.0",
        duplicate_source_licence: bool = False,
    ) -> None:
        """Create minimal distribution archives for a test.

        Parameters
        ----------
        wheel_licence : bytes | None
            Wheel licence text, or ``None`` to omit the file.
        source_licence : bytes | None
            Source licence text, or ``None`` to omit the file.
        wheel_licence_directory : str, optional
            Metadata directory containing the wheel licence.
        source_licence_directory : str, optional
            Root directory containing the source licence.
        duplicate_source_licence : bool, optional
            Whether to include a second source licence entry.

        """

        wheel = self.root / "dist/kilin-0.1.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr(
                "kilin-0.1.0.dist-info/METADATA",
                b"Metadata-Version: 2.4\nName: kilin\nVersion: 0.1.0\n"
                b"Description-Content-Type: text/markdown\n\n# KiLin\n",
            )
            if wheel_licence is not None:
                archive.writestr(
                    f"{wheel_licence_directory}/licenses/LICENSE",
                    wheel_licence,
                )
        sdist = self.root / "dist/kilin-0.1.0.tar.gz"
        with tarfile.open(sdist, "w:gz") as archive:
            for name in ("README.md", "README.pypi.md"):
                data = (self.root / name).read_bytes()
                member = tarfile.TarInfo(f"kilin-0.1.0/{name}")
                member.size = len(data)
                archive.addfile(member, BytesIO(data))
            if source_licence is not None:
                member = tarfile.TarInfo(
                    f"{source_licence_directory}/LICENSE"
                )
                member.size = len(source_licence)
                archive.addfile(member, BytesIO(source_licence))
                if duplicate_source_licence:
                    archive.addfile(member, BytesIO(source_licence))

    def test_valid_archives(self) -> None:
        verify_distributions(self.root, self.dist)

    def test_missing_wheel_licence(self) -> None:
        self.create_archives(None, self.licence)
        with self.assertRaisesRegex(AssertionError, "Wheel LICENSE"):
            verify_distributions(self.root, self.dist)

    def test_modified_wheel_licence(self) -> None:
        self.create_archives(b"Different", self.licence)
        with self.assertRaisesRegex(AssertionError, "Wheel LICENSE"):
            verify_distributions(self.root, self.dist)

    def test_missing_source_licence(self) -> None:
        self.create_archives(self.licence, None)
        with self.assertRaisesRegex(AssertionError, "tarball.*LICENSE"):
            verify_distributions(self.root, self.dist)

    def test_modified_source_licence(self) -> None:
        self.create_archives(self.licence, b"Different")
        with self.assertRaisesRegex(AssertionError, "tarball.*LICENSE"):
            verify_distributions(self.root, self.dist)

    def test_missing_wheel_archive(self) -> None:
        (self.root / "dist/kilin-0.1.0-py3-none-any.whl").unlink()
        with self.assertRaisesRegex(AssertionError, "Expected one"):
            verify_distributions(self.root, self.dist)

    def test_empty_checkout_licence(self) -> None:
        (self.root / "LICENSE").write_bytes(b"")
        self.create_archives(b"", b"")
        with self.assertRaisesRegex(AssertionError, "source LICENSE is empty"):
            verify_distributions(self.root, self.dist)

    def test_wrong_wheel_licence_directory(self) -> None:
        self.create_archives(
            self.licence, self.licence,
            wheel_licence_directory="other-0.1.0.dist-info",
        )
        with self.assertRaisesRegex(AssertionError, "Wheel LICENSE"):
            verify_distributions(self.root, self.dist)

    def test_ambiguous_wheel_licence(self) -> None:
        wheel = self.dist / "kilin-0.1.0-py3-none-any.whl"
        with zipfile.ZipFile(wheel, "a") as archive:
            archive.writestr(
                "other-0.1.0.dist-info/licenses/LICENSE", self.licence
            )
        with self.assertRaisesRegex(AssertionError, "Wheel LICENSE"):
            verify_distributions(self.root, self.dist)

    def test_wrong_source_licence_directory(self) -> None:
        self.create_archives(
            self.licence, self.licence,
            source_licence_directory="other-0.1.0",
        )
        with self.assertRaisesRegex(AssertionError, "tarball.*LICENSE"):
            verify_distributions(self.root, self.dist)

    def test_duplicate_source_licence(self) -> None:
        self.create_archives(
            self.licence, self.licence, duplicate_source_licence=True,
        )
        with self.assertRaisesRegex(AssertionError, "tarball.*LICENSE"):
            verify_distributions(self.root, self.dist)


if __name__ == "__main__":
    unittest.main()
