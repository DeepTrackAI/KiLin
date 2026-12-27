"""Provide isolated projects and source folders for tests of ``kilin.project``.

The fixture writes real profile files in a temporary folder. It uses the
production template and the packaged project types, and loads no models.

"""

from __future__ import annotations

from configparser import ConfigParser
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin import project


class ProjectFixture(unittest.TestCase):
    """Provide isolated profiles and source directories for each case."""

    def setUp(self) -> None:
        """Create a temporary filesystem tree and select built-in types.

        """

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def _folder(self, name: str) -> Path:
        """Create one empty project or source folder.

        Parameters
        ----------
        name: str
            Folder name relative to the temporary root.

        Returns
        -------
        pathlib.Path
            Newly created directory.

        """

        directory = self.root / name
        directory.mkdir(parents=True)
        return directory

    def _profile(
        self,
        name: str = "configured",
        *,
        type_id: str = "code",
        source: str = "sources",
    ) -> Path:
        """Write a profile using the production template and JSON defaults.

        Parameters
        ----------
        name: str, optional
            Unique directory name. Defaults to ``configured``.
        type_id: str, optional
            Existing built-in project type. Defaults to ``code``.
        source: str, optional
            Source setting to write. Defaults to the canonical ``sources``.

        Returns
        -------
        pathlib.Path
            Directory containing the newly written profile.

        """

        directory = self._folder(name)
        text, _, _ = project._prepared_profile(type_id, None)
        text = text.replace("source = sources", f"source = {source}")
        (directory / "profile.ini").write_text(text, encoding="utf-8")
        (directory / "sources").mkdir()
        return directory

    def _edit(
        self,
        root: Path,
        section: str,
        option: str,
        value: str | None,
    ) -> None:
        """Replace or remove one INI setting in a fixture profile.

        Parameters
        ----------
        root: pathlib.Path
            Project directory containing ``profile.ini``.
        section: str
            Section containing the setting.
        option: str
            Setting key to replace or remove.
        value: str | None
            New setting text, or None to remove the setting.

        """

        path = root / "profile.ini"
        parser = ConfigParser(interpolation=None)
        parser.read(path, encoding="utf-8")
        if value is None:
            parser.remove_option(section, option)
        else:
            parser.set(section, option, value)
        with path.open("w", encoding="utf-8") as stream:
            parser.write(stream)

    def _write(self, directory: Path, relative: str, content: str) -> Path:
        """Create one text file under a temporary source directory.

        Parameters
        ----------
        directory: pathlib.Path
            Source root under which the file is created.
        relative: str
            Relative source file path.
        content: str
            File contents.

        Returns
        -------
        pathlib.Path
            Newly written file.

        """

        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path
