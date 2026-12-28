"""Provide disposable sources and one workspace for tests of imports.

The fixture uses the public functions of ``kilin.workspace`` with real files
in a temporary folder. It can read, replace, and compare what they saved.

"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin import workspace


class WorkspaceFixture(unittest.TestCase):
    """Provide disposable sources and a workspace for each test.

    """

    def setUp(self) -> None:
        """Allocate an independent temporary directory.

        """

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.destination = self.root / "workspace"

    def _file(
        self,
        relative: str,
        content: str = "value = 1\n",
    ) -> Path:
        """Write a file relative to the fixture directory.

        Parameters
        ----------
        relative: str
            Relative file path to create.
        content: str, optional
            Contents of the file. Defaults to a short Python assignment.

        Returns
        -------
        pathlib.Path
            Source file with the requested content.

        """

        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def _folder(self, relative: str) -> Path:
        """Create a directory under the fixture root.

        Parameters
        ----------
        relative: str
            Relative folder path.

        Returns
        -------
        pathlib.Path
            Existing temporary directory.

        """

        folder = self.root / relative
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _prepare(
        self,
        sources: list[Path] | tuple[Path, ...],
        *,
        type_id: str = "code",
        destination: Path | None = None,
        **kwargs: object,
    ) -> workspace.QAProject:
        """Prepare the real workspace with the supplied options.

        Parameters
        ----------
        sources: list[pathlib.Path] | tuple[pathlib.Path, ...]
            Original source paths to import.
        type_id: str, optional
            Project type. Defaults to ``code``.
        destination: pathlib.Path | None, optional
            Override the workspace directory. Defaults to the fixture path.
        **kwargs: object
            Additional public preparation options.

        Returns
        -------
        kilin.project.QAProject
            Opened project representing the managed copy.

        """

        target = destination if destination is not None else self.destination
        if (target / "profile.ini").is_file():
            # Cumulative tests explicitly select the update API after creation.
            from kilin.project import configure_project
            settings = kwargs.pop("settings", None)
            if settings is not None:
                configure_project(target, settings, trace=kwargs.get("trace"))
            return workspace.add_project_sources(target, sources, **kwargs)
        return workspace.prepare_sources_workspace(
            sources, type_id, target, **kwargs,
        )

    def _records(self) -> list[dict[str, object]]:
        """Load the persisted provenance entries.

        Returns
        -------
        list[dict[str, object]]
            Source records from ``sources.json``.

        """

        payload = json.loads(
            (self.destination / "sources.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(payload["version"], workspace.SOURCE_MANIFEST_VERSION)
        return payload["sources"]

    def _write_records(
        self, records: object,
        version: object = workspace.SOURCE_MANIFEST_VERSION,
    ) -> None:
        """Replace fixture provenance with an explicit payload.

        Parameters
        ----------
        records: object
            Candidate source-record collection.
        version: object, optional
            Format version to write. Defaults to the current generation.

        """

        (self.destination / "sources.json").write_text(
            json.dumps({"version": version, "sources": records}) + "\n",
            encoding="utf-8",
        )

    def _tree_bytes(self) -> dict[str, bytes | None]:
        """Capture source and workspace contents around rejected operations.

        Returns
        -------
        dict[str, bytes | None]
            Relative file contents and directory entries in the fixture.

        """

        return {
            path.relative_to(self.root).as_posix(): (
                path.read_bytes() if path.is_file() else None
            )
            for path in self.root.rglob("*")
        }
