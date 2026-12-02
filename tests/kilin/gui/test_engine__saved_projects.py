"""Verify GUI catalog discovery of saved KíLín workspaces.

No model backend or Qt application is needed for these checks.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.gui.engine import ChatEngine


class TestEngineSavedProjects(unittest.TestCase):
    """Test catalog discovery and explicit saved-workspace selection."""

    def test_catalog_excludes_unrelated_folders(self) -> None:
        """List only saved workspaces, with the newest one first."""

        with TemporaryDirectory() as temporary:
            sandbox = Path(temporary).resolve()
            for index, (name, type_id) in enumerate(
                (("older", "code"), ("newer", "literature"))
            ):
                folder = sandbox / name
                (folder / "sources").mkdir(parents=True)
                profile = folder / "profile.ini"
                profile.write_text(
                    f"[project]\ntype_id = {type_id}\nsource = sources\n",
                    encoding="utf-8",
                )
                os.utime(profile, (100 + index, 100 + index))
            (sandbox / "unrelated").mkdir()
            events: list[dict[str, object]] = []
            engine = ChatEngine(sandbox, events.append)

            with patch("kilin.gui.engine.RAGSession") as session:
                engine.list_saved_projects("")
            session.assert_not_called()

            self.assertEqual(events[-1]["event"], "projects")
            self.assertEqual([
                (row["project"], row["type_id"])
                for row in events[-1]["projects"]
            ], [
                (str(sandbox / "newer"), "literature"),
                (str(sandbox / "older"), "code"),
            ])

    def test_catalog_includes_types_and_excludes_removed_folders(self):
        """List all types and stop advertising a removed folder."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            sandbox = root / "sandbox"
            for name, type_id in (
                ("code-project", "code"),
                ("papers", "literature"),
            ):
                folder = sandbox / name
                (folder / "sources").mkdir(parents=True)
                (folder / "profile.ini").write_text(
                    f"[project]\ntype_id = {type_id}\nsource = sources\n",
                    encoding="utf-8",
                )
            events: list[dict[str, object]] = []
            engine = ChatEngine(sandbox, events.append)

            engine.list_saved_projects("")
            self.assertEqual({
                (row["project"], row["type_id"])
                for row in events[-1]["projects"]
            }, {
                (str(sandbox / "code-project"), "code"),
                (str(sandbox / "papers"), "literature"),
            })

            (sandbox / "papers").rename(root / "removed-papers")
            engine.list_saved_projects("")
            self.assertEqual([
                (row["project"], row["type_id"])
                for row in events[-1]["projects"]
            ], [(str(sandbox / "code-project"), "code")])

    def test_saved_projects_are_newest_first(self) -> None:
        """Order saved projects by their most recent activity."""

        with TemporaryDirectory() as temporary:
            sandbox = Path(temporary).resolve()
            for index, (name, type_id) in enumerate(
                (("older", "code"), ("newer", "literature"))
            ):
                folder = sandbox / name
                (folder / "sources").mkdir(parents=True)
                profile = folder / "profile.ini"
                profile.write_text(
                    f"[project]\ntype_id = {type_id}\nsource = sources\n",
                    encoding="utf-8",
                )
                os.utime(profile, (100 + index, 100 + index))
            events: list[dict[str, object]] = []
            engine = ChatEngine(sandbox, events.append)

            engine.list_saved_projects("")

            self.assertEqual(events[-1]["event"], "projects")
            self.assertEqual(
                [project["name"] for project in events[-1]["projects"]],
                ["newer", "older"],
            )

    def test_saved_project_checks_custom_workspace(self) -> None:
        """A chosen workspace takes precedence over sandbox suggestions."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            custom = root / "my-project"
            (custom / "sources").mkdir(parents=True)
            (custom / "profile.ini").write_text(
                "[project]\ntype_id = literature\nsource = sources\n",
                encoding="utf-8",
            )
            events: list[dict[str, object]] = []
            engine = ChatEngine(root / "sandbox", events.append)

            # An explicit workspace must not fall back to the sandbox.
            default = root / "sandbox" / "default"
            (default / "sources").mkdir(parents=True)
            (default / "profile.ini").write_text(
                "[project]\ntype_id = code\nsource = sources\n",
                encoding="utf-8",
            )
            engine.list_saved_projects(str(custom))
            self.assertEqual([
                (row["project"], row["type_id"])
                for row in events[-1]["projects"]
            ], [(str(custom), "literature")])

            custom.rename(root / "moved-project")
            engine.list_saved_projects(str(custom))
            self.assertEqual(events[-1], {"event": "projects", "projects": []})
            engine.list_saved_projects("")
            self.assertEqual(
                [row["project"] for row in events[-1]["projects"]],
                [str(default)],
            )

    def test_retired_source_layouts_are_not_advertised_as_projects(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            outside = root / "outside"
            outside.mkdir()
            sandbox = root / "sandbox"
            for index, value in enumerate((
                ".", "documents", "repository", "./sources", "sources/",
                str(outside),
            )):
                folder = sandbox / str(index)
                (folder / "sources").mkdir(parents=True)
                (folder / "documents").mkdir()
                (folder / "repository").mkdir()
                (folder / "profile.ini").write_text(
                    f"[project]\ntype_id = code\nsource = {value}\n",
                    encoding="utf-8",
                )
            linked = sandbox / "linked"
            linked.mkdir()
            with self.subTest(linked_sources=True):
                try:
                    (linked / "sources").symlink_to(
                        outside, target_is_directory=True,
                    )
                except (OSError, NotImplementedError):
                    self.skipTest("Symbolic links are unavailable")
            (linked / "profile.ini").write_text(
                "[project]\ntype_id = code\nsource = sources\n",
                encoding="utf-8",
            )
            before = {p: p.read_bytes() for p in root.rglob("*")
                      if p.is_file()}
            events = []
            engine = ChatEngine(sandbox, events.append)
            engine.list_saved_projects("")
            self.assertEqual(events[-1], {"event": "projects", "projects": []})
            for folder in sandbox.iterdir():
                with self.subTest(explicit_workspace=folder.name):
                    engine.list_saved_projects(str(folder))
                    self.assertEqual(events[-1], {
                        "event": "projects", "projects": [],
                    })
            self.assertEqual(before, {p: p.read_bytes()
                                      for p in root.rglob("*")
                                      if p.is_file()})

    def test_empty_sandbox_has_empty_catalog(self) -> None:
        """An empty sandbox does not advertise a workspace."""

        with TemporaryDirectory() as temporary:
            events: list[dict[str, object]] = []
            engine = ChatEngine(Path(temporary).resolve(), events.append)
            engine.list_saved_projects("")

        self.assertEqual(events[-1], {"event": "projects", "projects": []})

    def test_catalog_excludes_incomplete_and_linked_projects(self):
        """Keep incomplete projects and links out of the catalog."""

        with TemporaryDirectory() as temporary:
            sandbox = Path(temporary).resolve()
            profile = "[project]\ntype_id = code\nsource = sources\n"
            for name in ("valid", "incomplete", "linked-profile"):
                folder = sandbox / name
                (folder / "sources").mkdir(parents=True)
                if name != "linked-profile":
                    (folder / "profile.ini").write_text(
                        profile, encoding="utf-8",
                    )
            marker = sandbox / "incomplete" / ".kilin-creating"
            marker.write_text("pid=42\ncreated=1\n", encoding="utf-8")
            try:
                (sandbox / "linked-folder").symlink_to(
                    sandbox / "valid", target_is_directory=True,
                )
                (sandbox / "linked-profile" / "profile.ini").symlink_to(
                    sandbox / "valid" / "profile.ini",
                )
            except (OSError, NotImplementedError):
                self.skipTest("Symbolic links are unavailable")
            events = []
            engine = ChatEngine(sandbox, events.append)
            engine.list_saved_projects("")
            self.assertEqual(
                [row["name"] for row in events[-1]["projects"]], ["valid"],
            )
            for name in ("incomplete", "linked-folder", "linked-profile"):
                with self.subTest(explicit_workspace=name):
                    engine.list_saved_projects(str(sandbox / name))
                    self.assertEqual(events[-1], {
                        "event": "projects", "projects": [],
                    })
            self.assertEqual(
                marker.read_text(encoding="utf-8"), "pid=42\ncreated=1\n",
            )

    def test_catalog_accounts_for_recent_conversation_activity(self):
        """Recent conversation files can make an older project newer."""

        with TemporaryDirectory() as temporary:
            sandbox = Path(temporary).resolve()
            for index, name in enumerate(("older", "newer")):
                folder = sandbox / name
                (folder / "sources").mkdir(parents=True)
                profile = folder / "profile.ini"
                profile.write_text(
                    "[project]\ntype_id = code\nsource = sources\n",
                    encoding="utf-8",
                )
                os.utime(profile, (100 + index, 100 + index))
            trace = sandbox / "older/logs/traces/conversation_example.json"
            trace.parent.mkdir(parents=True)
            trace.write_text("{}", encoding="utf-8")
            os.utime(trace, (200, 200))
            events = []
            engine = ChatEngine(sandbox, events.append)
            engine.list_saved_projects("")
            self.assertEqual([
                (row["name"], row["updated_at"])
                for row in events[-1]["projects"]
            ], [("older", 200), ("newer", 101)])
