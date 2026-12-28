"""Test the declaration of a file that a tool brings into a project.

The project layout planner checks its fields, not this module.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import FrozenInstanceError
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.workspace_resources import (
    WorkspaceResource, template_resource, templates_folder,
)


class TestWorkspaceResource(unittest.TestCase):
    """Verify the lightweight, immutable tool resource declaration."""

    def test_a_declaration_is_a_value(self) -> None:
        """Keep both fields as given; the layout planner checks them."""

        resource = WorkspaceResource(Path("a.md"), "../outside.md")
        self.assertEqual(resource.source, Path("a.md"))
        self.assertEqual(resource.destination, "../outside.md")
        same = WorkspaceResource(Path("a.md"), "../outside.md")
        other = WorkspaceResource(Path("a.md"), "templates/a.md")
        self.assertEqual(len({resource, same, other}), 2)
        with self.assertRaises(FrozenInstanceError):
            resource.destination = "templates/b.md"

    def test_template_places_are_checked(self) -> None:
        """A tool has one folder, and a template is one file in it."""

        resource = template_resource(Path("package/format.md"), "own_tool")
        self.assertEqual(resource.destination, "templates/own_tool/format.md")
        for name in (None, "", "Own", "own-tool", "../own", "1tool"):
            with self.subTest(tool=name), self.assertRaisesRegex(
                ValueError, "template tool identifier",
            ):
                template_resource(Path("format.md"), name)
        names = ["", "..", "format.md.", "format.md "]
        if os.name != "nt":
            # On Windows these separate a drive or a folder from the name.
            names += ["a:b.md", "a\\b.md"]
        for name in names:
            with self.subTest(file=name), self.assertRaisesRegex(
                ValueError, "template filename",
            ):
                template_resource(Path(name), "own_tool")
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "templates").mkdir()
            (root / "templates" / "own_tool").write_text("x")
            with self.assertRaisesRegex(ValueError, "not a folder"):
                templates_folder(root, "own_tool")
            self.assertEqual(templates_folder(root), root / "templates")


if __name__ == "__main__":
    unittest.main()
