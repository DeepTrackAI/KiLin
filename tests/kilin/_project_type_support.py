"""Provide isolated project-type definitions for core contract tests.

Keep shared fixture construction independent of discoverable test modules.
The factory returns fresh nested data so callers can alter one candidate
without changing another test's inputs or the packaged project types. The
fixture writes candidates to a temporary folder and loads them from there.

Key Features
------------
- Minimal JSON-compatible definitions with one search intent.
- Independent dictionaries and lists on every factory call.
- No package-cache changes or model dependencies.

Module Structure
----------------
Functions:

- `_type_data() -> dict[str, object]`
    Build one valid custom definition for loader and cross-module tests.

Classes:

- `ProjectTypeFixture(unittest.TestCase)`
    Write definitions to a temporary folder and load them.

Examples
--------
>>> from tests.kilin._project_type_support import _type_data
>>> first = _type_data()
>>> second = _type_data()
>>> first["intents"]["explain"]["description"] = "Changed for one test."
>>> second["intents"]["explain"]["description"]
'Explain a document.'

"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from kilin.project_type import ProjectType, load_project_types

__all__: list[str] = []


def _type_data() -> dict[str, object]:
    """Create an independent minimal valid custom project-type definition.

    Returns
    -------
    dict[str, object]
        JSON-compatible project type with a single search intent.

    """

    return {
        "version": "0.1.0",
        "schema_version": 2,
        "display_name": "Experimental type",
        "description": "A local collection.",
        "extensions": [".TXT", ".md"],
        "max_file_bytes": 4096,
        "retrieval_instruction": "Find relevant information.",
        "system_prompt": "Ground answers in the documents.",
        "history": {"exclude_disliked_answers": True},
        "conversation_memory": {
            "enabled": False,
            "questions": "all",
            "answers": "selected",
            "max_hits": 4,
            "max_tokens": 2000,
        },
        "intents": {
            "explain": {
                "description": "Explain a document.",
                "system_prompt": "Explain with evidence.",
            },
        },
    }


def _organized_type() -> dict:
    """Return a user type with custom roles, rules and intent policies."""
    raw = _type_data()
    raw["source_organization"] = {
        "roles": ["article", "references"], "default_role": "article",
        "relation_types": {"citations_for": {"behavior": "dependency"}},
        "automatic_rules": [{
            "id": "latex", "detector": "latex_bibliography",
            "relation": "citations_for", "mode": "propose",
        }],
    }
    raw["intents"]["explain"]["retrieval"] = {
        "related_evidence": ["attached_to"],
        "related_lookup": ["citations_for"],
        "include_related_evidence": True,
    }
    return raw


class ProjectTypeFixture(unittest.TestCase):
    """Provide isolated directories and non-packaged JSON configurations."""

    def setUp(self) -> None:
        """Create a temporary root without changing the packaged cache.

        """

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def _folder(
        self,
        name: str,
        definitions: dict[str, object] | None = None,
    ) -> Path:
        """Write an isolated collection of JSON project-type files.

        Parameters
        ----------
        name: str
            Unique directory name within the test's temporary root.
        definitions: dict[str, object] | None, optional
            Type IDs and JSON values; one synthetic definition by default.

        Returns
        -------
        pathlib.Path
            Directory accepted by ``load_project_types``.

        """

        directory = self.root / name
        directory.mkdir()
        if definitions is None:
            definitions = {"samples": _type_data()}
        for type_id, value in definitions.items():
            (directory / f"{type_id}.json").write_text(
                json.dumps(value), encoding="utf-8"
            )
        return directory

    def _load(
        self,
        name: str,
        data: dict[str, object],
    ) -> ProjectType:
        """Validate one synthetic definition through the public loader.

        Parameters
        ----------
        name: str
            Unique directory name for this validation case.
        data: dict[str, object]
            Candidate JSON definition.

        Returns
        -------
        ProjectType
            Loaded custom project type.

        """

        return load_project_types(self._folder(name, {"samples": data}))[
            "samples"
        ]
