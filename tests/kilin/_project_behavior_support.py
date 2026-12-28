"""Share isolated headless project-behavior fixtures between tests.

Keep project setup and editor helpers independent of discoverable tests;
both suites use real project definitions without loading models.

"""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import kilin
from kilin.project_behavior import (
    project_behavior_settings,
    save_project_behavior,
)


class ProjectBehaviorFixture(unittest.TestCase):
    """Create independent literature projects with no loaded models."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.first = self.root / "first"
        self.second = self.root / "second"
        kilin.initialize_project(self.first, "literature")
        kilin.initialize_project(self.second, "literature")

    def save_global(self, **changes: object) -> dict:
        """Save the global editor while retaining all other values."""

        payload = project_behavior_settings(self.first)
        settings = deepcopy(payload["global"]["values"])
        settings.update(changes)
        return save_project_behavior(
            self.first, "global", settings,
            expected_revision=payload["revision"],
        )

    def save_intent(self, name: str, **changes: object) -> dict:
        """Save an existing intent with selected overridden values."""

        payload = project_behavior_settings(self.first)
        original = next(
            item for item in payload["intents"] if item["id"] == name
        )
        values = deepcopy(original["values"])
        values.update(changes)
        return save_project_behavior(
            self.first, "intent", values, intent_id=name,
            expected_revision=payload["revision"],
        )

    def save_memory(self, **changes: object) -> dict:
        """Save the independent memory policy with a revision check."""

        payload = project_behavior_settings(self.first)
        values = deepcopy(payload["memory"]["values"])
        values.update(changes)
        return save_project_behavior(
            self.first, "memory", values,
            expected_revision=payload["revision"],
        )

    def save_intent_memory(self, name: str, **changes: object) -> dict:
        """Save one intent's independent memory settings."""

        payload = project_behavior_settings(self.first)
        item = next(x for x in payload["intents"] if x["id"] == name)
        values = deepcopy(item["memory"]["values"])
        values.update(changes)
        return save_project_behavior(
            self.first, "intent_memory", values, intent_id=name,
            expected_revision=payload["revision"],
        )
