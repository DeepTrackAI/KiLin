"""Provide a small suite whose recipes need no model.

Its recordings are empty folders. Only their validation and the execution of
a recipe are replaced. Receipts and reports are real.

"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing import (
    Experiment, TimelineOperation, TraceEvent, ValidationIssue,
    ValidationReport, publish_receipt, recipes,
)
from kilin.system_testing.suite import Suite

FIRST, SECOND = "010_hello", "020_papers"


class RecipesFixture(unittest.TestCase):
    """Create a suite with two references, and note which recipes run."""

    def setUp(self):
        """Create the suite and replace what would need a model."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.workspaces = self.root / "workspaces"
        self.workspaces.mkdir()
        self.suite = Suite(self.root)
        self.originals = [self.workspaces / f"{stem}_original"
                          for stem in (FIRST, SECOND)]
        for path in self.originals:
            path.mkdir()
        self.calls, self.failing = [], {}
        self.recorded_backend, self.invalid = "mlx", set()
        self.replace(Experiment, "validate",
                     lambda experiment: self.report(experiment.workspace))
        self.replace(recipes, "execute_recipe", self.execute)

    def replace(self, owner, name, value):
        """Replace an attribute until the end of the test."""
        patcher = patch.object(owner, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def report(self, path):
        """Return the validation of an empty recording."""
        profile = {"backend": self.recorded_backend}
        config = TraceEvent("project.json", "", {
            "sequence": 1,
            "event_type": "gui.project.configuration.effective"},
            {"profile": profile})
        closed = TraceEvent("project.json", "", {
            "sequence": 2, "event_type": "gui.project.close"}, {})
        return ValidationReport(
            path, (ValidationIssue("fixture.invalid", "Invalid."),)
            if path in self.invalid else (), (), 2, (config, closed), (
                TimelineOperation(
                    "create_project", 1, 1, "completed",
                    {"settings": {"requested_settings": profile}},
                    (config,)),
                TimelineOperation("close_project", 2, 2, "completed", {},
                                  (closed,))))

    def publish(self, original, notes=()):
        """Publish a real receipt for a reference."""
        for name in ("sources", "templates", "outputs"):
            (original / name).mkdir(exist_ok=True)
        return publish_receipt(original, self.report(original), list(notes))

    def recipe(self, stem, cells=()):
        """Write a recipe with the code of its cells."""
        path = self.workspaces / f"{stem}_generator.ipynb"
        path.write_text(json.dumps({
            "nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [
                {"cell_type": "code", "id": str(number), "source": source,
                 "outputs": [], "execution_count": None, "metadata": {}}
                for number, source in enumerate(cells)]}), encoding="utf-8")
        return path

    def execute(self, path, timeout=-1, *, backend=None, **certificate):
        """Stand for a recipe that publishes its reference."""
        stem = path.name.removesuffix("_generator.ipynb")
        self.calls.append((f"record {stem}", backend))
        if f"record {stem}" in self.failing:
            raise self.failing[f"record {stem}"]
        original = self.workspaces / f"{stem}_original"
        original.mkdir()
        self.publish(original)

    def started(self):
        """List what was started, in this order."""
        return [name for name, _ in self.calls]
