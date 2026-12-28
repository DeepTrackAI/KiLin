"""Check that the page and the engine use the same names.

The page is a script of its own, so it repeats names of phases and events.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import re
import unittest

from kilin.gui import engine
from kilin.rag import ANSWER_PHASE_CHOICES


class TestGUIProtocolEvents(unittest.TestCase):
    """Compare the names in the page with those in Python."""

    def test_python_and_browser_answer_phases_match(self) -> None:
        """Keep JavaScript's duplicated phase names in sync with Python."""

        script = (
            Path(engine.__file__).parent / "web" / "app.js"
        ).read_text(encoding="utf-8")
        names = dict(re.findall(
            r'const (ANSWER_PHASE_[A-Z_]+) = "([a-z_]+)";',
            script,
        ))
        self.assertEqual(set(names.values()), set(ANSWER_PHASE_CHOICES))
        self.assertEqual(
            names["ANSWER_PHASE_PROCESSING"], "processing"
        )
        self.assertIn(
            'const ENGINE_PHASE_LOADING_MODEL = "loading_model";',
            script,
        )
        self.assertEqual(engine.ENGINE_PHASE_LOADING_MODEL, "loading_model")

    def test_frontend_event_inventory(self) -> None:
        """Make changes to page-side event names an explicit review item."""

        script = (
            Path(engine.__file__).parent / "web" / "app.js"
        ).read_text(encoding="utf-8")
        handled = set(re.findall(r'data\.event === "([a-z_]+)"', script))
        self.assertEqual(handled, {
            "answer_activity", "answer_cancelled", "answer_delta",
            "answer_phase",
            "answer_settings_failed", "answer_settings_saved",
            "answered",
            "backend_failed", "backend_preference_failed",
            "backend_preference_saved", "backend_restarted",
            "conversation_delete_started", "conversation_feedback",
            "conversation_opened", "conversation_viewed", "conversations",
            "error", "indexing_applied",
            "source_cards_applied", "source_cards_regenerated",
            "workspace_conflict",
            "folder_changed", "installation_complete",
            "installation_model_complete", "installation_progress",
            "installation_started", "installed_models_used",
            "model_download_progress", "model_download_started",
            "model_downloaded", "model_generation_settings",
            "models_applied", "opened", "preview",
            "memory_status", "memory_sync_started", "memory_synced",
            "memory_sync_failed", "memory_messages", "memory_exclusion",
            "project_overview", "remembered",
            "memory_summaries",
            "message_feedback", "plugins",
            "progress", "projects", "projects_folder", "readiness",
            "outline", "question_suggestions", "regeneration",
            "projects_folder_cancelled", "projects_folder_failed",
            "reference_error",
            "reference_preview", "settings", "source_changes",
            "sources_checked", "sources_synchronized", "status",
            "stopped", "tool_settings",
            "source_organization", "source_organization_lifecycle",
            "settings_info", "settings_info_failed", "project_behavior",
            "terms_acceptance_failed", "terms_acceptance_saved",
            "trace_ready",
            "usage_progress", "versions",
        })


if __name__ == "__main__":
    unittest.main()
