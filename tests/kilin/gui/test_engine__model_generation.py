"""Exercise correlated model editor commands without Qt or model weights."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from kilin.chat import ChatSession
from kilin.gui.engine import ChatEngine
from kilin.llm import read_llm_overrides
from kilin.llm._preferences import initialize_llm_settings
from kilin.project import initialize_project
from tests.kilin._llm_fakes import fake_llm


class TestModelGenerationEditor(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project = initialize_project(self.root / "project", "code")
        self.events = []
        self.engine = ChatEngine(self.root, self.events.append)
        self.llm = fake_llm(model_id="example/active")
        self.addCleanup(self.llm.close)
        self.chat = ChatSession(self.llm)
        self.engine.session = SimpleNamespace(project=self.project,
                                              chat_session=self.chat)
        self.engine.project_trace = Mock()
        self.sequence = 0
        self.identity = {"project": str(self.project.root),
                         "model_id": "example/inactive", "backend": "mlx",
                         "thinking": True}
        cache = patch("kilin.llm._registry.cached_model_snapshot",
                      side_effect=FileNotFoundError)
        cache.start()
        self.addCleanup(cache.stop)
        load = patch("kilin.llm._registry.load_backend")
        self.load = load.start()
        self.addCleanup(load.stop)

    def request(self, operation="inspect", **fields):
        self.sequence += 1
        request = {**self.identity, "request_id": self.sequence,
                   "operation": operation, **fields}
        self.engine.model_generation_settings(request)
        event = self.events[-1]
        self.assertEqual(event["event"], "model_generation_settings")
        self.assertEqual(event["request_id"], self.sequence)
        self.load.assert_not_called()
        return event

    def test_inactive_model_save_reset_and_stale_request(self):
        original = self.request()["preview"]
        self.assertEqual(original["standard_temperature"], 1.)
        self.assertFalse(original["loaded"])
        revision = original["record_revision"]
        saved = self.request("save", revision=revision,
                             changes={"seed": str(2**63 - 1),
                                      "native_temperature": 0.7}, remove=[])
        self.assertTrue(saved["saved"], saved)
        self.assertEqual(self.chat.model_id, "example/active")
        self.assertIs(self.chat.llm, self.llm)
        key = (self.project.root, "example/inactive", "mlx", True)
        self.assertEqual(read_llm_overrides(*key), {
            "seed": 2**63 - 1, "native_temperature": 0.7,
        })
        trace = self.engine.project_trace.emit.call_args
        self.assertEqual(trace.args[0], "project.llm_settings.changed")
        self.assertEqual(trace.kwargs["data"]["after"]["seed"], 2**63 - 1)
        stale = self.request("save", revision=revision,
                             changes={}, remove=[])
        self.assertIn("Refresh", stale["error"])
        reset = self.request(
            "save", revision=saved["preview"]["record_revision"],
            changes={}, remove=["native_temperature"],
        )
        self.assertTrue(reset["saved"], reset)
        self.assertEqual(read_llm_overrides(*key), {"seed": 2**63 - 1})
        wrong_project = self.request(project="/another/project")
        self.assertIn("different project", wrong_project["error"])

    def test_invalid_save_preserves_previous_record(self):
        preview = self.request()["preview"]
        failed = self.request("save", revision=preview["record_revision"],
                              changes={"top_p": 2}, remove=[])
        self.assertFalse(failed["saved"])
        self.assertIn("error", failed)
        self.assertFalse((self.project.root / "llm_settings.json").exists())

    def test_unloaded_preview_inherits_project_language_safeguard(self):
        self.engine.session.project = SimpleNamespace(
            root=self.project.root,
            profile=replace(self.project.profile, block_unrequested_cjk=False),
        )
        event = self.request()
        rows = {r["name"]: r for r in event["preview"]["parameters"]}
        self.assertFalse(rows["block_unrequested_cjk"]["inherited"])
        self.assertFalse(rows["block_unrequested_cjk"]["active"])

    def test_creation_draft_preserves_seed_without_writing(self):
        self.engine.session = None
        self.identity["project"] = ""
        event = self.request(standard_temperature=1., draft="{}")
        saved = self.request(
            "save", standard_temperature=1., draft=event["draft"],
            revision=event["preview"]["record_revision"],
            changes={"seed": str(2**63 - 1)}, remove=[],
        )
        self.assertTrue(saved["saved"], saved)
        self.assertFalse((self.project.root / "llm_settings.json").exists())
        initialize_llm_settings(self.project.root, json.loads(saved["draft"]))
        self.assertEqual(read_llm_overrides(
            self.project.root, "example/inactive", "mlx", True,
        ), {"seed": 2**63 - 1})
