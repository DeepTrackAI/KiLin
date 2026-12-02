"""Enforce current conversation records across read-only consumers.

Exercise actual saved files and derived memory caches. Invalid records must
not become usable through a GUI, memory, or recording-inspection shortcut.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from kilin.conversation_format import conversation_state
from kilin.conversation_memory import index as memory_index
from kilin.conversation_memory.inspection import (
    inspect_memory_messages,
    read_memory_summaries,
)
from kilin.conversation_memory.persistence import (
    memory_index_path,
    read_memory_index,
    write_memory_index,
)
from kilin.conversations import ConversationStore
from kilin.gui.engine import ChatEngine
from kilin.project_type import project_type
from kilin.system_testing.traces import read_recording
from kilin.trace_logging import TraceConfig, TraceLogger
from tests.kilin._conversation_support import (
    checkpoint_state,
    resumable_state,
    saved_turn,
)


class TestConversationSchemaConsumers(unittest.TestCase):
    """Use the same complete turn contract at every read boundary."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.store = ConversationStore(self.root)
        self.info = self.store.create()
        self.path = self.store.state_path(self.info)
        self.payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.turn = saved_turn(parameters={
            "intent": "writing",
            "usage": {"input_tokens": 3, "output_tokens": 5},
            "representation": {"summary": "Saved scientific summary"},
        })
        conversation_state(self.payload).update(checkpoint_state(
            turns=[self.turn],
        ))
        self._write(self.payload)
        config = project_type("writing")
        self.config = replace(config, conversation_memory=replace(
            config.conversation_memory, enabled=True,
        ))
        self.embedding = Mock()
        self.embedding.embed_documents.side_effect = (
            lambda texts, **_kwargs: [[1.0] for _ in texts]
        )
        self.engine = ChatEngine(self.root, lambda _event: None)
        self.engine.session = SimpleNamespace(
            project=SimpleNamespace(root=self.root), turns=[],
        )

    def _write(self, payload):
        self.path.write_text(json.dumps(payload), encoding="utf-8")

    def _sync(self):
        return memory_index.synchronize_memory(
            self.root, self.config, self.embedding,
            model_identity="test-embedding",
        )

    def _references(self):
        return [{
            "turn_uuid": self.turn["conversation_turn_uuid"],
            "role": "assistant",
            "origins": [{
                "conversation_id": self.info.conversation_id,
                "turn_number": 1,
            }],
        }]

    def test_malformed_turn_and_checkpoint_fail_before_memory_work(self):
        for kind in ("timeline", "parameters", "hash", "origin"):
            with self.subTest(kind=kind):
                payload = deepcopy(self.payload)
                state = conversation_state(payload)
                if kind in ("timeline", "parameters"):
                    del state["turns"][0][kind]
                elif kind == "hash":
                    state["checkpoint"]["conversation_sha256"] = "0" * 64
                else:
                    del state["origin_turn_count"]
                self._write(payload)
                before = self.path.read_bytes()
                with self.assertRaises(ValueError):
                    self._sync()
                with self.assertRaises(ValueError):
                    inspect_memory_messages(self.root, self.config)
                with self.assertRaises(ValueError):
                    read_memory_summaries(self.store, self._references())
                self.assertEqual(self.path.read_bytes(), before)
                self.assertFalse(memory_index_path(self.root).exists())
                self.embedding.embed_documents.assert_not_called()
                self.assertEqual(self.engine._usage_totals()["project"], {
                    "input_tokens": 0, "output_tokens": 0, "answers": 0,
                })
                self.assertEqual(self.path.read_bytes(), before)

    def test_valid_untimed_turn_has_consistent_reader_results(self):
        before = self.path.read_bytes()
        page = inspect_memory_messages(self.root, self.config)
        self.assertEqual(page.total, 2)
        self.assertEqual(read_memory_summaries(
            self.store, self._references(),
        )[0]["text"], "Saved scientific summary")
        self.assertEqual(self.engine._usage_totals()["project"], {
            "input_tokens": 3, "output_tokens": 5, "answers": 1,
        })
        self.assertIsNone(self.turn["timeline"])
        self.assertEqual(self.path.read_bytes(), before)

    def test_core_only_state_and_metadata_only_state_remain_readable(self):
        core = deepcopy(self.payload)
        state = conversation_state(core)
        state.clear()
        state.update(resumable_state([self.turn]))
        self._write(core)
        before = self.path.read_bytes()
        page = inspect_memory_messages(self.root, self.config)
        self.assertEqual(page.total, 2)
        self.assertTrue(all(item["conversation_id"] == self.path.stem
                            for item in page.messages))
        self.assertEqual(self.engine._usage_totals()["project"]["answers"], 1)
        self.assertEqual(self.path.read_bytes(), before)

        metadata_only = deepcopy(self.payload)
        state = conversation_state(metadata_only)
        for key in ("system_prompt", "turns", "checkpoint", "checkpoint_id"):
            del state[key]
        self._write(metadata_only)
        self.assertEqual(inspect_memory_messages(
            self.root, self.config,
        ).messages, ())
        self.assertEqual(self.engine._usage_totals()["project"]["answers"], 0)

    def test_existing_index_cannot_bypass_first_schema_validation(self):
        self._sync()
        index_path = memory_index_path(self.root)
        saved = read_memory_index(index_path)
        self.assertIsNotNone(saved)
        payload = deepcopy(self.payload)
        del conversation_state(payload)["turns"][0]["timeline"]
        self._write(payload)
        # Model a cache built by a previous permissive reader: its source
        # file signature agrees exactly, despite the unsupported source data.
        saved["manifest"] = [list(item) for item in memory_index._manifest(
            self.root,
        )]
        write_memory_index(index_path, saved)
        memory_index._OBSERVED_MANIFESTS.pop(
            (str(self.root), "test-embedding"), None,
        )
        before = index_path.read_bytes(), self.path.read_bytes()
        self.embedding.reset_mock()
        with self.assertRaises(ValueError):
            self._sync()
        self.embedding.embed_documents.assert_not_called()
        self.assertEqual(before, (
            index_path.read_bytes(), self.path.read_bytes(),
        ))

    def test_recording_reader_reports_the_same_invalid_saved_state(self):
        (self.root / "profile.ini").touch()
        logger = TraceLogger(
            TraceConfig(enabled=True, output_path=self.path,
                        failure_policy="raise"),
            default_directory=self.path.parent, project_directory=self.root,
        )
        logger.close()
        original = json.loads(self.path.read_text(encoding="utf-8"))
        for kind in ("evidence", "count", "timeline"):
            with self.subTest(kind=kind):
                payload = deepcopy(original)
                state = conversation_state(payload)
                if kind == "count":
                    state["checkpoint"]["turn_count"] = True
                else:
                    del state["turns"][0][kind]
                self._write(payload)
                before = self.path.read_bytes()
                recording = read_recording(self.root)
                self.assertIn("conversation.invalid", {
                    issue.code for issue in recording.issues
                })
                self.assertNotIn(
                    self.path.relative_to(self.root).as_posix(),
                    recording.states,
                )
                self.assertEqual(self.path.read_bytes(), before)

    def test_usage_extension_rejects_coerced_token_counts(self):
        for value in ("3", True, 3.5, -1, None):
            with self.subTest(value=value):
                turn = deepcopy(self.turn)
                turn["parameters"]["usage"]["input_tokens"] = value
                payload = deepcopy(self.payload)
                conversation_state(payload).update(checkpoint_state(
                    turns=[turn],
                ))
                self._write(payload)
                before = self.path.read_bytes()
                self.assertEqual(
                    self.engine._usage_totals()["project"]["answers"], 0,
                )
                self.assertEqual(self.path.read_bytes(), before)

    def test_usage_deduplicates_branches_and_preserves_new_answers(self):
        self.store.create(branch_from=self.info.conversation_id)
        self.assertEqual(self.engine._usage_totals()["project"]["answers"], 1)
        second = self.store.create()
        path = self.store.state_path(second)
        payload = json.loads(path.read_text(encoding="utf-8"))
        turn = saved_turn(
            self.turn["question"], self.turn["answer"],
            timestamp=self.turn["timestamp"],
            parameters=deepcopy(self.turn["parameters"]),
        )
        conversation_state(payload).update(checkpoint_state(turns=[turn]))
        path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(self.engine._usage_totals()["project"], {
            "input_tokens": 6, "output_tokens": 10, "answers": 2,
        })

    def test_invalid_usage_does_not_hide_valid_branch_usage(self):
        self.store.create(branch_from=self.info.conversation_id)
        payload = deepcopy(self.payload)
        turn = deepcopy(self.turn)
        turn["parameters"]["usage"]["input_tokens"] = "3"
        conversation_state(payload).update(checkpoint_state(turns=[turn]))
        self._write(payload)
        before = self.path.read_bytes()
        self.assertEqual(self.engine._usage_totals()["project"], {
            "input_tokens": 3, "output_tokens": 5, "answers": 1,
        })
        self.assertEqual(self.path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
