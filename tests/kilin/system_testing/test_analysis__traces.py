"""Keep local trace inspection consistent with verified recording readers."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from kilin._trace_configuration import (
    CONFIGURATION_EVENT, CONFIGURATION_CONTENT_REFERENCE,
)
from kilin.system_testing import analysis
from kilin.system_testing.traces import read_recording
from tests.kilin import test_trace_logging__configuration as configurations
from tests.kilin import test_trace_logging__sources as sources
from tests.kilin.system_testing._trace_support import _trace_events
from tests.kilin.system_testing.test__batch_diagnostics import report


class TestLocalTraceInspection(unittest.TestCase):
    """Exercise real writer output and corrupted copies without model calls."""

    def setUp(self):
        fixture = sources.TestSourceSnapshotRecording()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        self.root = fixture.root
        self.path = fixture.path
        self.config = configurations._configuration(self.root)
        logger = fixture._logger()
        for _ in range(2):
            logger.emit(CONFIGURATION_EVENT, component="fixture",
                        data=self.config)
            for kind in sources.SOURCE_SNAPSHOT_FIELDS:
                fixture._emit(logger, kind, sources.observation(kind))
        logger.close()

    def _write(self, payload):
        self.path.write_text(json.dumps(payload), encoding="utf-8")

    def _model(self, name="conversation_a.json", text="Exact KíLín prompt"):
        logger = self.fixture._logger(scope="conversation", name=name)
        logger.emit("llm.call.input", component="fixture", data={
            "rendered_prompt_artifact": logger.artifact("prompt", text,
                                                       text=True),
        })
        logger.close()
        relative = logger.readable_path.relative_to(self.root).as_posix()
        event = next(event for event in read_recording(self.root).events
                     if event.path == relative
                     and event.event_type == "llm.call.input")
        row = {"input_sequence": event.sequence,
               "prompt_sha256": sha256(text.encode("utf-8")).hexdigest()}
        return relative, row, text

    def test_configuration_and_source_details_are_verified_and_read_only(self):
        kinds = {CONFIGURATION_EVENT, *sources.SOURCE_SNAPSHOT_FIELDS}
        before = {p: p.read_bytes() for p in self.root.rglob("*")
                  if p.is_file()}
        recording = read_recording(self.root)
        local = analysis._local_events(self.root, kinds)
        self.assertEqual(local["errors"], [])
        expected = [event for event in recording.events
                    if event.event_type in kinds]
        self.assertEqual(len(local["events"]), 8)
        for row, event in zip(local["events"], expected):
            with self.subTest(sequence=event.sequence):
                self.assertEqual(row, {
                    "path": event.path, "location": event.location,
                    "metadata": event.metadata, "details": event.details,
                    "exact_content": event.exact_content,
                })
        raw = list(_trace_events(self.fixture._raw()))
        self.assertTrue(any(sources.REFERENCE in node.get("details", {})
                            for node in raw))
        self.assertEqual(before, {p: p.read_bytes()
                                  for p in self.root.rglob("*")
                                  if p.is_file()})

    def test_failed_reference_is_labelled_unverified_and_never_repaired(self):
        payload = self.fixture._raw()
        node = sources.observations(payload, sources.SCAN)[-1]
        node["details"][sources.REFERENCE]["sha256"] = "0" * 64
        self._write(payload)
        # Current workspace content cannot repair historical observations.
        (self.root / "source_manifest.json").write_text(
            '{"new": "unrelated current manifest"}', encoding="utf-8",
        )
        before = self.path.read_bytes()
        local = analysis._local_events(self.root, {sources.SCAN})
        self.assertEqual(len(local["events"]), 2)
        self.assertTrue(any("source_snapshot.reference" in issue
                            for issue in local["errors"]))
        invalid = local["events"][-1]
        self.assertIsNone(invalid["details"])
        self.assertEqual(invalid["unverified_details"], node["details"])
        self.assertEqual(invalid["metadata"], node["event"])
        self.assertEqual(self.path.read_bytes(), before)

    def test_partial_decoding_is_not_labelled_as_raw_or_verified(self):
        payload = self.fixture._raw()
        node = sources.observations(payload, sources.SCAN)[-1]
        # Configuration validation rejects this reserved marker on a scan;
        # the independent source decoder can still resolve the valid group.
        node["details"][CONFIGURATION_CONTENT_REFERENCE] = {
            "sequence": 1, "sha256": "0" * 64,
        }
        self._write(payload)
        before = self.path.read_bytes()
        local = analysis._local_events(self.root, {sources.SCAN})
        invalid = local["events"][-1]
        self.assertIsNone(invalid["details"])
        self.assertNotIn("stored_details", invalid)
        self.assertNotEqual(invalid["unverified_details"], node["details"])
        self.assertIn("selected_files", invalid["unverified_details"])
        self.assertTrue(any("configuration.reference" in error
                            for error in local["errors"]))
        self.assertEqual(self.path.read_bytes(), before)

    def test_merged_completion_preserves_result_and_start_metadata(self):
        logger = self.fixture._logger()
        logger.emit("fixture.work.started", component="fixture",
                    status="started", span_id="span_fixture",
                    started_elapsed_ms=1.0,
                    data={"input": [1, 2]})
        logger.emit("fixture.work.completed", component="fixture",
                    span_id="span_fixture", started_elapsed_ms=1.0,
                    data={"result": "preserved"})
        logger.close()
        local = analysis._local_events(self.root, {
            "fixture.work.started", "fixture.work.completed",
        })
        self.assertEqual(local["errors"], [])
        first, last = local["events"]
        self.assertEqual(first["metadata"]["status"], "started")
        self.assertEqual(first["details"], {"input": [1, 2]})
        self.assertEqual(last["details"], {"result": "preserved"})
        self.assertTrue(last["location"].endswith("/completion"))

    def test_one_recording_load_serves_multiple_conversations_and_hashes(self):
        relative, row, text = self._model()
        other, other_row, other_text = self._model("conversation_b.json",
                                                  "Other exact prompt")
        cache = {}
        with patch.object(analysis, "read_recording", wraps=read_recording) \
                as reader:
            first = analysis._trace_index(self.root, relative, cache)
            second = analysis._trace_index(self.root, other, cache)
            self.assertIs(first, analysis._trace_index(self.root, relative,
                                                       cache))
            self.assertEqual(reader.call_count, 1)
        self.assertEqual(analysis._exact_model_text(row, "prompt", first),
                         (text, "Verified against report SHA-256."))
        self.assertEqual(analysis._exact_model_text(other_row, "prompt",
                                                    second)[0], other_text)
        self.assertIsNone(analysis._exact_model_text(other_row, "prompt",
                                                     first)[0])
        changed = dict(row, prompt_sha256="0" * 64)
        self.assertEqual(analysis._exact_model_text(changed, "prompt", first),
                         (None, "Local trace content differs from the "
                          "report hash."))
        config_event = next(event for event in read_recording(self.root).events
                            if event.event_type == CONFIGURATION_EVENT)
        self.assertEqual(first["events"][config_event.sequence][0]["details"],
                         self.config)

    def test_model_output_hash_verifies_raw_text_not_normalized_reply(self):
        logger = self.fixture._logger(scope="conversation",
                                      name="conversation_a.json")
        raw = "  Answer\n"
        logger.emit("llm.call.output", component="fixture", data={
            "answer_artifact": logger.artifact("answer", raw.strip(),
                                               text=True),
            "raw_text_artifact": logger.artifact("raw", raw, text=True),
        })
        logger.close()
        relative = logger.readable_path.relative_to(self.root).as_posix()
        event = next(event for event in read_recording(self.root).events
                     if event.path == relative
                     and event.event_type == "llm.call.output")
        index = analysis._trace_index(self.root, relative, {})
        row = {"output_sequence": event.sequence,
               "answer_sha256": sha256(raw.encode("utf-8")).hexdigest()}
        self.assertEqual(analysis._exact_model_text(row, "answer", index),
                         (raw, "Verified against report SHA-256."))
        row["answer_sha256"] = sha256(raw.strip().encode("utf-8")).hexdigest()
        self.assertIsNone(analysis._exact_model_text(row, "answer", index)[0])

    def test_sequence_ambiguity_in_another_conversation_is_not_hidden(self):
        relative, row, _ = self._model()
        other, _, _ = self._model("conversation_b.json")
        path = self.root / other
        payload = json.loads(path.read_text("utf-8"))
        node = next(node for node in _trace_events(payload)
                    if node["event"]["event_type"] == "llm.call.input")
        node["event"]["sequence"] = row["input_sequence"]
        path.write_text(json.dumps(payload), encoding="utf-8")
        index = analysis._trace_index(self.root, relative, {})
        self.assertEqual(analysis._exact_model_text(row, "prompt", index),
                         (None, "Local trace event missing or ambiguous."))

    def test_partial_recording_retains_text_and_visible_issues(self):
        relative, row, text = self._model()
        self.path.unlink()
        (self.path.parent / ".sequence.json").unlink()
        before = (self.root / relative).read_bytes()
        index = analysis._trace_index(self.root, relative, {})
        self.assertTrue(any("counter.invalid" in error
                            for error in index["errors"]))
        self.assertTrue(any("trace.missing" in error
                            for error in index["errors"]))
        self.assertEqual(analysis._exact_model_text(row, "prompt", index)[0],
                         text)
        op = {"question": {"original_trace": relative}, "model_calls": [
            {"original": row},
        ]}
        html = analysis._model_calls(op, {"original": self.root}, {}, True)
        self.assertIn("Local trace decoding issues", html)
        self.assertIn("counter.invalid", html)
        self.assertIn(text, html)
        self.assertEqual((self.root / relative).read_bytes(), before)

    def test_nonhierarchy_event_traps_are_not_semantic_events(self):
        payload = self.fixture._raw()
        source = deepcopy(sources.observations(payload, sources.SCAN)[0])
        source["event"]["event_type"] = "fixture.fake"
        session = next(iter(payload["sessions"].values()))
        session["unrecognized"] = {"nested": source}
        source_node = sources.observations(payload, sources.SCAN)[0]
        source_node["details"]["untrusted_content"] = deepcopy(source)
        self._write(payload)
        local = analysis._local_events(self.root, {"fixture.fake"})
        self.assertEqual(local["events"], [])

    def test_malformed_trace_errors_are_not_silently_discarded(self):
        # Use a portable filename while exercising HTML escaping of both
        # the path and the JSON decoder's error message.
        invalid = self.path.parent / "broken&trace.json"
        invalid.write_text('{"<duplicate>": 1, "<duplicate>": 2}', "utf-8")
        local = analysis._local_events(self.root, {sources.SCAN})
        self.assertEqual(len(local["events"]), 2)
        self.assertTrue(any("trace.invalid" in error
                            for error in local["errors"]))
        data = report()
        data["original"].update(event_count=2,
                                 event_counts={sources.SCAN: 2})
        data["replayed"].update(event_count=1,
                                 event_counts={sources.SCAN: 1})
        before = deepcopy(data)
        html = analysis.event_inventory_html(data, original=self.root,
                                             include_details=True)
        self.assertIn("trace.invalid", html)
        self.assertIn("broken&amp;trace.json", html)
        self.assertNotIn("broken&trace.json", html)
        self.assertIn("&lt;duplicate&gt;", html)
        self.assertNotIn("<duplicate>", html)
        self.assertEqual(data, before)

    def test_linked_root_or_trace_is_rejected_with_visible_issue(self):
        link = self.root / "linked_workspace"
        link.symlink_to(self.root, target_is_directory=True)
        with patch.object(analysis, "read_recording") as reader:
            local = analysis._local_events(link, {sources.SCAN})
            self.assertTrue(local["errors"])
            self.assertEqual(local["events"], [])
            reader.assert_not_called()
        linked_trace = self.path.parent / "linked.json"
        linked_trace.symlink_to(self.path)
        local = analysis._local_events(self.root, {sources.SCAN})
        self.assertTrue(any("Linked workspace path" in issue
                            for issue in local["errors"]))
        self.assertEqual(len(local["events"]), 2)


if __name__ == "__main__":
    unittest.main()
