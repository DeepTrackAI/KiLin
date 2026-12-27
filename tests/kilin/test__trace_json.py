"""Verify lossless trace formatting and ordinary writer integration."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from copy import deepcopy
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from kilin._trace_json import JSONText, trace_json_dumps
from kilin.system_testing.reference import _prefix_digest
from kilin.system_testing.traces import read_recording
from kilin.trace_logging import (
    TRACE_EVENT_LLM_CALL_INPUT,
    TraceConfig,
    TraceLogger,
)
from tests.kilin._conversation_support import (
    conversation_metadata,
    resumable_state,
    saved_turn,
)


class TestTraceJSON(unittest.TestCase):
    """Retain exact JSON values while grouping only long integer arrays."""

    def test_integer_rows_and_threshold(self):
        for count in (0, 1, 15, 16, 17, 31, 32, 33, 1025):
            for nested in (False, True):
                with self.subTest(count=count, nested=nested):
                    integers = list(range(-(count // 2), count - count // 2))
                    payload = {"tokens": integers} if nested else integers
                    encoded = trace_json_dumps(payload)
                    self.assertEqual(json.loads(encoded), payload)
                    ordinary = json.dumps(payload, indent=2,
                                          ensure_ascii=False)
                    if len(integers) < 16:
                        self.assertEqual(encoded, ordinary)
                    else:
                        self.assertLess(len(encoded), len(ordinary))
                        rows = [line.strip().rstrip(",").split(", ")
                                for line in encoded.splitlines()
                                if line.strip()[:1] in "-0123456789"]
                        self.assertEqual(
                            [len(row) for row in rows[:-1]],
                            [16] * (len(rows) - 1),
                        )
                        self.assertLessEqual(len(rows[-1]), 16)

    def test_other_arrays_keep_standard_format(self):
        arrays = (
            [True] * 20,
            [False] * 20,
            list(range(20)) + [True],
            [1.0] * 20,
            list(range(20)) + [-0.0],
            ["12"] * 20,
            [None] * 20,
            [[1, 2]] * 20,
            list(range(20)) + [{"nested": []}],
        )
        for values in arrays:
            with self.subTest(values=values):
                payload = {"values": values}
                self.assertEqual(
                    trace_json_dumps(payload),
                    json.dumps(payload, indent=2, ensure_ascii=False),
                )

    def test_strings_cannot_be_interpreted_as_arrays(self):
        literal = json.dumps(list(range(32)), indent=2)
        texts = [
            literal, repr(literal), json.dumps(literal),
            'quoted "array": ' + literal,
            "\\\"\\\\\n\r\t\b\f" + literal,
            "KíLín — 中文 🙂 \u2028\u2029" + literal,
        ]
        payload = {text: text for text in texts}
        payload["actual_array"] = list(range(33))
        encoded = trace_json_dumps(payload)
        self.assertEqual(json.loads(encoded), payload)
        for text in texts:
            self.assertIn(json.dumps(text, ensure_ascii=False), encoded)

    def test_scalar_types_lexemes_and_mapping_order_are_preserved(self):
        payload = {
            "last": [0, -10**100, 10**100] * 8,
            "first": [None, True, False, 0, 1.0, -0.0, 1e-100, 1e100],
            "unicode": "KíLín\n中文",
            "empty": {},
        }
        decoded = json.loads(trace_json_dumps(payload))
        self.assertEqual(list(decoded), list(payload))
        self.assertEqual(
            json.dumps(decoded, ensure_ascii=False),
            json.dumps(payload, ensure_ascii=False),
        )
        self.assertEqual([type(value) for value in decoded["first"]],
                         [type(value) for value in payload["first"]])

    def test_payload_is_not_mutated(self):
        values = list(range(100))
        payload = {"first": values, "second": {"same": values}}
        before = deepcopy(payload)
        trace_json_dumps(payload)
        self.assertEqual(payload, before)
        self.assertIs(payload["first"], values)
        self.assertIs(payload["second"]["same"], values)

    def test_standard_encoder_failures_are_unchanged(self):
        circular_list = []
        circular_list.append(circular_list)
        circular_mapping = {}
        circular_mapping["self"] = circular_mapping
        for payload in (b"bytes", {1, 2}, {(): 1},
                        circular_list, circular_mapping):
            with self.subTest(type=type(payload).__name__):
                try:
                    json.dumps(payload, indent=2, ensure_ascii=False)
                except (TypeError, ValueError) as error:
                    expected_type = type(error)
                    expected_message = str(error)
                else:
                    self.fail("Fixture must be rejected by json.dumps.")
                with self.assertRaises(expected_type) as raised:
                    trace_json_dumps(payload)
                self.assertEqual(str(raised.exception), expected_message)

    def test_standard_nonfinite_serialization_is_not_reinterpreted(self):
        # Diagnostic normalization and strict readers own their existing
        # nonfinite-value policies; changing whitespace must not alter them.
        payload = {"numbers": [float("nan"), float("inf"), -float("inf")]}
        self.assertEqual(trace_json_dumps(payload),
                         json.dumps(payload, indent=2, ensure_ascii=False))

    def test_varied_nested_json_round_trips_exactly(self):
        generator = random.Random(1729)
        for case in range(40):
            payload = {
                "integers": [generator.randrange(-10**30, 10**30)
                             for _ in range(generator.randrange(100))],
                "mixed": [generator.choice((None, True, False, 3, 3.0,
                                             "[1, 2]", "\n", "中文"))
                          for _ in range(40)],
                "nested": [{"ids": list(range(case + 1))} for _ in range(3)],
            }
            with self.subTest(case=case):
                self.assertEqual(
                    json.dumps(json.loads(trace_json_dumps(payload))),
                    json.dumps(payload),
                )


class TestJSONText(unittest.TestCase):
    """Use the text of a value again without any difference."""

    def _payload(self, generator, depth=0):
        """Nest every kind of value, with strings that look like JSON."""
        choices = [None, True, 3, -2.5, "[\n1,\n2]", '"', "Ω → 中文", {}, [],
                   list(range(generator.randrange(40)))]
        if depth < 5:
            choices += [
                {f"key {number}": self._payload(generator, depth + 1)
                 for number in range(generator.randrange(1, 5))},
                [self._payload(generator, depth + 1)
                 for _ in range(generator.randrange(1, 5))],
            ] * 6
        return generator.choice(choices)

    def _with_texts(self, value, generator, depth=0):
        """Replace mappings and arrays, at any depth and beside others."""
        if isinstance(value, (dict, list)) and generator.random() < 0.3:
            return JSONText(value, depth)
        if isinstance(value, dict):
            return {key: self._with_texts(item, generator, depth + 1)
                    for key, item in value.items()}
        if isinstance(value, list):
            return [self._with_texts(item, generator, depth + 1)
                    for item in value]
        return value

    def test_text_in_place_of_a_value_changes_nothing(self):
        generator = random.Random(2718)
        replaced = 0
        for case in range(300):
            payload = {"value": self._payload(generator)}
            with_texts = self._with_texts(payload, generator)
            replaced += with_texts != payload
            with self.subTest(case=case):
                self.assertEqual(trace_json_dumps(with_texts),
                                 trace_json_dumps(payload))
        self.assertGreater(replaced, 200)

    def test_text_is_made_once_and_kept(self):
        value = {"rows": [1, 2]}
        text = JSONText(value, 1)
        value["rows"].append(3)
        self.assertEqual(json.loads(trace_json_dumps({"value": text})),
                         {"value": {"rows": [1, 2]}})
        self.assertIs(deepcopy({"value": text})["value"], text)

    def test_unsuitable_value_is_rejected_at_once(self):
        with self.assertRaisesRegex(TypeError, "not JSON serializable"):
            JSONText({"value": {1, 2}}, 1)


class TestTraceJSONWriters(unittest.TestCase):
    """Verify actual traces and integrity hashes across formatting changes."""

    def test_both_writers_retain_decoded_events_and_receipt_digest(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            directory = root / "logs" / "traces"
            directory.mkdir(parents=True)
            (root / "profile.ini").touch()
            tokens = list(range(65)) + [2**80, -(2**80)]
            for scope, name in (("project", "project.json"),
                                ("conversation", "conversation_a.json")):
                logger = TraceLogger(
                    TraceConfig(enabled=True, output_path=directory / name,
                                failure_policy="raise"),
                    default_directory=directory, project_directory=root,
                    scope=scope,
                )
                self.addCleanup(logger.close)
                if scope == "conversation":
                    logger.update_conversation({
                        **conversation_metadata(
                            "a", "Formatter fixture",
                            created_at_utc="2026-12-02T00:00:00Z",
                            updated_at_utc="2026-12-02T00:00:00Z",
                        ),
                        **resumable_state([saved_turn(
                            parameters={"token_fixture": tokens},
                        )]),
                    })
                logger.emit(
                    TRACE_EVENT_LLM_CALL_INPUT,
                    component="fixture",
                    data={
                        "input_token_ids_artifact": logger.artifact(
                            "ids", tokens,
                        ),
                        "rendered_prompt_artifact": logger.artifact(
                            "prompt", "KíLín\n[0, 1]", text=True,
                        ),
                    },
                )
                logger.close()

            compact = read_recording(root)
            self.assertEqual(compact.issues, [])
            inputs = [event for event in compact.events
                      if event.event_type == TRACE_EVENT_LLM_CALL_INPUT]
            self.assertEqual(len(inputs), 2)
            for event in inputs:
                self.assertEqual(event.exact_content["03_input_token_ids"][
                    "value"], tokens)
                self.assertEqual(event.exact_content["02_rendered_prompt"][
                    "value"], "KíLín\n[0, 1]")
            digest = _prefix_digest(tuple(compact.events),
                                    len(compact.events))
            for name in ("project.json", "conversation_a.json"):
                path = directory / name
                encoded = path.read_text(encoding="utf-8")
                ordinary = json.dumps(json.loads(encoded), indent=2,
                                      ensure_ascii=False) + "\n"
                self.assertLess(len(encoded), len(ordinary))
                path.write_text(ordinary, encoding="utf-8")
            full = read_recording(root)
            self.assertEqual(full.events, compact.events)
            self.assertEqual(full.states, compact.states)
            self.assertEqual(full.issues, compact.issues)
            self.assertEqual(_prefix_digest(tuple(full.events),
                                            len(full.events)), digest)


if __name__ == "__main__":
    unittest.main()
