"""Validate each current conversation lifecycle without repairing saved data.

Use complete positive records and isolate missing fields, exact JSON types,
checkpoint relationships, and reader ambiguity. Parameters remain extensible;
registration metadata, completed turns, and checkpoints have fixed shapes.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import unittest

from kilin import conversation_format as fmt
from kilin.regeneration import REPLACES_FIELD
from tests.kilin._conversation_support import (
    checkpoint_state,
    conversation_metadata,
    resumable_state,
    saved_turn,
)


def _evidence() -> dict[str, object]:
    """Return a complete descriptive reference to a historical source."""

    return {
        "citation": 1,
        "path": "removed/paper.tex",
        "start_line": 3,
        "end_line": 8,
        "symbol": None,
        "text": "Historical source text.",
        "cell": None,
        "context_role": None,
    }


def _payload(state: dict[str, object]) -> dict[str, object]:
    """Wrap state in an independent current diagnostic envelope."""

    return {"sessions": {
        fmt.CONVERSATION_SESSION_KEY: fmt.new_conversation_session(state),
    }}


class TestConversationTimestamp(unittest.TestCase):
    """Exercise the shared timestamp parser used by all metadata readers."""

    def test_utc_spellings_and_fractional_precisions_are_equivalent(self):
        for suffix in ("Z", "+00:00"):
            for digits in ("", "1", "12", "123", "1234", "12345",
                           "123456"):
                fraction = f".{digits}" if digits else ""
                value = f"2026-01-01T10:00:00{fraction}{suffix}"
                with self.subTest(value=value):
                    expected = datetime(
                        2026, 1, 1, 10, 0, 0,
                        int(digits.ljust(6, "0")), tzinfo=timezone.utc,
                    )
                    self.assertEqual(fmt._parse_utc_timestamp(value),
                                     expected)
                    state = conversation_metadata(created_at_utc=value,
                                                  updated_at_utc=value)
                    self.assertEqual(
                        fmt.validate_conversation_metadata(state), state,
                    )

    def test_invalid_utc_timestamps_are_rejected(self):
        for value in (
            None, False, 5, [], {}, "", "not-a-date",
            "2026-10-10", "2026-10-10T10:00:00",
            "2026-10-10T10:00:00+01:00", "2026-10-10T10:00:00-00:00",
            "2026-10-10T10:00:00.1234567Z", "2026-13-10T10:00:00Z",
            "2026-02-30T10:00:00Z", "2026-10-10T25:00:00Z",
            " 2026-10-10T10:00:00Z", "2026-10-10 10:00:00Z",
            "2026-10-10T10:00Z", "2026-10-10T10:00:00+0000",
            "2026-10-10T10:00:00,1Z", "2026-10-10T10:00:00z",
            "2026-10-10T10:00:00Z\n",
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "timestamp"):
                    fmt._parse_utc_timestamp(value)


class TestConversationStateSchema(unittest.TestCase):
    """Exercise legitimate states and every fixed record boundary."""

    def _reject_unchanged(self, state: object) -> None:
        before = deepcopy(state)
        with self.assertRaises(ValueError):
            fmt.validate_conversation_state(state)
        self.assertEqual(state, before)

    def test_lifecycle_groups_are_independent_and_preserved(self):
        core = resumable_state([saved_turn()])
        completed = checkpoint_state("original-runtime", [saved_turn()])
        metadata = conversation_metadata()
        states = (
            {}, metadata, resumable_state(), core, completed,
            {**metadata, **resumable_state()}, {**metadata, **core},
            {**metadata, **completed},
        )
        for state in states:
            with self.subTest(fields=tuple(state)):
                before = deepcopy(state)
                self.assertIs(fmt.validate_conversation_state(state), state)
                payload = _payload(state)
                self.assertIs(fmt.validate_conversation_payload(payload),
                              state)
                self.assertEqual(state, before)
                encoded = json.dumps(payload, ensure_ascii=False)
                self.assertEqual(fmt.read_conversation_json(encoded), payload)

    def test_registration_requires_every_nullable_field_explicitly(self):
        valid = conversation_metadata()
        for field in valid:
            with self.subTest(field=field):
                state = deepcopy(valid)
                state.pop(field)
                self._reject_unchanged(state)
        self.assertIsNone(valid["parent_conversation_id"])
        self.assertIsNone(valid["origin_checkpoint_id"])
        self.assertIsNone(valid["origin_turn_count"])

    def test_registration_accepts_safe_opaque_ids_and_equivalent_utc(self):
        state = conversation_metadata(
            "project_7-other", "Ångström 日本語",
            created_at_utc="2026-01-01T00:00:00+00:00",
            updated_at_utc="2026-01-01T00:00:00.123456Z",
            parent_conversation_id="parent_A", origin_checkpoint_id="c:1/x",
            origin_turn_count=0,
        )
        before = deepcopy(state)
        self.assertEqual(fmt.validate_conversation_metadata(state), before)
        self.assertEqual(state, before)

    def test_partial_prompt_and_turn_groups_are_rejected(self):
        for state in ({"system_prompt": "Prompt"}, {"turns": []}):
            self._reject_unchanged(state)
        for prompt in (None, False, 1, [], {}):
            with self.subTest(prompt=prompt):
                self._reject_unchanged({"system_prompt": prompt, "turns": []})
        for turns in (None, False, 1, "", {}):
            with self.subTest(turns=turns):
                self._reject_unchanged({"system_prompt": "", "turns": turns})

    def test_completed_turn_requires_every_field(self):
        valid = saved_turn(evidence=[_evidence()])
        for field in valid:
            with self.subTest(field=field):
                turn = deepcopy(valid)
                turn.pop(field)
                self._reject_unchanged(resumable_state([turn]))

    def test_turn_text_is_never_coerced(self):
        for field in ("timestamp", "question", "answer"):
            for value in (None, 7, True, [], {}):
                with self.subTest(field=field, value=value):
                    turn = saved_turn()
                    turn[field] = value
                    self._reject_unchanged(resumable_state([turn]))
        empty = saved_turn("", "", timestamp="")
        self.assertIs(fmt.validate_conversation_turn(empty), empty)

    def test_turns_require_distinct_canonical_uuid4_identities(self):
        turn = saved_turn()
        for value in (None, "", "f" * 32, 7, {}, []):
            with self.subTest(value=value):
                bad = {**turn, "conversation_turn_uuid": value}
                self._reject_unchanged(resumable_state([bad]))
        self._reject_unchanged(resumable_state([turn, deepcopy(turn)]))

    def test_replacement_names_the_turn_before_it(self):
        first = saved_turn()
        second = saved_turn(parameters={
            REPLACES_FIELD: first["conversation_turn_uuid"]})
        state = resumable_state([first, second, saved_turn("Next")])
        self.assertIs(fmt.validate_conversation_state(state), state)
        for turns in ([second], [second, first],
                      [first, saved_turn(), second],
                      [saved_turn("Other", turn_uuid=first[
                          "conversation_turn_uuid"]), second]):
            with self.subTest(turns=len(turns)):
                self._reject_unchanged(resumable_state(turns))

    def test_evidence_requires_all_eight_fields(self):
        valid = _evidence()
        for field in valid:
            with self.subTest(field=field):
                item = deepcopy(valid)
                item.pop(field)
                self._reject_unchanged(resumable_state([
                    saved_turn(evidence=[item]),
                ]))

    def test_evidence_exact_values_and_ranges_are_required(self):
        invalid = {
            "citation": (None, True, False, 0, -1, 1.0, "1", [], {}),
            "start_line": (None, True, False, 0, -1, 3.0, "3", [], {}),
            "end_line": (None, True, False, 0, 2, 8.0, "8", [], {}),
            "path": (None, True, 3, [], {}, "", "bad\x00path"),
            "symbol": (True, 3, [], {}),
            "text": (None, True, 3, [], {}),
            "cell": (True, False, 0, -1, 1.0, "1", [], {}),
            "context_role": (False, 1, "primary", [], {}),
        }
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    item = {**_evidence(), field: value}
                    self._reject_unchanged(resumable_state([
                        saved_turn(evidence=[item]),
                    ]))
        for value in (None, False, "text", {}, 1):
            with self.subTest(evidence=value):
                turn = saved_turn()
                turn["evidence"] = value
                self._reject_unchanged(resumable_state([turn]))

    def test_evidence_nullable_fields_and_historical_paths_are_valid(self):
        for role in (None, "direct", "related", "alternative"):
            for cell in (None, 1, 18):
                with self.subTest(role=role, cell=cell):
                    item = {**_evidence(), "context_role": role, "cell": cell}
                    turn = saved_turn(evidence=[item])
                    self.assertIs(fmt.validate_conversation_turn(turn), turn)
                    self.assertEqual(turn["evidence"][0]["path"],
                                     "removed/paper.tex")
        empty = saved_turn(evidence=[])
        self.assertIs(fmt.validate_conversation_turn(empty), empty)

    def test_parameters_have_extensible_keys_but_json_values_only(self):
        parameters = {
            "tool-specific": [{"tuple_is_not_required": [None, True, 1, 1.5]}],
            "question": "研究", "null_value": None,
        }
        turn = saved_turn(parameters=parameters)
        self.assertIs(fmt.validate_conversation_turn(turn), turn)
        self.assertIs(turn["parameters"], parameters)
        for value in (None, [], "", 1, False):
            with self.subTest(parameters=value):
                invalid = {**saved_turn(), "parameters": value}
                self._reject_unchanged(resumable_state([invalid]))
        for value in (Path("file"), object(), (1, 2), {3}, {1: "coerced"}):
            with self.subTest(nested=type(value).__name__):
                invalid = saved_turn(parameters={"nested": [value]})
                with self.assertRaises(ValueError):
                    fmt.validate_conversation_turn(invalid)
        for number in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(number=number):
                invalid = saved_turn(parameters={"nested": {"x": number}})
                with self.assertRaises(ValueError):
                    fmt.validate_conversation_turn(invalid)
        cycle = {}
        cycle["self"] = cycle
        with self.assertRaises(ValueError):
            fmt.validate_conversation_turn(saved_turn(parameters=cycle))

    def test_timeline_explicit_null_and_valid_duration_are_preserved(self):
        untimed = saved_turn(timeline=None)
        self.assertIs(fmt.validate_conversation_turn(untimed), untimed)
        timed = saved_turn(timeline={
            "elapsed_ms": 5,
            "steps": [{"phase": "generating", "label": "Answer", "ms": 5}],
        })
        self.assertIs(fmt.validate_conversation_turn(timed), timed)
        invalid = deepcopy(timed)
        invalid["timeline"]["elapsed_ms"] = 6
        self._reject_unchanged(resumable_state([invalid]))
        invalid = deepcopy(timed)
        invalid["timeline"]["steps"][0]["ms"] = True
        self._reject_unchanged(resumable_state([invalid]))

    def test_unknown_fields_are_rejected_at_every_fixed_record(self):
        state = {**conversation_metadata(), **checkpoint_state(
            "saved", [saved_turn(evidence=[_evidence()], timeline={
                "elapsed_ms": 1,
                "steps": [{"phase": "x", "label": "X", "ms": 1}],
            })],
        )}
        paths = (
            (), ("checkpoint",), ("turns", 0),
            ("turns", 0, "evidence", 0), ("turns", 0, "timeline"),
            ("turns", 0, "timeline", "steps", 0),
        )
        for path in paths:
            with self.subTest(path=path):
                invalid = deepcopy(state)
                target = invalid
                for component in path:
                    target = target[component]
                target["obsolete"] = None
                self._reject_unchanged(invalid)

    def test_checkpoint_fields_are_mandatory_when_checkpoint_present(self):
        valid = checkpoint_state("original", [saved_turn()])
        for field in valid["checkpoint"]:
            with self.subTest(field=field):
                state = deepcopy(valid)
                state["checkpoint"].pop(field)
                self._reject_unchanged(state)
        for field in ("checkpoint", "checkpoint_id"):
            with self.subTest(outer=field):
                state = deepcopy(valid)
                state.pop(field)
                self._reject_unchanged(state)
        for fields in (
            {"checkpoint_id": "saved"}, {"checkpoint": valid["checkpoint"]},
            {"checkpoint_id": "saved", "checkpoint": valid["checkpoint"]},
        ):
            self._reject_unchanged(fields)

    def test_checkpoint_exact_types_and_consistency_are_required(self):
        valid = checkpoint_state("original", [saved_turn()])
        invalid_fields = {
            "checkpoint_id": (None, "", 3, False, [], {}, "different"),
            "parent_checkpoint_id": ("", 3, False, [], {}),
            "conversation_sha256": (None, 5, [], {}, "bad", "0" * 64),
            "index_fingerprint": (None, 5, False, [], {}),
            "turn_count": (None, "1", 1.0, True, False, -1, 0, 2, [], {}),
        }
        for field, values in invalid_fields.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    state = deepcopy(valid)
                    state["checkpoint"][field] = value
                    self._reject_unchanged(state)
        for value in (None, "", 3, False, [], {}, "different"):
            with self.subTest(outer=value):
                state = deepcopy(valid)
                state["checkpoint_id"] = value
                self._reject_unchanged(state)
        for field in ("system_prompt", "turns"):
            with self.subTest(tampered=field):
                state = deepcopy(valid)
                if field == "turns":
                    state[field][0]["answer"] += " Changed"
                else:
                    state[field] += " Changed"
                self._reject_unchanged(state)

    def test_checkpoint_hash_uses_original_unicode_and_nullable_values(self):
        state = checkpoint_state(
            "opaque-runtime-id", [saved_turn("日本語", "Ångström")],
            system_prompt="答え", parent_checkpoint_id="older:1/x",
            index_fingerprint="",
        )
        self.assertIs(fmt.validate_conversation_state(state), state)
        self.assertEqual(state["checkpoint_id"], "opaque-runtime-id")
        reordered = dict(reversed(list(state.items())))
        self.assertIs(fmt.validate_conversation_state(reordered), reordered)

    def test_records_inside_a_turn_have_to_be_objects(self):
        """Refuse other values in place of a turn, a passage or a step."""

        turn = saved_turn()
        for turns in (
            [None], ["turn"], [[]],
            [{**turn, "evidence": [None]}], [{**turn, "evidence": ["text"]}],
            [{**turn, "timeline": {"elapsed_ms": 1, "steps": None}}],
            [{**turn, "timeline": {"elapsed_ms": 1, "steps": [None]}}],
        ):
            with self.subTest(turns=turns):
                self._reject_unchanged(resumable_state(turns))
                with self.assertRaises(ValueError):
                    fmt.validate_conversation_turn(turns[0])

    def test_registration_values_are_checked(self):
        identifiers = (
            False, 123, [], {}, "", " ", "bad id", "bad/id", "bad\nline",
            "_leading", "-leading", "name.with.dot",
        )
        for field, values in (
            ("conversation_id", (None, *identifiers)),
            ("parent_conversation_id", identifiers),
            ("name", (None, False, 0, [], {}, "", "   ", "x" * 81)),
            ("origin_checkpoint_id", (False, 2, [], {}, "")),
            ("origin_turn_count", (False, True, -1, 1.5, "2", [], {})),
            ("created_at_utc", (None, "2026-10-10")),
            ("updated_at_utc", (None, "2026-10-10")),
        ):
            for value in values:
                with self.subTest(field=field, value=value):
                    self._reject_unchanged(
                        conversation_metadata(**{field: value})
                    )
        state = conversation_metadata(name="x" * 80, origin_turn_count=0)
        self.assertIs(fmt.validate_conversation_state(state), state)


class TestStrictConversationJson(unittest.TestCase):
    """Reject parser ambiguity before any reader chooses one interpretation."""

    def test_duplicate_keys_are_rejected_at_any_depth(self):
        payload = _payload(checkpoint_state("check", [saved_turn()]))
        text = json.dumps(payload)
        cases = (
            text.replace('"sessions":', '"sessions": {}, "sessions":', 1),
            text.replace('"turns": []', '"turns": [], "turns": []', 1),
            text.replace('"answer": "Answer"',
                         '"answer": "First", "answer": "Answer"', 1),
            text.replace('"parameters": {}',
                         '"parameters": {"x": 1, "x": 2}', 1),
        )
        # The empty checkpoint is separate so its saved turn list is present.
        empty = json.dumps(_payload(checkpoint_state()))
        cases = cases[:1] + (empty.replace(
            '"turns": []', '"turns": [], "turns": []', 1,
        ),) + cases[2:]
        for encoded in cases:
            with self.subTest(encoded=encoded):
                with self.assertRaisesRegex(ValueError, "Repeated keys"):
                    fmt.read_conversation_json(encoded)

    def test_nonfinite_parameters_and_number_overflow_are_rejected(self):
        template = json.dumps(_payload(resumable_state([saved_turn()])))
        for token in ("NaN", "Infinity", "-Infinity", "1e999"):
            with self.subTest(token=token):
                text = template.replace('"parameters": {}',
                                        '"parameters": {"nested": ['
                                        + token + ']}')
                self.assertNotEqual(text, template)
                with self.assertRaisesRegex(ValueError, "parameters"):
                    fmt.read_conversation_json(text)

    def test_diagnostic_nonfinite_numbers_do_not_block_valid_resume(self):
        state = checkpoint_state("retained", [saved_turn()])
        payload = _payload(state)
        payload["diagnostic"] = {
            "values": [float("nan"), float("inf"), float("-inf")],
        }
        parsed = fmt.read_conversation_json(json.dumps(payload))
        values = parsed["diagnostic"]["values"]
        self.assertTrue(math.isnan(values[0]))
        self.assertEqual(values[1:], [float("inf"), float("-inf")])
        self.assertEqual(fmt.validate_conversation_payload(parsed), state)

    def test_decode_requires_an_object_and_valid_json(self):
        for encoded in ("{", "[]", "null", '"string"', "false", "7"):
            with self.subTest(encoded=encoded):
                with self.assertRaises(ValueError):
                    fmt.decode_conversation_json(encoded)
        self.assertEqual(fmt.decode_conversation_json('{"a": 0.5}'),
                         {"a": 0.5})

    def test_reader_rejects_missing_envelopes_and_partial_saved_groups(self):
        unrelated = {"sessions": {"runtime": {"category": "runtime"}}}
        for payload in ({}, {"sessions": {}}, unrelated):
            with self.subTest(payload=payload):
                text = json.dumps(payload)
                with self.assertRaises(ValueError):
                    fmt.read_conversation_json(text)
                self.assertEqual(fmt.decode_conversation_json(text), payload)
        # Construction is explicit and separate from persisted-file reads.
        result = deepcopy(unrelated)
        self.assertEqual(fmt.conversation_state(result, create=True), {})
        self.assertEqual(result["sessions"]["runtime"],
                         {"category": "runtime"})
        for state in ({"turns": []}, {"conversation_id": "partial"}):
            with self.subTest(state=state):
                with self.assertRaises(ValueError):
                    fmt.read_conversation_json(json.dumps(_payload(state)))


if __name__ == "__main__":
    unittest.main()
