"""Verify immutable generation configuration and metadata-only schemas.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import FrozenInstanceError, replace
import unittest

from kilin.llm import GenerationResult, GenerationSettings, GenericLLM


class TestGenerationSettings(unittest.TestCase):
    """Protect omission, Auto, neutral values, and independent snapshots."""

    def test_sparse_update_retains_values_and_explicit_auto_clears_limit(self):
        initial = GenerationSettings(True, 0.6, 64, False)
        changed = initial.updated({"temperature": 0.0, "thinking": False})
        automatic = changed.updated({"max_new_tokens": None})
        self.assertEqual(initial, GenerationSettings(True, 0.6, 64, False))
        self.assertEqual(changed, GenerationSettings(False, 0.0, 64, False))
        self.assertEqual(automatic.max_new_tokens, None)
        self.assertFalse(automatic.thinking)
        self.assertFalse(automatic.block_unrequested_cjk)

    def test_configuration_and_exported_mapping_are_independent(self):
        settings = GenerationSettings(temperature=0.5)
        values = settings.to_dict()
        values["temperature"] = 1.0
        self.assertEqual(settings.temperature, 0.5)
        with self.assertRaises(FrozenInstanceError):
            settings.temperature = 1.0

    def test_invalid_updates_leave_original_snapshot_unchanged(self):
        settings = GenerationSettings(temperature=0.5, max_new_tokens=10)
        invalid = [
            {"temperature": value}
            for value in (
                -1, True, "0.6", float("nan"), float("inf"), 10**400,
            )
        ] + [
            {"max_new_tokens": value} for value in (0, -1, True, 2.5, "10")
        ] + [
            {"thinking": 1}, {"block_unrequested_cjk": "yes"},
            {"top_p": 1.1}, {"unknown": None}, [], None,
        ]
        for sampling in (5, [1], "top_p"):
            with self.subTest(sampling=sampling):
                with self.assertRaisesRegex(ValueError, "Invalid sampling"):
                    GenerationSettings(sampling=sampling)
        for value in invalid:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    settings.updated(value)
                self.assertEqual(settings.temperature, 0.5)
                self.assertEqual(settings.max_new_tokens, 10)

    def test_parameter_schema_is_immutable_and_requires_no_model(self):
        schema = GenericLLM.parameter_schema()
        self.assertIsInstance(schema, tuple)
        self.assertEqual(
            {item.name for item in schema},
            set(GenerationSettings().to_dict()),
        )
        limits = next(item for item in schema if item.name == "max_new_tokens")
        self.assertTrue(limits.nullable)
        self.assertEqual(limits.minimum, 1)
        with self.assertRaises(FrozenInstanceError):
            limits.default = 32

    def test_records_of_a_result_can_be_saved_as_json(self):
        policy = {"patterns": ((8, 2), (16, 2)), "answer_patterns": ((4, 3),),
                  "window": 64}
        settings = GenerationSettings()
        result = GenerationResult(
            text="Answer", raw_text="Answer", finish_reason="stop",
            thinking_observed=False, prompt_opens_thinking=False,
            input_token_count=3, output_token_count=1,
            output_token_count_source="generated_tokens",
            requested_settings=settings, resolved_settings=settings,
            project_configuration={
                "mode": "thinking", "diagnostics": ["Ignored"],
                "saved_override_keys": ("top_k",),
            },
            repetition={"detected": False, "policy": policy},
        )
        self.assertEqual(result.project_configuration_record(), {
            "mode": "thinking", "diagnostics": ["Ignored"],
            "saved_override_keys": ["top_k"],
        })
        self.assertEqual(result.repetition_record(), {
            "detected": False, "policy": {
                "patterns": [[8, 2], [16, 2]], "answer_patterns": [[4, 3]],
                "window": 64,
            },
        })
        plain = replace(result, project_configuration=(), repetition=())
        self.assertEqual(plain.project_configuration_record(), {})
        self.assertEqual(plain.repetition_record(), {})
        partial = replace(result, repetition={"policy": {"window": 64}})
        self.assertEqual(partial.repetition_record(),
                         {"policy": {"window": 64}})


if __name__ == "__main__":
    unittest.main()
