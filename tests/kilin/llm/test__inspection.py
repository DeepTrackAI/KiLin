"""Exercise metadata-only model editing against the inference resolver."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from kilin.chat import ChatSession
from kilin.llm import GenerationSettings, inspect_llm_settings
from kilin.llm import read_llm_overrides
from kilin.llm import write_llm_overrides
from kilin.llm._inspection import apply_editor_edits
from kilin.llm._preferences import override_revision
from kilin.project import initialize_project
from tests.kilin._llm_fakes import fake_llm, mock_generation


class TestInspection(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = "example/model"
        cache = patch("kilin.llm._registry.cached_model_snapshot",
                      return_value=self.root)
        cache.start()
        self.addCleanup(cache.stop)
        (self.root / "config.json").write_text(
            '{"model_type": "generic", "vocab_size": 100}', "utf-8",
        )
        (self.root / "generation_config.json").write_text(
            '{"top_p": 0.9}', "utf-8",
        )

    def inspect(self, values, temperature=0.6, backend="mlx"):
        with patch("kilin.llm._registry.load_backend") as load:
            preview = inspect_llm_settings(
                self.model, backend, False, temperature, values,
            )
        load.assert_not_called()
        return preview, {r["name"]: r for r in preview["parameters"]}

    def test_preview_schema_and_exact_integers(self):
        preview, rows = self.inspect({"seed": 2**63 - 1, "top_k": 9})
        self.assertFalse(preview["loaded"])
        self.assertTrue(preview["metadata_known"])
        self.assertEqual(preview["vocabulary_size"], 100)
        self.assertEqual(rows["seed"]["value"], str(2**63 - 1))
        self.assertEqual(rows["seed"]["maximum"], str(2**63 - 1))
        self.assertEqual(rows["top_k"]["maximum"], "99")
        self.assertEqual(rows["top_p"]["inherited"], 0.9)
        self.assertEqual(rows["top_p"]["source"], "model_native")
        self.assertFalse(rows["top_p"]["overridden"])
        self.assertEqual(rows["seed"]["group"], "Other generation settings")
        self.assertEqual(rows["repetition_penalty"]["group"], "Penalties")
        self.assertEqual(rows["top_p"]["group"], "Sampling")
        self.assertNotIn("thinking", rows)
        self.assertNotIn("max_new_tokens", rows)

    def test_greedy_filters_penalties_and_invalid_saved_values(self):
        values = {"top_p": 0.8, "top_k": 100, "seed": 42,
                  "repetition_penalty": 1.1, "old_parameter": False}
        preview, rows = self.inspect(values, temperature=0)
        self.assertFalse(rows["top_p"]["active"])
        self.assertFalse(rows["seed"]["active"])
        self.assertTrue(rows["repetition_penalty"]["active"])
        self.assertEqual(rows["top_k"]["activity"], "invalid")
        self.assertFalse(rows["old_parameter"]["supported"])
        changes = apply_editor_edits(
            values, preview["parameters"],
            {"top_k": "12", "seed": None, "min_p": 0.1}, ["old_parameter"],
        )
        self.assertEqual(changes, {
            "top_p": 0.8, "top_k": 12, "seed": None,
            "repetition_penalty": 1.1, "min_p": 0.1,
        })
        for invalid in ({"seed": 42}, {"seed": "1e3"},
                        {"old_parameter": 1}, {"thinking": True}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                apply_editor_edits(values, preview["parameters"], invalid, [])
        for change, remove, message in (
            ([], [], "Invalid"), ({}, {}, "Invalid"), ({}, [1], "Invalid"),
            ({"top_k": "12"}, ["top_k"], "Invalid"),
            ({}, ["min_p"], "does not exist"),
        ):
            with self.subTest(change=change, remove=remove):
                with self.assertRaisesRegex(ValueError, message):
                    apply_editor_edits(values, preview["parameters"],
                                       change, remove)

    def test_a_loaded_model_must_be_the_edited_one(self):
        llm = fake_llm(model_id=self.model, backend="mlx")
        for model, backend in (("example/other", "mlx"),
                               (self.model, "torch")):
            with self.assertRaisesRegex(ValueError, "does not match"):
                inspect_llm_settings(model, backend, False, 0.6, {}, llm=llm)
        llm.close()
        with self.assertRaisesRegex(ValueError, "does not match"):
            inspect_llm_settings(self.model, "mlx", False, 0.6, {}, llm=llm)

    def test_profile_recommendations_and_instance_precedence(self):
        (self.root / "config.json").write_text(
            '{"model_type": "qwen3", "vocab_size": 100}', "utf-8",
        )
        (self.root / "chat_template.jinja").write_text(
            "{% if enable_thinking %}<think>{% else %}Answer{% endif %}",
            "utf-8",
        )
        settings = GenerationSettings().updated({"top_k": 9})
        preview = inspect_llm_settings(
            self.model, "mlx", True, 1., {"top_p": 0.7},
            instance_settings=settings,
        )
        rows = {r["name"]: r for r in preview["parameters"]}
        self.assertEqual(preview["thinking_capability"], "controllable")
        self.assertTrue(preview["implementation"].endswith(".Qwen3LLM"))
        self.assertEqual(rows["top_p"]["inherited"], 0.95)
        self.assertEqual(rows["top_p"]["recommendation_source"],
                         "family_profile")
        self.assertEqual(rows["top_p"]["effective"], 0.7)
        self.assertEqual(rows["top_p"]["source"], "project_override")
        self.assertEqual(rows["top_k"]["effective"], "9")
        self.assertEqual(rows["top_k"]["source"], "instance")

    def test_loaded_preview_matches_generation(self):
        llm = fake_llm(model_id=self.model, backend="torch", top_k=9)
        self.addCleanup(llm.close)
        project = initialize_project(self.root / "project", "code")
        chat = ChatSession(llm)
        chat.bind_project_generation(project.root,
                                     project.profile.answer_settings())
        values = {"top_p": 0.8, "native_temperature": 0.7, "seed": 42}
        write_llm_overrides(project.root, self.model, "torch", False, values)
        preview = inspect_llm_settings(
            self.model, "torch", False, 0.2, values, llm=llm,
            instance_settings=chat.settings,
        )
        rows = {r["name"]: r for r in preview["parameters"]}
        with mock_generation(chat):
            result = chat.generate([{"role": "user", "content": "Hi"}])
        resolved = result.resolved_settings.to_dict()
        self.assertTrue(preview["loaded"])
        for key in values.keys() | {"top_k"}:
            native = "temperature" if key == "native_temperature" else key
            actual = resolved[native]
            self.assertEqual(rows[key]["effective"],
                             str(actual) if type(actual) is int else actual)

    def test_stale_record_and_other_modes_are_independent(self):
        project = initialize_project(self.root / "project", "code")
        key = (project.root, self.model, "mlx", False)
        revision = override_revision({})
        write_llm_overrides(*key[:-1], True, {"seed": 9})
        write_llm_overrides(*key, {"top_p": 0.0},
                            expected_revision=revision)
        with self.assertRaisesRegex(ValueError, "Refresh"):
            write_llm_overrides(*key, {}, expected_revision=revision)
        self.assertEqual(read_llm_overrides(*key), {"top_p": 0.0})
        write_llm_overrides(
            *key, {}, expected_revision=override_revision({"top_p": 0.0}),
        )
        self.assertEqual(read_llm_overrides(*key), {})
        self.assertEqual(read_llm_overrides(*key[:-1], True), {"seed": 9})

    def test_saved_unsupported_value_can_be_retained_or_removed(self):
        project = initialize_project(self.root / "project", "code")
        key = (project.root, self.model, "mlx", False)
        (project.root / "llm_settings.json").write_text(json.dumps({
            self.model: {"mlx": {"nonthinking": {"legacy": True}}},
        }), "utf-8")
        with self.assertRaises(ValueError):
            write_llm_overrides(*key, {"legacy": 1})
        write_llm_overrides(*key, {"legacy": True, "seed": 42})
        self.assertEqual(read_llm_overrides(*key), {
            "legacy": True, "seed": 42,
        })
        write_llm_overrides(*key, {"seed": 42})
        self.assertEqual(read_llm_overrides(*key), {"seed": 42})
