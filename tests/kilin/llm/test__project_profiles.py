"""Verify model-aware generation and sparse project-local configuration.

These tests exercise actual configuration and persistence without loading
weights; adapter generation alone is substituted.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from kilin.chat import ChatSession
from kilin.llm import (
    GenericLLM, LLMRegistry, ModelSignature, Qwen3LLM, Qwen38LLM,
    create_llm, describe_llm, read_llm_overrides, read_llm_settings,
    write_llm_overrides,
)
from kilin.llm._preferences import initialize_llm_settings
from kilin.project import initialize_project
from tests.kilin._llm_fakes import fake_llm, mock_generation

_MESSAGES = [{"role": "user", "content": "Question"}]
_TEMPLATE = "{% if enable_thinking %}<think>{% else %}Answer{% endif %}"


class TestMetadataProfiles(TestCase):
    def test_metadata_selection_requires_architecture_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "chat_template.jinja").write_text(_TEMPLATE, "utf-8")
            for model, architecture, expected in (
                ("Qwen/Qwen3-8B", "qwen3", Qwen3LLM),
                ("vendor/Qwen3.8-27B-4bit", "qwen3_5", Qwen38LLM),
                ("vendor/Qwen3.5-27B", "qwen3_5", GenericLLM),
                ("vendor/Qwen3.8-27B", "unrelated", GenericLLM),
            ):
                with self.subTest(model=model):
                    (root / "config.json").write_text(json.dumps({
                        "model_type": architecture, "vocab_size": 100,
                    }), "utf-8")
                    (root / "generation_config.json").write_text(
                        '{"top_p": 0.9}', "utf-8",
                    )
                    with patch(
                        "kilin.llm._registry.cached_model_snapshot",
                        return_value=root,
                    ), patch("kilin.llm._registry.load_backend") as load:
                        info = describe_llm(model, backend="torch")
                    load.assert_not_called()
                    self.assertTrue(info.implementation.endswith(
                        "." + expected.__name__
                    ))
                    self.assertEqual(info.thinking_capability, "controllable")
                    self.assertEqual(dict(info.native_recommendations),
                                     {"top_p": 0.9})
                    if expected is not GenericLLM:
                        self.assertEqual(
                            info.recommended_thinking_temperature,
                            1.0 if expected is Qwen38LLM else 0.6,
                        )
                        self.assertEqual(
                            info.recommended_nonthinking_temperature, 0.7,
                        )
                        self.assertEqual(dict(info.thinking_recommendations)
                                         ["top_p"], 0.95)
                        self.assertEqual(
                            dict(info.nonthinking_recommendations)["top_p"],
                            0.8,
                        )
                        self.assertNotIn("presence_penalty", dict(
                            info.nonthinking_recommendations
                        ))

    def test_missing_metadata_falls_back_without_loading(self):
        with patch(
            "kilin.llm._registry.cached_model_snapshot",
            side_effect=FileNotFoundError,
        ), patch("kilin.llm._registry.load_backend") as load:
            info = describe_llm("vendor/Qwen3.8-27B", backend="torch")
        load.assert_not_called()
        self.assertTrue(info.implementation.endswith(".GenericLLM"))
        self.assertEqual(info.thinking_capability, "unknown")
        self.assertFalse(info.thinking_recommendations)
        self.assertTrue(info.parameters)

    def test_profile_precedence_and_independent_native_policy(self):
        class Exact(Qwen3LLM):
            @classmethod
            def model_recommendations(cls, signature, thinking):
                return {"top_p": 0.85, "top_k": 9}

        base = fake_llm(model_id="vendor/Qwen3-8B", temperature=0.6,
                        max_new_tokens=8)
        runtime = base._runtime
        runtime.model.config.model_type = "qwen3"
        runtime.tokenizer.chat_template = _TEMPLATE
        runtime.native_sampling = {"top_p": 0.7, "top_k": 12}
        runtime.native_sampling_sources = {
            key: "model_native" for key in runtime.native_sampling
        }
        registry = LLMRegistry()
        registry.register(Exact)
        with patch("kilin.llm._registry.load_backend", return_value=runtime):
            model = create_llm("vendor/Qwen3-8B", backend="torch",
                               registry=registry, temperature=0.6,
                               top_k=7, max_new_tokens=8)
        self.assertIsInstance(model, Exact)
        chat = ChatSession(model)
        with mock_generation(chat):
            result = chat.generate(_MESSAGES)
            values = result.resolved_settings.to_dict()
            self.assertEqual(values["top_p"], 0.85)
            self.assertEqual(values["top_k"], 7)
            self.assertEqual(dict(result.settings_sources)["top_p"],
                             "model_profile")
            result = chat.generate(_MESSAGES, inherit_sampling=False,
                                   temperature=0)
            self.assertEqual(result.resolved_settings.to_dict()["top_k"], 12)
            self.assertEqual(result.resolved_settings.to_dict()["top_p"], 0.7)
        model.close()

    def test_qwen38_supports_backend_specific_recommendations(self):
        signature = ModelSignature("vendor/Qwen3.8-27B", "mlx", "qwen3_5",
                                   chat_template=_TEMPLATE)
        self.assertTrue(Qwen38LLM.matches(signature))
        self.assertEqual(Qwen38LLM.recommended_parameters(signature, False)
                         ["presence_penalty"], 1.5)
        self.assertEqual(Qwen38LLM.recommended_parameters(signature, True)
                         ["presence_penalty"], 0.0)
        self.assertFalse(Qwen38LLM.recommended_parameters(
            ModelSignature(signature.model_id, "mlx", "qwen3_5"), True,
        ))


class TestProjectOverrides(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "project"
        self.project = initialize_project(self.root, "code")
        self.model = fake_llm(model_id="example/model", max_new_tokens=8)
        self.addCleanup(self.model.close)
        self.chat = ChatSession(self.model)
        self.chat.bind_project_generation(
            self.root, self.project.profile.answer_settings(),
        )

    def test_project_types_keep_nonthinking_and_default_to_auto(self):
        for name, temperature in (
            ("code", 0.2), ("literature", 0.3), ("reviewing", 0.2),
            ("writing", 0.6), ("grounded_brainstorming", 0.6),
            ("creative_brainstorming", 0.9),
        ):
            with self.subTest(name=name):
                project = initialize_project(self.root.parent / name, name)
                self.assertEqual(project.profile.answer_settings(), {
                    "temperature": temperature, "thinking_temperature": 1.,
                    "thinking": False, "max_new_tokens": None,
                })
        self.chat.configure_generation({"thinking": True})
        self.assertEqual(self.chat.temperature, 1.)
        self.chat.configure_generation({"temperature": 1.4})
        self.chat.configure_generation({"thinking": False})
        self.assertEqual(self.chat.temperature, 0.2)
        self.chat.configure_generation({"thinking": True})
        self.assertEqual(self.chat.temperature, 1.4)

    def test_sparse_identity_reset_and_same_value_events(self):
        trace = Mock()
        key = (self.root, self.model.model_id, "torch", False)
        write_llm_overrides(*key, {"top_p": 1., "seed": None}, trace=trace)
        write_llm_overrides(*key, {"top_p": 1., "seed": None}, trace=trace)
        trace.emit.assert_called_once()
        self.assertEqual(trace.emit.call_args.kwargs["data"]["before"], {})
        for identity in (
            (self.root, self.model.model_id, "torch", True),
            (self.root, self.model.model_id, "mlx", False),
            (self.root, "example/other", "torch", False),
        ):
            write_llm_overrides(*identity, {"top_k": 7})
        write_llm_overrides(*key, {}, trace=trace)
        self.assertEqual(read_llm_overrides(*key), {})
        self.assertEqual(len(read_llm_settings(self.root)), 2)
        self.assertEqual(read_llm_overrides(*identity), {"top_k": 7})
        self.assertEqual(trace.emit.call_count, 2)

    def test_mode_override_and_explicit_call_precedence(self):
        write_llm_overrides(self.root, self.model.model_id, "torch", True,
                            {"native_temperature": 0.7, "top_k": 5})
        with mock_generation(self.chat):
            result = self.chat.generate(_MESSAGES, thinking=True)
            self.assertEqual(result.resolved_settings.temperature, 0.7)
            self.assertEqual(result.resolved_settings.to_dict()["top_k"], 5)
            self.assertEqual(
                dict(result.project_configuration)["standard_temperature"],
                1.0,
            )
            self.assertEqual(dict(result.settings_sources)["temperature"],
                             "project_override")
            result = self.chat.generate(_MESSAGES, thinking=True,
                                        temperature=0, sampling={"top_k": 3})
            self.assertEqual(result.resolved_settings.temperature, 0)
            self.assertEqual(result.resolved_settings.to_dict()["top_k"], 3)
            self.assertEqual(dict(result.settings_sources)["top_k"], "call")
            result = self.chat.generate(_MESSAGES, thinking=True,
                                        native_temperature=1.5)
            self.assertEqual(result.resolved_settings.temperature, 1.5)
            result = self.chat.generate(_MESSAGES, thinking=True,
                                        inherit_sampling=False, temperature=0)
            self.assertNotEqual(result.resolved_settings.to_dict()["top_k"], 5)
            with self.assertRaises(ValueError):
                self.chat.generate(_MESSAGES, temperature=0,
                                   native_temperature=0)
        self.assertFalse(self.chat.thinking)
        self.assertEqual(self.chat.temperature, 0.2)

    def test_invalid_saved_values_fail_without_rewriting(self):
        model = fake_llm(model_id=self.model.model_id, backend="mlx")
        self.addCleanup(model.close)
        chat = ChatSession(model)
        chat.bind_project_generation(
            self.root, self.project.profile.answer_settings(),
        )
        key = (self.root, model.model_id, "mlx", False)
        write_llm_overrides(*key, {"top_k": 8})
        model._runtime.model.args.vocab_size = 4
        path = self.root / "llm_settings.json"
        before = path.read_bytes()
        with mock_generation(chat) as generate:
            with self.assertRaises(ValueError):
                chat.generate(_MESSAGES)
            generate.assert_not_called()
        self.assertEqual(path.read_bytes(), before)
        with self.assertRaises(ValueError):
            write_llm_overrides(*key, {"top_p": -1})
        self.assertEqual(path.read_bytes(), before)
        write_llm_overrides(*key, {})
        self.assertEqual(read_llm_overrides(*key), {})

    def test_unsupported_saved_value_remains_inspectable(self):
        path = self.root / "llm_settings.json"
        record = {self.model.model_id: {"torch": {"nonthinking": {
            "presence_penalty": 0.3, "top_p": 0.9,
        }}}}
        path.write_text(json.dumps(record), "utf-8")
        with mock_generation(self.chat):
            result = self.chat.generate(_MESSAGES)
        self.assertIn("Inactive unsupported saved override: presence_penalty",
                      dict(result.project_configuration)["diagnostics"])
        self.assertEqual(read_llm_settings(self.root), record)
        key = (self.root, self.model.model_id, "torch", False)
        write_llm_overrides(*key, {"presence_penalty": 0.3, "top_p": 0.8})
        with self.assertRaises(ValueError):
            write_llm_overrides(*key, {"presence_penalty": 0.4})
        write_llm_overrides(*key, {"top_p": 0.8})
        self.assertEqual(read_llm_overrides(*key), {"top_p": 0.8})

    def test_repeated_keys_are_refused(self):
        path = self.root / "llm_settings.json"
        path.write_text('{"a": {}, "a": {}}', "utf-8")
        with self.assertRaisesRegex(
            ValueError, "Repeated keys in llm_settings.json: 'a'"
        ):
            read_llm_settings(self.root)

    def test_initial_overrides_cannot_replace_existing_file(self):
        record = {self.model.model_id: {"torch": {"thinking": {"seed": 2}}}}
        initialize_llm_settings(self.root, record)
        self.assertEqual(read_llm_settings(self.root), record)
        with self.assertRaises(FileExistsError):
            initialize_llm_settings(self.root, record)
        self.assertEqual(read_llm_settings(self.root), record)

    def test_fixed_mode_selects_correct_temperature_without_edit(self):
        class AlwaysThinking(GenericLLM):
            thinking_capability = "always_thinking"

        with patch("kilin.llm._core.choose_backend", return_value="torch"):
            model = AlwaysThinking(self.model.model_id, backend="torch",
                                   _runtime=self.model._runtime)
        chat = ChatSession(model)
        chat.bind_project_generation(self.root,
                                     self.project.profile.answer_settings())
        with mock_generation(chat):
            result = chat.generate(_MESSAGES)
        self.assertEqual(result.resolved_settings.temperature, 1.0)
        self.assertTrue(dict(result.project_configuration)["sampling_mode"])
        self.assertFalse(chat.thinking)
