"""Verify the model settings that a project saves for each model.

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
    GenericLLM, read_llm_overrides, read_llm_settings, write_llm_overrides,
)
from kilin.llm._preferences import initialize_llm_settings
from kilin.project import initialize_project
from tests.kilin._llm_fakes import fake_llm, mock_generation

_MESSAGES = [{"role": "user", "content": "Question"}]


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
