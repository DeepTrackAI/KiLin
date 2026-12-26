"""Verify the recommended settings of the known model families.

The metadata is written or given by the tests; no weights are loaded.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from kilin.chat import ChatSession
from kilin.llm import (
    GenericLLM, LLMRegistry, ModelSignature, Qwen3LLM, Qwen38LLM,
    create_llm, describe_llm,
)
from kilin.llm._profiles import cached_chat_template, thinking_switch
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

    def test_template_shows_whether_thinking_can_be_switched(self):
        for template, switch in (
            (_TEMPLATE, True), ("{{ messages[0].content }}", False),
            (None, None), ("", None), ("{% if", None),
            ("{{ raise_exception('No system message.') }}", None),
            ("{{ strftime_now('%Y') }}{{ enable_thinking | tojson }}", True),
        ):
            with self.subTest(template=template):
                self.assertIs(thinking_switch(template), switch)

    def test_template_is_read_as_the_tokenizer_reads_it(self):
        named = [{"name": "tool_use", "template": "Tools"}, "damaged",
                 {"name": "default", "template": "Default"}]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(cached_chat_template(root), "")
            for name, content, template in (
                ("tokenizer_config.json", "[]", ""),
                ("tokenizer_config.json", "{", ""),
                ("tokenizer_config.json", {}, ""),
                ("tokenizer_config.json", {"chat_template": named[:2]}, ""),
                ("tokenizer_config.json", {"chat_template": named},
                 "Default"),
                ("tokenizer_config.json", {"chat_template": "Text"}, "Text"),
                ("chat_template.json", {"chat_template": "Own file"},
                 "Own file"),
                ("chat_template.jinja", "Jinja", "Jinja"),
            ):
                with self.subTest(name=name, content=content):
                    (root / name).write_text(
                        content if isinstance(content, str)
                        else json.dumps(content), "utf-8",
                    )
                    self.assertEqual(cached_chat_template(root), template)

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
