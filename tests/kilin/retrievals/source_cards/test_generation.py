"""Verify independent and lazy source-card model generation.

A deterministic LLM substitute exercises model reuse, validated complete
replies, failure propagation, and release without loading real model weights.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin._model_completion import IncompleteModelResponse
from kilin.llm._backends import BackendResult
from kilin.model_settings import default_source_card_generation_settings
from kilin.retrievals.source_cards.generation import SourceCardGenerator
from tests.kilin._llm_fakes import fake_llm


class FakeLLM:
    instances = []
    response = '{"title": "Example"}'
    finish = "stop"

    def __init__(self, model_id, **kwargs):
        self.model_id = model_id
        self.options = kwargs
        self.thinking = kwargs["thinking"]
        self.temperature = kwargs["temperature"]
        self.max_new_tokens = kwargs["max_new_tokens"]
        self.closed = False
        self.close_count = 0
        self.prompts = []
        self.instances.append(self)

    def generate(self, messages, **options):
        """Record independent messages and use configured model settings."""

        options["max_new_tokens"] = self.max_new_tokens
        self.prompts.append((
            messages[-1]["content"], options, messages[:-1],
        ))
        return SimpleNamespace(
            text=self.response, finish_reason=self.finish,
            prompt_opens_thinking=False,
        )

    def close(self):
        self.closed = True
        self.close_count += 1


class TestSourceCardGenerator(unittest.TestCase):

    def setUp(self):
        FakeLLM.instances.clear()
        FakeLLM.response = '{"title": "Example"}'
        FakeLLM.finish = "stop"
        self.settings = default_source_card_generation_settings("torch")

    def new_generator(self, *, seed=None, **changes):
        return SourceCardGenerator(
            replace(self.settings, **changes), backend="torch",
            allow_download=False, llm_factory=FakeLLM, seed=seed,
        )

    def test_lazy_generation_reuses_session_and_closes_on_exit(self):
        with self.new_generator() as generator:
            self.assertEqual(len(FakeLLM.instances), 0)
            self.assertEqual(
                generator.generate("Summarize.", "First source."),
                FakeLLM.response,
            )
            self.assertEqual(
                generator.generate("Summarize.", "Second source."),
                FakeLLM.response,
            )
            self.assertEqual(len(FakeLLM.instances), 1)
            session = FakeLLM.instances[0]
            self.assertFalse(session.options["allow_download"])
            self.assertFalse(session.options["block_unrequested_cjk"])
            self.assertEqual(session.model_id, self.settings.model_id)
            self.assertEqual(session.options["backend"], "torch")
            self.assertEqual(len(session.prompts), 2)
            self.assertEqual(
                session.prompts[0][2],
                [{"role": "system", "content": "Summarize."}],
            )
            self.assertEqual(
                session.prompts[1][2],
                [{"role": "system", "content": "Summarize."}],
            )
            self.assertEqual(
                session.prompts[0][1]["max_new_tokens"], 1200
            )
            self.assertFalse(session.closed)
        self.assertTrue(session.closed)
        generator.close()
        self.assertEqual(session.close_count, 1)
        with self.assertRaises(RuntimeError):
            generator.generate("System", "Text")

    def test_configured_inference_parameters_are_inherited(self):
        with self.new_generator(
            thinking=True, temperature=0.4, max_new_tokens=512,
        ) as generator:
            generator.generate("System", "Text")
            session = FakeLLM.instances[0]
            self.assertTrue(session.thinking)
            self.assertEqual(session.temperature, 0.4)
            self.assertEqual(
                session.prompts[0][1]["max_new_tokens"], 512
            )
            self.assertTrue(session.prompts[0][1]["language_context"] == ())
            self.assertFalse(session.prompts[0][1]["inherit_sampling"])

    def test_sampled_cards_use_the_seed_of_the_project(self):
        """The same source gives the same card, whatever came before it."""

        for temperature, seed, settings in (
            (0.4, 42, {"seed": 42}), (0.4, 0, {"seed": 0}),
            (0.4, None, None), (0.0, 42, None),
        ):
            with self.subTest(temperature=temperature, seed=seed):
                FakeLLM.instances.clear()
                with self.new_generator(
                    temperature=temperature, seed=seed,
                ) as generator:
                    generator.generate("System", "First")
                    generator.generate("System", "Second")
                self.assertEqual(
                    [options["settings"] for _, options, _ in
                     FakeLLM.instances[0].prompts], [settings] * 2,
                )

    def test_seed_reaches_the_model_with_the_other_settings(self):
        """Only the seed is added to the settings of the cards."""

        llm = fake_llm(backend="mlx", temperature=0.4, max_new_tokens=512)
        generator = SourceCardGenerator(
            replace(self.settings, temperature=0.4, max_new_tokens=512),
            backend="mlx", allow_download=False,
            llm_factory=lambda *args, **options: llm, seed=42,
        )
        with patch.object(llm._runtime, "generate", return_value=(
            BackendResult("{}", "stop")
        )) as run:
            generator.generate("System", "Text")
        settings = run.call_args.args[1]
        self.assertEqual(settings.temperature, 0.4)
        self.assertEqual(settings.max_new_tokens, 512)
        self.assertEqual(dict(settings.sampling)["seed"], 42)

    def test_generation_strips_prompt_boundaries(self):
        """Preserve the former chat adapter's normalization of card input."""

        with self.new_generator() as generator:
            generator.generate("  Summarize.\n", "\nSource passages.  ")
            llm = FakeLLM.instances[0]
            self.assertEqual(llm.prompts[0][0], "Source passages.")
            self.assertEqual(llm.prompts[0][2], [
                {"role": "system", "content": "Summarize."},
            ])

    def test_incomplete_response_releases_session_on_failure(self):
        FakeLLM.response = "unfinished"
        FakeLLM.finish = "length"
        with self.assertRaises(IncompleteModelResponse):
            with self.new_generator() as generator:
                generator.generate("System", "Text")
        self.assertTrue(FakeLLM.instances[0].closed)
        self.assertEqual(FakeLLM.instances[0].close_count, 1)

    def test_constructor_and_missing_prompts_are_model_free(self):
        for backend, allow, factory in (
            ("auto", True, FakeLLM),
            ("invalid", True, FakeLLM),
            ("torch", "yes", FakeLLM),
            ("torch", False, "not callable"),
        ):
            with self.subTest(backend=backend, allow=allow):
                with self.assertRaises(ValueError):
                    SourceCardGenerator(
                        self.settings, backend=backend,
                        allow_download=allow, llm_factory=factory,
                    )
        with self.new_generator() as generator:
            for system, prompt in (("", "Text"), ("System", "")):
                with self.assertRaises(ValueError):
                    generator.generate(system, prompt)
        self.assertEqual(len(FakeLLM.instances), 0)

    def test_loading_error_never_falls_back_to_answer_model(self):
        factory = Mock(side_effect=RuntimeError("model unavailable"))
        generator = SourceCardGenerator(
            self.settings, backend="torch", allow_download=False,
            llm_factory=factory,
        )
        with self.assertRaisesRegex(RuntimeError, "model unavailable"):
            with generator:
                generator.generate("System", "Prompt")
        factory.assert_called_once()
        self.assertIsNone(generator._llm)
        self.assertTrue(generator._closed)

    def test_context_never_loads_unused_model(self):
        with self.new_generator():
            pass
        self.assertEqual(FakeLLM.instances, [])


if __name__ == "__main__":
    unittest.main()
