"""Exercise F2 native sampling resolution, translation, and RNG isolation.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import nullcontext
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, call, patch

from kilin.answering import side_reply
from kilin.chat import ChatSession
from kilin.llm import GenerationSettings, GenericLLM, create_llm
from kilin.llm._backends import (
    BackendResult, CallState, MLXBackend, TorchBackend,
    _inspect_native_sampling,
)
from kilin.llm._rng import mlx_sampler, torch_rng
from kilin.llm._sampling import active_sampling, defaults, normalize
from kilin.trace_logging import NullTraceLogger, TRACE_EVENT_LLM_CALL_INPUT
from tests.kilin._llm_fakes import fake_llm
from tests.kilin.llm.test__calls import _trace

_MESSAGES = [{"role": "user", "content": "Question"}]


class TestNativeValidation(unittest.TestCase):
    def test_schema_reports_backend_specific_native_values(self):
        for backend in ("mlx", "torch"):
            schema = {
                item.name: item
                for item in GenericLLM.parameter_schema(backend)
            }
            for key, value in defaults(backend).items():
                self.assertEqual(schema[key].default, value)
            self.assertEqual(schema["top_p"].maximum, 1)
            self.assertTrue(schema["seed"].nullable)
            self.assertEqual(schema["seed"].maximum, 2**63 - 1)
            self.assertEqual("presence_penalty" in schema, backend == "mlx")
            self.assertEqual(schema["repetition_penalty"].minimum_exclusive,
                             backend == "torch")

    def test_invalid_types_and_ranges_even_when_inactive(self):
        cases = (
            {"top_p": -0.1}, {"top_p": 1.1}, {"top_p": True},
            {"top_k": 1.0}, {"top_k": -1}, {"top_k": True},
            {"min_p": float("nan")}, {"repetition_penalty": float("inf")},
            {"repetition_penalty": -1}, {"seed": False}, {"seed": -1},
            {"seed": 2**63}, {"presence_context_size": 0},
            {"frequency_penalty": "1"}, {"unknown": 1},
        )
        for values in cases:
            with self.subTest(values=values), self.assertRaises(ValueError):
                normalize(values, "mlx")
        for values in ({"repetition_penalty": 0}, {"presence_penalty": 0}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                normalize(values, "torch")
        self.assertEqual(normalize({"repetition_penalty": 0}, "mlx"),
                         {"repetition_penalty": 0.0})
        self.assertEqual(normalize({"min_p": None}, "torch"), {"min_p": None})

    def test_unsupported_constructor_override_fails_before_loading(self):
        with patch("kilin.llm._registry.load_backend") as load:
            with self.assertRaisesRegex(ValueError, "presence_penalty"):
                create_llm(
                    "example/model", backend="torch", presence_penalty=0
                )
        load.assert_not_called()

    def test_immutable_sparse_overrides_and_vocabulary_validation(self):
        values = {"top_p": 0.9}
        settings = GenerationSettings(sampling=values)
        values["top_p"] = 0.5
        self.assertEqual(dict(settings.sampling), {"top_p": 0.9})
        updated = settings.updated({"seed": None})
        self.assertNotIn("seed", settings.to_dict())
        self.assertIn("seed", updated.to_dict())
        with self.assertRaises(FrozenInstanceError):
            updated.sampling = ()
        llm = fake_llm(backend="mlx", top_k=3)
        llm._runtime.model.args.vocab_size = 10
        with self.assertRaises(ValueError):
            llm.configure_generation({"top_k": 10, "temperature": 1})
        self.assertEqual(llm.settings.temperature, 0)
        self.assertEqual(llm.settings.to_dict()["top_k"], 3)
        with self.assertRaises(ValueError):
            llm.generate(_MESSAGES, settings={"top_k": 11})
        llm.close()

    def test_only_non_neutral_controls_are_active(self):
        values = {
            **defaults("mlx"), "top_p": 0.9, "top_k": 8, "min_p": 0.1,
            "repetition_penalty": 1.2, "repetition_context_size": 12,
            "presence_penalty": -0.1, "presence_context_size": 5,
            "frequency_penalty": 0.2, "frequency_context_size": 3,
            "seed": 0,
        }
        self.assertEqual(active_sampling(values, "mlx", 1),
                         {k: v for k, v in values.items()})
        self.assertEqual(active_sampling(values, "mlx", 0), {
            k: v for k, v in values.items()
            if k.endswith(("_penalty", "_context_size"))
        })
        self.assertEqual(active_sampling(defaults("mlx"), "mlx", 1), {})
        self.assertEqual(active_sampling(defaults("torch"), "torch", 1),
                         {"top_k": 50})


class TestModelRecommendations(unittest.TestCase):
    def test_only_valid_managed_recommendations_are_imported(self):
        runtime = MLXBackend("example/model")
        runtime.mlx_config = {"vocab_size": 32}
        with TemporaryDirectory() as path:
            (Path(path) / "generation_config.json").write_text(json.dumps({
                "top_p": 0.95, "top_k": 32, "min_p": -1,
                "presence_penalty": -0.25, "seed": 42,
                "temperature": 0.8, "max_new_tokens": 9000,
                "do_sample": True, "eos_token_id": [1, 2],
            }), encoding="utf-8")
            _inspect_native_sampling(runtime, path, False)
        self.assertEqual(runtime.native_sampling,
                         {"top_p": 0.95, "presence_penalty": -0.25})
        self.assertEqual(runtime.native_sampling_sources,
                         {"top_p": "model_native",
                          "presence_penalty": "model_native"})
        self.assertEqual(len(runtime.sampling_diagnostics), 2)

    def test_torch_retains_loaded_defaults_and_explicit_provenance(self):
        runtime = TorchBackend("example/model")
        runtime.model = SimpleNamespace(generation_config=SimpleNamespace(
            top_p=1., top_k=15, repetition_penalty=1.2, min_p=None,
            eos_token_id=[1, 2],
        ))
        with TemporaryDirectory() as path:
            (Path(path) / "generation_config.json").write_text(json.dumps({
                "top_p": 1., "repetition_penalty": -1,
                "frequency_penalty": 0.2,
            }), encoding="utf-8")
            _inspect_native_sampling(runtime, path, False)
        self.assertEqual(runtime.native_sampling, {"top_p": 1., "top_k": 15})
        self.assertEqual(runtime.native_sampling_sources,
                         {"top_p": "model_native", "top_k": "loaded_native"})
        self.assertEqual(len(runtime.sampling_diagnostics), 2)
        self.assertEqual(runtime.model.generation_config.eos_token_id, [1, 2])

    def test_exact_remote_revision_lookup_never_uses_default_branch(self):
        runtime = TorchBackend("example/model")
        runtime.resolved_revision = "a" * 40
        with TemporaryDirectory() as path:
            (Path(path) / "generation_config.json").write_text(
                '{"top_p": 0.7}', encoding="utf-8"
            )
            with patch("kilin.llm._backends.cached_model_snapshot",
                       return_value=Path(path)) as cached:
                _inspect_native_sampling(runtime, "example/model", True)
        cached.assert_called_once_with("example/model", revision="a" * 40)
        self.assertEqual(runtime.native_sampling, {"top_p": 0.7})

    def test_malformed_metadata_produces_diagnostic(self):
        runtime = MLXBackend("example/model")
        with TemporaryDirectory() as path:
            (Path(path) / "generation_config.json").write_text(
                "{broken", encoding="utf-8"
            )
            _inspect_native_sampling(runtime, path, False)
        self.assertFalse(runtime.native_sampling)
        self.assertIn("Cannot inspect", runtime.sampling_diagnostics[0])


class TestSamplingResolution(unittest.TestCase):
    def test_precedence_and_trace_distinguish_inactive_values(self):
        llm = fake_llm(backend="mlx", temperature=0.6, max_new_tokens=8,
                       top_k=7, presence_penalty=0.2, seed=42)
        llm._runtime.native_sampling = {"top_p": 0.9, "top_k": 20}
        llm._runtime.native_sampling_sources = {
            "top_p": "model_native", "top_k": "model_native",
        }
        trace = _trace()
        with patch.object(llm._runtime, "generate",
                          return_value=BackendResult("Answer")):
            result = llm.generate(_MESSAGES, trace=trace, settings={
                "temperature": 0, "top_p": 0.9,
            })
        resolved = result.resolved_settings.to_dict()
        self.assertEqual(resolved["top_p"], 0.9)
        self.assertEqual(resolved["top_k"], 7)
        self.assertEqual(resolved["seed"], 42)
        sources = dict(result.settings_sources)
        self.assertEqual(sources["top_p"], "call")
        self.assertEqual(sources["top_k"], "instance")
        self.assertEqual(sources["presence_context_size"], "backend_default")
        self.assertNotIn("top_p", dict(result.applied_settings))
        self.assertNotIn("seed", dict(result.applied_settings))
        self.assertEqual(
            dict(result.applied_settings)["presence_penalty"], 0.2
        )
        records = [item.kwargs["data"] for item in trace.emit.call_args_list
                   if item.args[0] == TRACE_EVENT_LLM_CALL_INPUT]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["resolved_generation"], resolved)
        self.assertEqual(
            records[0]["generation_provenance"]["sources"], sources
        )
        self.assertNotIn("top_p", llm.settings.to_dict())
        llm.close()

    def test_explicit_seed_none_overrides_without_mutating_instance(self):
        llm = fake_llm(temperature=0.6, seed=42)
        with patch.object(llm._runtime, "generate",
                          return_value=BackendResult("Answer")):
            result = llm.generate(_MESSAGES, settings={"seed": None})
        self.assertIsNone(result.resolved_settings.to_dict()["seed"])
        self.assertNotIn("seed", dict(result.applied_settings))
        self.assertEqual(llm.settings.to_dict()["seed"], 42)
        llm.close()

    def test_independent_calls_retain_only_f1_native_policy(self):
        for backend in ("mlx", "torch"):
            with self.subTest(backend=backend):
                llm = fake_llm(backend=backend, temperature=0.6,
                               max_new_tokens=12, top_p=0.8, seed=8,
                               repetition_penalty=1.3)
                llm._runtime.native_sampling = {"repetition_penalty": 1.1}
                llm._runtime.native_sampling_sources = {
                    "repetition_penalty": "model_native",
                }
                first, second = ChatSession(llm), ChatSession(llm)
                first.configure_generation({"temperature": 0.6})
                llm.configure_generation({"top_p": 0.3})
                with patch.object(llm._runtime, "generate",
                                  return_value=BackendResult("Answer")):
                    side_reply(first, "Classify", "Question",
                               max_new_tokens=4)
                    independent = first.last_result
                    side_reply(first, "Answer", "Question",
                               inherit_settings=True, max_new_tokens=4)
                    inherited = first.last_result
                    other = second.generate(_MESSAGES)
                self.assertEqual(independent.requested_settings.temperature, 0)
                self.assertIsNone(
                    independent.resolved_settings.to_dict()["seed"]
                )
                penalty = dict(independent.applied_settings).get(
                    "repetition_penalty"
                )
                self.assertEqual(penalty, 1.1 if backend == "torch" else None)
                self.assertEqual(
                    dict(inherited.applied_settings)["top_p"], 0.8
                )
                self.assertEqual(dict(inherited.applied_settings)["seed"], 8)
                self.assertEqual(
                    dict(inherited.settings_sources)["temperature"],
                    "conversation",
                )
                self.assertEqual(dict(other.settings_sources)["temperature"],
                                 "instance")
                first.close()
                second.close()
                llm.close()


class TestNativeTranslation(unittest.TestCase):
    def test_mlx_native_filters_penalties_and_language_processor_order(self):
        runtime = MLXBackend("example/model")
        lm, sampling, blocker = Mock(), Mock(), Mock()
        penalties = [Mock(), Mock(), Mock()]
        sampling.make_logits_processors.return_value = penalties
        lm.stream_generate.return_value = [SimpleNamespace(
            text="Answer", finish_reason="stop",
        )]
        modules = {"mlx_lm": lm, "mlx_lm.sample_utils": sampling}
        settings = GenerationSettings(
            temperature=0.6, max_new_tokens=8
        ).updated({
            "top_p": 0.9, "top_k": 8, "min_p": 0.1,
            "repetition_penalty": 1.1, "repetition_context_size": 12,
            "presence_penalty": 0.2, "presence_context_size": 4,
            "frequency_penalty": -0.1, "frequency_context_size": 6,
        })
        state = CallState(NullTraceLogger(), blocked_token_ids=(2,))
        with patch("kilin.llm._backends.import_module",
                   side_effect=modules.__getitem__), patch(
            "kilin.llm._backends._mlx_token_blocker", return_value=blocker,
        ):
            runtime.generate([1], settings, state)
            sampling.make_sampler.assert_called_once_with(
                temp=0.6, top_p=0.9, top_k=8, min_p=0.1,
            )
            sampling.make_logits_processors.assert_called_once_with(
                repetition_penalty=1.1, repetition_context_size=12,
                presence_penalty=0.2, presence_context_size=4,
                frequency_penalty=-0.1, frequency_context_size=6,
            )
            self.assertEqual(lm.stream_generate.call_args.kwargs[
                "logits_processors"], [*penalties, blocker])
            sampling.reset_mock()
            runtime.generate([1], settings.updated({"temperature": 0}), state)
            sampling.make_sampler.assert_called_once_with(temp=0)
            sampling.make_logits_processors.assert_called_once()

    def test_seeded_mlx_sampler_advances_local_key_with_native_filters(self):
        mx, sampling = Mock(), MagicMock()
        mx.random.key.return_value = "start"
        mx.random.split.side_effect = [("next", "one"), ("last", "two")]
        sampler = mlx_sampler(mx, sampling, 0.5, {
            "seed": 42, "top_p": 0.9, "min_p": 0.1, "top_k": 3,
        })
        logits = MagicMock()
        sampler(logits)
        sampler(logits)
        mx.random.key.assert_called_once_with(42)
        self.assertEqual(mx.random.split.call_args_list,
                         [call("start"), call("next")])
        self.assertEqual(
            [entry.kwargs["key"]
             for entry in mx.random.categorical.call_args_list],
            ["one", "two"],
        )
        self.assertEqual(sampling.method_calls[:3], [
            call.apply_top_p(logits, 0.9),
            call.apply_min_p(sampling.apply_top_p.return_value, 0.1, 1),
            call.apply_top_k(sampling.apply_min_p.return_value, 3),
        ])
        mx.random.seed.assert_not_called()

    def test_torch_managed_kwargs_preserve_native_model_configuration(self):
        runtime = TorchBackend("example/model")
        runtime.device = "cpu"
        runtime.tokenizer = Mock(eos_token_id=99)
        runtime.tokenizer.decode.return_value = "Answer"
        runtime.model = Mock()
        native = SimpleNamespace(eos_token_id=[99, 100], min_p=0.2,
                                 cache_implementation="dynamic")
        runtime.model.generation_config = native
        output = MagicMock()
        output.__getitem__.return_value.tolist.return_value = [99]
        runtime.model.generate.return_value = output
        torch = Mock()
        torch.inference_mode.return_value = nullcontext()
        settings = GenerationSettings(
            temperature=0.7, max_new_tokens=3
        ).updated({
            **defaults("torch"), "top_p": 0.9, "top_k": 8,
            "repetition_penalty": 1.1, "seed": 42,
        })
        state = CallState(NullTraceLogger())
        with (
            patch("kilin.llm._backends.import_module", return_value=torch),
            patch("kilin.llm._backends.torch_rng",
                  return_value=nullcontext()) as rng,
        ):
            runtime.generate([1], settings, state)
            options = runtime.model.generate.call_args.kwargs
            self.assertTrue(options["do_sample"])
            self.assertEqual(options["top_p"], 0.9)
            self.assertEqual(options["top_k"], 8)
            self.assertEqual(options["min_p"], 0.)
            self.assertEqual(options["repetition_penalty"], 1.1)
            self.assertNotIn("seed", options)
            self.assertNotIn("generation_config", options)
            rng.assert_called_once_with(torch, "cpu", 42)
            runtime.generate([1], settings.updated({"temperature": 0}), state)
            options = runtime.model.generate.call_args.kwargs
            self.assertFalse(options["do_sample"])
            self.assertEqual(options["top_p"], 1.)
            self.assertEqual(options["top_k"], 50)
            self.assertEqual(options["repetition_penalty"], 1.1)
            self.assertEqual(rng.call_args, call(torch, "cpu", None))
        self.assertIs(runtime.model.generation_config, native)
        self.assertEqual(native.min_p, 0.2)


class TestTorchRng(unittest.TestCase):
    def test_cpu_seed_reproducibility_and_state_restoration(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch unavailable")
        state = torch.random.get_rng_state().clone()
        with torch_rng(torch, "cpu", 42):
            first = torch.rand(5)
            following = torch.rand(5)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        with torch_rng(torch, "cpu", 42):
            self.assertTrue(torch.equal(first, torch.rand(5)))
            self.assertTrue(torch.equal(following, torch.rand(5)))
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            with torch_rng(torch, "cpu", 7):
                torch.rand(5)
                raise RuntimeError("cancelled")
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_unseeded_calls_skip_rng_and_reject_nested_calls(self):
        torch = Mock()
        with torch_rng(torch, "cpu", None):
            with self.assertRaisesRegex(RuntimeError, "Nested"):
                with torch_rng(torch, "cpu", None):
                    self.fail("Unexpected nested generation")
        self.assertEqual(torch.mock_calls, [])
        with torch_rng(torch, "cpu", None):
            pass

    def test_accelerator_states_are_restored_after_error(self):
        for device in ("cuda:1", "mps"):
            with self.subTest(device=device):
                torch = MagicMock()
                torch.device.return_value.index = 1
                torch.random.get_rng_state.return_value = "cpu-state"
                accelerator = (
                    torch.cuda if device.startswith("cuda") else torch.mps
                )
                accelerator.get_rng_state.return_value = "accelerator-state"
                with self.assertRaisesRegex(RuntimeError, "generation"):
                    with torch_rng(torch, device, 42):
                        raise RuntimeError("generation")
                cpu_generator = torch.random.default_generator
                cpu_generator.manual_seed.assert_called_once_with(42)
                torch.random.set_rng_state.assert_called_once_with("cpu-state")
                if device.startswith("cuda"):
                    accelerator.set_rng_state.assert_called_once_with(
                        "accelerator-state", 1,
                    )
                    generator = accelerator.default_generators[1]
                    generator.manual_seed.assert_called_once_with(42)
                else:
                    accelerator.set_rng_state.assert_called_once_with(
                        "accelerator-state"
                    )
                    accelerator.manual_seed.assert_called_once_with(42)


if __name__ == "__main__":
    unittest.main()
