"""Verify Torch generation return forms and native token suppression.

Mock-based checks exercise the adapter without optional dependencies. Native
CPU tests use a miniature model constructed locally from configuration, with
no model downloads.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from collections import OrderedDict
from contextlib import nullcontext
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from kilin.llm import GenerationSettings, _backends
from kilin.llm._backends import (
    BackendResult, BackendRuntime, CallState, TorchBackend, load_backend,
)
from kilin.trace_logging import (
    NullTraceLogger, TRACE_EVENT_LLM_CALL_OUTPUT_TOKENS,
)
from tests.kilin._llm_fakes import fake_chat as _session


class TestTorchBackendReturns(unittest.TestCase):
    def setUp(self):
        self.runtime = TorchBackend("example/model")
        self.runtime.device = "cpu"
        self.runtime.model = Mock()
        self.runtime.model.generation_config = SimpleNamespace(
            eos_token_id=99, suppress_tokens=None,
        )
        self.runtime.tokenizer = Mock(eos_token_id=99)
        self.runtime.tokenizer.decode.return_value = "Answer"
        self.torch = Mock()
        self.torch.inference_mode.return_value = nullcontext()
        self.settings = GenerationSettings(temperature=0, max_new_tokens=2)
        self.sequences = MagicMock()
        self.sequences.__getitem__.return_value.tolist.return_value = [7, 99]
        self.runtime.model.generate.return_value = self.sequences
        importer = patch("kilin.llm._backends.import_module",
                         return_value=self.torch)
        importer.start()
        self.addCleanup(importer.stop)

    def test_tensor_and_structured_results_preserve_output_contract(self):
        for structured in (False, True):
            with self.subTest(structured=structured):
                config = self.runtime.model.generation_config
                config.return_dict_in_generate = structured
                config.output_scores = structured
                self.sequences.reset_mock()
                self.runtime.model.generate.reset_mock()
                self.runtime.tokenizer.decode.reset_mock()
                output = self.sequences
                if structured:
                    # Transformers ModelOutput is an ordered mapping.
                    output = OrderedDict(sequences=self.sequences,
                                         scores=(object(),))
                self.runtime.model.generate.return_value = output
                trace = Mock(include_token_ids=True)
                trace.artifact.return_value = {"artifact": "output-ids"}
                usage, callback = Mock(), Mock()
                result = self.runtime.generate(
                    [4, 5], self.settings,
                    CallState(trace, trace_turn_id="turn-1",
                              usage_callback=usage, token_callback=callback),
                )
                self.assertEqual(result, BackendResult(
                    "Answer", "stop", 2, "generated_token_ids",
                ))
                self.sequences.__getitem__.assert_called_once_with(
                    (0, slice(2, None)),
                )
                self.runtime.tokenizer.decode.assert_called_once_with(
                    [7, 99], skip_special_tokens=True,
                )
                usage.assert_called_once_with(0, 2)
                callback.assert_called_once_with("Answer")
                trace.artifact.assert_called_once_with(
                    "turn-1-output-token-ids", [7, 99],
                )
                trace.emit.assert_called_once_with(
                    TRACE_EVENT_LLM_CALL_OUTPUT_TOKENS, component="chat",
                    data={
                        "input_token_count": 2, "output_token_count": 2,
                        "generated_token_count": 2,
                        "output_token_count_source": "generated_token_ids",
                        "output_token_count_complete": True,
                        "output_token_ids_observed_count": 2,
                        "output_token_ids_complete": True,
                        "output_token_ids_artifact": {
                            "artifact": "output-ids",
                        },
                    }, turn_id="turn-1",
                )
                options = self.runtime.model.generate.call_args.kwargs
                self.assertNotIn("return_dict_in_generate", options)
                self.assertNotIn("output_scores", options)
                self.assertNotIn("generation_config", options)
                self.assertIs(self.runtime.model.generation_config, config)
                self.assertEqual(config.return_dict_in_generate, structured)
                self.assertEqual(config.output_scores, structured)

    def test_suppression_combines_ids_without_mutating_native_list(self):
        cases = (
            (None, (3, 4), [3, 4]),
            ([], (3, 4), [3, 4]),
            ([8, 1], (3, 4), [8, 1, 3, 4]),
            ([8, 1, 8], (1, 3, 3), [8, 1, 3]),
            ([8, 1], (8, 1), [8, 1]),
        )
        config = self.runtime.model.generation_config
        for native, blocked, expected in cases:
            with self.subTest(native=native, blocked=blocked):
                original = None if native is None else native.copy()
                config.suppress_tokens = native
                self.runtime.generate(
                    [4, 5], self.settings,
                    CallState(NullTraceLogger(), blocked_token_ids=blocked),
                )
                options = self.runtime.model.generate.call_args.kwargs
                self.assertEqual(options["suppress_tokens"], expected)
                self.assertIsNot(options["suppress_tokens"], native)
                self.assertIs(self.runtime.model.generation_config, config)
                self.assertIs(config.suppress_tokens, native)
                self.assertEqual(config.suppress_tokens, original)
                # A subsequent unmasked call must inherit native options.
                self.runtime.generate(
                    [4, 5], self.settings, CallState(NullTraceLogger()),
                )
                options = self.runtime.model.generate.call_args.kwargs
                self.assertNotIn("suppress_tokens", options)
                self.assertIs(config.suppress_tokens, native)
                self.assertEqual(config.suppress_tokens, original)

    def test_token_ids_are_traced_only_if_they_are_wanted(self):
        trace = Mock(include_token_ids=False)
        self.runtime.generate([4, 5], self.settings, CallState(trace))
        trace.artifact.assert_not_called()
        [event] = trace.emit.call_args_list
        self.assertEqual(event.kwargs["data"], {
            "input_token_count": 2, "output_token_count": 2,
            "generated_token_count": 2,
            "output_token_count_source": "generated_token_ids",
            "output_token_count_complete": True,
        })

    def test_failure_before_the_first_token_has_no_result(self):
        self.runtime.model.generate.side_effect = RuntimeError("native")
        call = CallState(NullTraceLogger(), stop_requested=lambda: False)
        with self.assertRaisesRegex(RuntimeError, "native"):
            self.runtime.generate([4, 5], self.settings, call)
        self.assertIsNone(call.observation.result)

    def test_adapter_and_identity_are_required(self):
        with self.assertRaises(NotImplementedError):
            BackendRuntime("example/model", "other").generate(
                [4], self.settings, CallState(NullTraceLogger()))
        for model_id, backend, message in (
            ("", "torch", "Enter a Hugging Face"),
            (None, "torch", "Enter a Hugging Face"),
            ("example/model", "auto", "Select the mlx or torch"),
        ):
            with self.subTest(model_id=model_id, backend=backend):
                with self.assertRaisesRegex(ValueError, message):
                    load_backend(model_id, backend)

    def test_suppression_with_missing_native_field(self):
        config = self.runtime.model.generation_config
        del config.suppress_tokens
        self.runtime.generate(
            [4, 5], self.settings,
            CallState(NullTraceLogger(), blocked_token_ids=(3, 4)),
        )
        options = self.runtime.model.generate.call_args.kwargs
        self.assertEqual(options["suppress_tokens"], [3, 4])
        self.assertFalse(hasattr(config, "suppress_tokens"))


@unittest.skipUnless(
    all(find_spec(name) is not None for name in ("torch", "transformers")),
    "Native Torch generation requires Torch and Transformers.",
)
class TestNativeTorchBackend(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel

        config = GPT2Config(
            vocab_size=16, n_positions=32, n_embd=8, n_layer=1, n_head=1,
            bos_token_id=1, eos_token_id=2, pad_token_id=2,
        )
        # Zero weights make greedy CPU selection deterministic; construction
        # must not perturb random state used by other tests.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            model = GPT2LMHeadModel(config).to("cpu").eval()
            for parameter in model.parameters():
                parameter.zero_()
        self.runtime = TorchBackend("test/tiny-gpt2")
        self.runtime.model = model
        self.runtime.device = "cpu"
        self.runtime.tokenizer = Mock(eos_token_id=2)
        self.runtime.tokenizer.decode.side_effect = (
            lambda ids, **kwargs: " ".join(map(str, ids))
        )
        self.settings = GenerationSettings(temperature=0, max_new_tokens=2)

    def test_native_structured_return_matches_tensor_return(self):
        config = self.runtime.model.generation_config
        config.return_dict_in_generate = False
        state = CallState(NullTraceLogger())
        ordinary = self.runtime.generate([3, 4], self.settings, state)
        self.assertEqual(ordinary, BackendResult(
            "0 0", "length", 2, "generated_token_ids",
        ))
        config.return_dict_in_generate = True
        config.output_scores = True
        structured = self.runtime.generate([3, 4], self.settings, state)
        self.assertEqual(structured, ordinary)
        self.assertTrue(config.return_dict_in_generate)
        self.assertTrue(config.output_scores)

    def test_native_and_call_suppression_both_affect_cpu_generation(self):
        config = self.runtime.model.generation_config
        native = [0]
        config.suppress_tokens = native
        unmasked = CallState(NullTraceLogger())
        before = self.runtime.generate([3, 4], self.settings, unmasked)
        self.assertEqual(before.text, "1 1")
        for blocked, expected in (((3,), "1 1"), ((0, 1, 2), "3 3")):
            with self.subTest(blocked=blocked):
                result = self.runtime.generate(
                    [3, 4], self.settings,
                    CallState(NullTraceLogger(), blocked_token_ids=blocked),
                )
                self.assertEqual(result.text, expected)
                self.assertEqual(result.output_token_count, 2)
        after = self.runtime.generate([3, 4], self.settings, unmasked)
        self.assertEqual(after, before)
        self.assertIs(config.suppress_tokens, native)
        self.assertEqual(config.suppress_tokens, [0])


class TestCleanup(unittest.TestCase):
    """Release the memory of the device that a model used."""

    def test_device_specific_cleanup(self) -> None:
        """Clear caches only for supported accelerator devices."""

        for backend, device, method in (
            ("torch", "cpu", None),
            ("torch", "cuda", "cuda.empty_cache"),
            ("torch", "mps", "mps.empty_cache"),
            ("mlx", "metal", "clear_cache"),
        ):
            with self.subTest(backend=backend, device=device):
                session = _session(backend=backend, native_cleanup=True)
                session.llm._runtime.device = device
                backend_module = Mock()
                with (
                    patch.object(
                        _backends, "import_module", return_value=backend_module
                    ) as imported,
                    patch.object(_backends.gc, "collect"),
                ):
                    session.close()
                    session.llm.close()
                if method is None:
                    imported.assert_not_called()
                else:
                    imported.assert_called_once_with(
                        "mlx.core" if backend == "mlx" else "torch"
                    )
                    target = backend_module
                    for part in method.split("."):
                        target = getattr(target, part)
                    target.assert_called_once_with()
