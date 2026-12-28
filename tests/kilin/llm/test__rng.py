"""Verify that a seed belongs to one call and leaves other states alone."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import unittest
from unittest.mock import MagicMock, Mock, call

from kilin.llm._rng import mlx_sampler, torch_rng


class TestMlxSampler(unittest.TestCase):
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

    def test_only_active_filters_are_applied(self):
        for name in ("top_p", "min_p", "top_k", None):
            with self.subTest(name=name):
                mx, sampling = Mock(), MagicMock()
                mx.random.split.return_value = ("next", "one")
                active = {"seed": 42} if name is None else {
                    "seed": 42, name: 0.5,
                }
                mlx_sampler(mx, sampling, 0.5, active)(MagicMock())
                self.assertEqual(
                    [entry[0] for entry in sampling.method_calls],
                    [] if name is None else [f"apply_{name}"],
                )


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

    def test_cpu_uses_no_accelerator(self):
        torch = MagicMock()
        with torch_rng(torch, "cpu", 42):
            generator = torch.random.default_generator
            generator.manual_seed.assert_called_once_with(42)
            torch.random.set_rng_state.assert_not_called()
        torch.random.set_rng_state.assert_called_once_with(
            torch.random.get_rng_state.return_value)
        self.assertEqual(torch.cuda.mock_calls + torch.mps.mock_calls, [])

    def test_accelerator_states_are_restored_after_error(self):
        for device in ("cuda:1", "cuda", "mps"):
            with self.subTest(device=device):
                torch = MagicMock()
                torch.device.return_value.index = (
                    1 if device == "cuda:1" else None
                )
                torch.cuda.current_device.return_value = 1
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
