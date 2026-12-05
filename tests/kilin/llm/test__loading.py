"""Protect ownership when backend loading or its final trace fails.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin.llm._backends import TorchBackend, load_backend


class TestLoadingFailureCleanup(unittest.TestCase):
    """Verify resources are owned before post-load operations can fail."""

    def setUp(self):
        torch = Mock()
        torch.cuda.is_available.return_value = False
        torch.backends.mps.is_available.return_value = False
        transformers = Mock()
        self.model = Mock()
        self.model.config = SimpleNamespace(_commit_hash="a" * 40)
        self.tokenizer = Mock()
        transformers.AutoModelForCausalLM.from_pretrained.return_value = (
            self.model
        )
        transformers.AutoTokenizer.from_pretrained.return_value = (
            self.tokenizer
        )
        self.modules = {"torch": torch, "transformers": transformers}
        self.trace = Mock()
        self.trace.span.side_effect = lambda *args, **kwargs: nullcontext()

    def test_post_load_trace_failure_closes_loaded_model(self):
        self.trace.emit.side_effect = OSError("trace write failed")
        original_close = TorchBackend.close
        with (
            patch(
                "kilin.llm._backends.import_module",
                side_effect=self.modules.__getitem__,
            ),
            patch.object(
                TorchBackend, "close", autospec=True,
                side_effect=original_close,
            ) as close,
        ):
            with self.assertRaisesRegex(OSError, "trace write failed"):
                load_backend("group/model", "torch", trace=self.trace)
        close.assert_called_once()
        self.assertTrue(close.call_args.args[0].closed)
        self.model.to.assert_called_once_with("cpu")
        self.model.eval.assert_called_once()

    def test_model_initialization_failure_closes_allocated_resources(self):
        self.model.eval.side_effect = RuntimeError("evaluation setup failed")
        original_close = TorchBackend.close
        with (
            patch(
                "kilin.llm._backends.import_module",
                side_effect=self.modules.__getitem__,
            ),
            patch.object(
                TorchBackend, "close", autospec=True,
                side_effect=original_close,
            ) as close,
        ):
            with self.assertRaisesRegex(RuntimeError, "evaluation setup"):
                load_backend("group/model", "torch", trace=self.trace)
        close.assert_called_once()
        self.assertTrue(close.call_args.args[0].closed)

    def test_cleanup_failure_preserves_original_error_and_adds_a_note(self):
        self.trace.emit.side_effect = OSError("trace write failed")
        with (
            patch(
                "kilin.llm._backends.import_module",
                side_effect=self.modules.__getitem__,
            ),
            patch.object(
                TorchBackend, "close", side_effect=RuntimeError("cleanup")
            ),
        ):
            with self.assertRaisesRegex(
                OSError, "trace write failed"
            ) as error:
                load_backend("group/model", "torch", trace=self.trace)
        self.assertTrue(
            any("cleanup" in note for note in error.exception.__notes__)
        )

    def test_resolved_revision_comes_from_loaded_metadata(self):
        with patch(
            "kilin.llm._backends.import_module",
            side_effect=self.modules.__getitem__,
        ):
            runtime = load_backend(
                "group/model", "torch", revision="main", trace=self.trace
            )
        self.assertEqual(runtime.requested_revision, "main")
        self.assertEqual(runtime.resolved_revision, "a" * 40)
        self.assertEqual(runtime.signature.resolved_revision, "a" * 40)


if __name__ == "__main__":
    unittest.main()
