"""Load models with both backends, and release them if that fails.

The functions of PyTorch, Transformers and MLX are replaced, so nothing is
downloaded or loaded.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from kilin.llm import GenericLLM, _backends, _core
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

    def test_mlx_loads_a_cached_or_local_model_without_a_download(self):
        mlx_lm = Mock()
        mlx_lm.load.return_value = (self.model, self.tokenizer, {})
        modules = {"mlx.core": Mock(), "mlx_lm": mlx_lm}
        cached = str(Path("cache") / "snapshot")
        with TemporaryDirectory() as folder, patch(
            "kilin.llm._backends.import_module",
            side_effect=modules.__getitem__,
        ), patch(
            "kilin.llm._backends.cached_model_snapshot",
            return_value=Path(cached),
        ) as snapshot:
            for model, allow_download, revision, source, loaded in (
                ("group/model", False, "main", cached, None),
                (folder, True, "main", folder, "main"),
            ):
                with self.subTest(source=source):
                    runtime = load_backend(
                        model, "mlx", revision=revision, trace=self.trace,
                        allow_download=allow_download,
                    )
                    self.assertEqual(runtime.model_source, source)
                    self.assertEqual(mlx_lm.load.call_args.args, (source,))
                    self.assertEqual(
                        mlx_lm.load.call_args.kwargs["revision"], loaded,
                    )
        snapshot.assert_called_once_with("group/model", revision="main")


class TestChatModelLoading(unittest.TestCase):
    """Test source resolution and lazy backend loading using fake modules."""

    @staticmethod
    def _torch_dependencies() -> tuple[Mock, Mock, Mock, Mock]:
        """Provide minimal PyTorch and Transformers loader interfaces."""

        torch = Mock()
        torch.cuda.is_available.return_value = False
        torch.backends.mps.is_available.return_value = False
        transformers = Mock()
        model = Mock()
        tokenizer = Mock()
        transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
        transformers.AutoModelForCausalLM.from_pretrained.return_value = model
        return torch, transformers, model, tokenizer

    def test_torch_loads_remote_identifier_with_requested_revision(
        self,
    ) -> None:
        """Forward model source and online options to both loaders."""

        torch, transformers, model, tokenizer = self._torch_dependencies()
        modules = {"torch": torch, "transformers": transformers}
        with (
            patch.object(_backends, "import_module", side_effect=modules.get),
            patch.object(
                _backends, "torch_device", return_value="cpu"
            ) as device,
        ):
            session = GenericLLM(
                "group/model",
                backend="torch",
                revision="main",
            )

        arguments = {
            "local_files_only": False,
            "revision": "main",
            "trust_remote_code": False,
        }
        transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
            "group/model", **arguments
        )
        model_loader = transformers.AutoModelForCausalLM.from_pretrained
        model_loader.assert_called_once_with(
            "group/model", dtype="auto", **arguments
        )
        device.assert_called_once_with(False, False)
        model.to.assert_called_once_with("cpu")
        model.eval.assert_called_once_with()
        self.assertIs(session._runtime.model, model)
        self.assertIs(session._runtime.tokenizer, tokenizer)
        self.assertEqual(session.model_source, "group/model")
        self.assertEqual(session.device, "cpu")

    def test_torch_resolves_cached_model_when_offline(self) -> None:
        """Resolve a Hub ID locally and remove its revision from loaders."""

        torch, transformers, _, _ = self._torch_dependencies()
        modules = {"torch": torch, "transformers": transformers}
        source = Path("/cache/snapshots/revision")
        with (
            patch.object(_backends, "import_module", side_effect=modules.get),
            patch.object(
                _backends, "cached_model_snapshot", return_value=source
            ) as snapshot,
        ):
            session = GenericLLM(
                "group/model",
                backend="torch",
                allow_download=False,
                revision="commit",
            )

        snapshot.assert_called_once_with("group/model", revision="commit")
        self.assertEqual(session.model_source, str(source))
        for loader in (
            transformers.AutoTokenizer.from_pretrained,
            transformers.AutoModelForCausalLM.from_pretrained,
        ):
            self.assertEqual(loader.call_args.args, (str(source),))
            self.assertTrue(loader.call_args.kwargs["local_files_only"])
            self.assertIsNone(loader.call_args.kwargs["revision"])
            self.assertFalse(loader.call_args.kwargs["trust_remote_code"])

    def test_local_directory_does_not_resolve_hub_snapshot(self) -> None:
        """Use a local directory directly even in offline mode."""

        torch, transformers, _, _ = self._torch_dependencies()
        modules = {"torch": torch, "transformers": transformers}
        with TemporaryDirectory() as directory:
            with (
                patch.object(
                    _backends, "import_module", side_effect=modules.get
                ),
                patch.object(_backends, "cached_model_snapshot") as snapshot,
            ):
                session = GenericLLM(
                    directory,
                    backend="torch",
                    allow_download=False,
                    revision="main",
                )
            snapshot.assert_not_called()
            self.assertEqual(session.model_source, directory)
            self.assertEqual(
                transformers.AutoTokenizer.from_pretrained.call_args.args,
                (directory,),
            )

    def test_mlx_loads_model_after_metal_check(self) -> None:
        """Load the MLX model lazily and report its Metal device."""

        mx = Mock()
        mx.metal.is_available.return_value = True
        mlx_lm = Mock()
        model, tokenizer = Mock(), Mock()
        config = {"max_position_embeddings": 64}
        mlx_lm.load.return_value = (model, tokenizer, config)
        utils = Mock()
        utils._download.return_value = Path("/cache/snapshots/" + "a" * 40)
        modules = {"mlx.core": mx, "mlx_lm": mlx_lm, "mlx_lm.utils": utils}
        with (
            patch.object(_core, "choose_backend", return_value="mlx"),
            patch.object(_backends, "import_module", side_effect=modules.get),
        ):
            session = GenericLLM("group/model", backend="mlx")

        mx.metal.is_available.assert_called_once_with()
        utils._download.assert_called_once_with("group/model", revision=None)
        mlx_lm.load.assert_called_once_with(
            str(utils._download.return_value),
            tokenizer_config={"trust_remote_code": False},
            return_config=True,
            revision=None,
        )
        self.assertEqual(session.device, "metal")
        self.assertEqual(session.signature.resolved_revision, "a" * 40)
        self.assertIs(session._runtime.model, model)
        self.assertIs(session._runtime.tokenizer, tokenizer)
        self.assertIs(session._runtime.mlx_config, config)
        self.assertEqual(session._runtime.remaining_context(3), 61)

    def test_mlx_rejects_unavailable_metal_before_loading(self) -> None:
        """Fail explicitly without calling the model loader."""

        mx = Mock()
        mx.metal.is_available.return_value = False
        mlx_lm = Mock()
        modules = {"mlx.core": mx, "mlx_lm": mlx_lm}
        with (
            patch.object(_core, "choose_backend", return_value="mlx"),
            patch.object(_backends, "import_module", side_effect=modules.get),
        ):
            with self.assertRaisesRegex(RuntimeError, "Metal"):
                GenericLLM("group/model", backend="mlx")
        mlx_lm.load.assert_not_called()

    def test_missing_backend_dependency_propagates(self) -> None:
        """Do not suppress errors importing a selected model backend."""

        with patch.object(
            _backends,
            "import_module",
            side_effect=ModuleNotFoundError("torch"),
        ):
            with self.assertRaises(ModuleNotFoundError):
                GenericLLM("group/model", backend="torch")


if __name__ == "__main__":
    unittest.main()
