"""Build model-free LLM, conversation and trace test fixtures.

The shared fixtures exercise the production call boundary without importing a
native backend or loading weights. Individual tests replace backend generation
or tokenizer behavior to inspect the behavior they actually cover.

"""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from kilin.chat import ChatSession
from kilin.llm import GenericLLM
from kilin.llm._backends import BackendResult, MLXBackend, TorchBackend

__all__ = ["fake_llm", "fake_chat", "fake_torch", "mock_generation"]


def fake_llm(
    model_id: str = "group/model",
    *,
    backend: str = "torch",
    native_cleanup: bool = False,
    **settings,
) -> GenericLLM:
    """Create a loaded-looking LLM with three prompt tokens and no weights.

    Parameters
    ----------
    model_id: str, optional
        Model identifier used in metadata. Defaults to "group/model".
    backend: str, optional
        Backend whose adapter to exercise. Defaults to "torch".
    native_cleanup: bool, optional
        Exercise the real adapter close method. Defaults to False, clearing
        fake references without importing native cache-cleanup dependencies.
    **settings: object
        Configured generation preferences accepted by GenericLLM.

    Returns
    -------
    GenericLLM
        Runtime with replaceable fake model and tokenizer objects.

    """

    adapter = MLXBackend if backend == "mlx" else TorchBackend
    runtime = adapter(model_id=model_id)
    runtime.model = SimpleNamespace(
        config=SimpleNamespace(max_position_embeddings=32),
        args=SimpleNamespace(max_position_embeddings=32),
    )
    runtime.tokenizer = Mock()
    runtime.tokenizer.apply_chat_template.return_value = [4, 5, 6]
    runtime.device = "metal" if backend == "mlx" else "cpu"
    if not native_cleanup:

        def close() -> None:
            """Release fake resources without importing a native backend."""

            runtime.model = runtime.tokenizer = runtime.mlx_config = None
            runtime._cjk_token_ids = None

        runtime.close = Mock(side_effect=close)
    # Platform validation belongs to real loading; this fixture supplies every
    # runtime object itself and must exercise both adapters on any test host.
    with patch("kilin.llm._core.choose_backend", return_value=backend):
        return GenericLLM(
            model_id,
            backend=backend,
            _runtime=runtime,
            **settings,
        )


def fake_chat(**settings) -> ChatSession:
    """Create a real conversation borrowing a model-free LLM fixture.

    Parameters
    ----------
    **settings: object
        LLM preferences plus optional model_id, backend, system_prompt, and
        conversation trace values.

    Returns
    -------
    ChatSession
        Conversation with independent history and configured preferences.

    """

    prompt = settings.pop("system_prompt", None)
    trace = settings.pop("trace", None)
    return ChatSession(
        fake_llm(**settings),
        system_prompt=prompt,
        trace=trace,
    )


def fake_torch() -> SimpleNamespace:
    """Create the Torch functions that generation uses, for NumPy arrays.

    Returns
    -------
    SimpleNamespace
        Stand-in for the module, without devices or random states.

    """

    return SimpleNamespace(
        tensor=lambda value, **kwargs: np.array(value),
        ones_like=np.ones_like, long="long", inference_mode=nullcontext,
        full=lambda shape, value, **kwargs: np.full(shape, value),
        bool=np.bool_,
    )


def mock_generation(session, *, return_value="Answer", side_effect=None):
    """Patch backend generation while keeping the real LLM call boundary.

    Parameters
    ----------
    session: ChatSession
        Conversation whose borrowed runtime will be patched.
    return_value: object, optional
        Decoded output placed into a BackendResult. Defaults to "Answer".
        Invalid output values are retained for validation tests.
    side_effect: object, optional
        Exception, callable, or sequence of decoded outputs. Defaults to None.

    Returns
    -------
    object
        Standard mock patch context; its call arguments are the actual
        tokens, immutable settings, and call context passed to the backend.

    """

    if isinstance(side_effect, (list, tuple)):
        side_effect = [
            item if isinstance(item, BaseException) else BackendResult(item)
            for item in side_effect
        ]
    return patch.object(
        session.llm._runtime,
        "generate",
        return_value=(
            return_value
            if isinstance(return_value, BackendResult)
            else BackendResult(return_value)
        ),
        side_effect=side_effect,
    )


def _trace() -> Mock:
    """Return a trace spy with explicit privacy flags and reusable spans.

    Returns
    -------
    unittest.mock.Mock
        Trace-like recorder that does not retain prompt/output artifacts.

    """

    trace = Mock(enabled=True, include_content=False, include_token_ids=False)
    trace.new_id.side_effect = lambda prefix: f"id-{prefix}"
    trace.span.side_effect = lambda *args, **kwargs: nullcontext()
    return trace
