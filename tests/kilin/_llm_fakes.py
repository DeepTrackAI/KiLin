"""Build model-free LLM, conversation and trace test fixtures.

The shared fixtures exercise the production call boundary without importing a
native backend or loading weights. Individual tests replace backend generation
or tokenizer behavior to inspect the behavior they actually cover.

"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from kilin.chat import ChatSession
from kilin.llm import GenericLLM
from kilin.llm._backends import (
    BackendResult, CallState, MLXBackend, TorchBackend,
)

__all__ = [
    "assert_generation_call", "blocked_tokens", "fake_chat", "fake_cjk_chat",
    "fake_llm", "fake_torch", "mixed_tokenizer", "mock_generation",
    "run_backend", "set_backend",
    "torch_inputs",
]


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


def fake_cjk_chat(**settings: object) -> ChatSession:
    """Create a conversation with one suppressible CJK vocabulary token.

    Parameters
    ----------
    **settings: object
        Settings passed to ``fake_chat``.

    Returns
    -------
    ChatSession
        Real conversation and LLM resolver over a fake backend runtime.

    """

    session = fake_chat(**settings)
    tokenizer = session.llm._runtime.tokenizer
    tokenizer.get_vocab.return_value = {"han": 0, "ascii": 1}
    tokenizer.all_special_ids = []
    tokenizer.decode.side_effect = (
        lambda ids: "\u4f60" if ids == [0] else "English"
    )
    return session


def mixed_tokenizer() -> Mock:
    """Create a tokenizer whose vocabulary mixes scripts.

    Returns
    -------
    unittest.mock.Mock
        Tokenizer in which only tokens 2 and 5 are Chinese or Japanese.

    """

    pieces = {
        0: "The",
        1: " first",
        2: "优先",
        3: "、",
        4: "é",
        5: "の",
    }
    tokenizer = Mock()
    tokenizer.get_vocab.return_value = {
        text: token for token, text in pieces.items()
    }
    tokenizer.decode.side_effect = lambda ids, **_: pieces.get(ids[0], "x")
    tokenizer.apply_chat_template.return_value = [4, 5, 6]
    return tokenizer


def blocked_tokens(generate: Mock) -> tuple[int, ...]:
    """Read the suppression decision actually passed to the last call.

    Parameters
    ----------
    generate: unittest.mock.Mock
        Patched backend generation method.

    Returns
    -------
    tuple[int, ...]
        Token IDs in the most recent immutable call context.

    """

    return generate.call_args.args[2].blocked_token_ids


def torch_inputs(generated: list[int]) -> tuple[Mock, Mock, Mock]:
    """Create a stand-in for PyTorch, a model and what the model generates.

    Parameters
    ----------
    generated: list[int]
        Tokens that follow the prompt in the output.

    Returns
    -------
    tuple[unittest.mock.Mock, unittest.mock.Mock, unittest.mock.Mock]
        Module, model and output.

    """

    torch = Mock()
    torch.long = "long"
    torch.inference_mode.return_value = nullcontext()
    tensor = object()
    mask = object()
    torch.tensor.return_value = tensor
    torch.ones_like.return_value = mask
    output = MagicMock()
    output.__getitem__.return_value.tolist.return_value = generated
    model = Mock()
    model.generate.return_value = output
    model.generation_config.eos_token_id = 99
    model.generation_config.suppress_tokens = None
    model.config = SimpleNamespace(max_position_embeddings=32)
    return torch, model, output


def set_backend(session: ChatSession, backend: str) -> None:
    """Give a conversation the adapter of another backend.

    Parameters
    ----------
    session: ChatSession
        Conversation that keeps its fake model, tokenizer and settings.
    backend: str
        Backend whose adapter it gets.

    """

    old = session.llm._runtime
    llm = fake_llm(backend=backend, **session.settings.to_dict())
    llm._runtime.model = old.model
    llm._runtime.tokenizer = old.tokenizer
    llm._runtime.mlx_config = old.mlx_config
    session.llm = llm


def assert_generation_call(
    test: TestCase, generate: Mock, tokens: list[int], limit: int,
    **context: object,
) -> None:
    """Check what the only call of a backend was given.

    Parameters
    ----------
    test: unittest.TestCase
        Test that reports a difference.
    generate: unittest.mock.Mock
        Patched backend generation method.
    tokens: list[int]
        Tokens of the prompt.
    limit: int
        Output limit.
    **context: object
        Expected fields of the call context.

    """

    generate.assert_called_once()
    actual_tokens, settings, call = generate.call_args.args
    test.assertEqual(actual_tokens, tokens)
    test.assertEqual(settings.max_new_tokens, limit)
    test.assertEqual(generate.call_args.kwargs, {})
    for key, value in context.items():
        test.assertEqual(getattr(call, key), value)


def run_backend(
    session: ChatSession,
    tokens: list[int],
    limit: int,
    *,
    token_callback: Callable[[str], None] | None = None,
    trace_turn_id: str | None = None,
    blocked_token_ids: tuple[int, ...] = (),
) -> BackendResult:
    """Call the real adapter of a conversation, and count its tokens.

    Parameters
    ----------
    session: ChatSession
        Conversation whose adapter, settings, trace and counters are used.
    tokens: list[int]
        Tokens of the prompt.
    limit: int
        Output limit.
    token_callback: Callable[[str], None] | None, optional
        Receives the text as it is generated. Defaults to ``None``.
    trace_turn_id: str | None, optional
        Turn for the trace. Defaults to ``None``.
    blocked_token_ids: tuple[int, ...], optional
        Tokens that must not be generated. Defaults to ``()``.

    Returns
    -------
    BackendResult
        What the adapter returned.

    """

    def count(inputs: int, outputs: int) -> None:
        """Add the tokens to the counters of the conversation."""

        session.input_token_total += inputs
        session.output_token_total += outputs

    call = CallState(
        trace=session.trace,
        trace_turn_id=trace_turn_id,
        token_callback=token_callback,
        stop_requested=session.stop_requested,
        usage_callback=count,
        blocked_token_ids=blocked_token_ids,
    )
    return session.llm._runtime.generate(
        tokens,
        session.settings.updated({"max_new_tokens": limit}),
        call,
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
