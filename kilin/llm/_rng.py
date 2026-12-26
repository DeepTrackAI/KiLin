"""Isolate explicitly seeded native inference calls.

MLX can pass an explicit random key to categorical sampling, avoiding a
mutation of its implicit RNG. Transformers samples through Torch's device
RNG. Serialize KíLín Torch inference while temporarily saving and restoring
only the CPU and selected accelerator generator states.

Key Features
------------
- Seed once per inference; never reseed individual tokens.
- Keep MLX sampling on a call-local key sequence.
- Restore Torch RNG state on normal return, cancellation, and errors.

Module Structure
----------------
``mlx_sampler`` constructs an explicit-key sampler using MLX-LM native filters.
``torch_rng`` scopes the Torch generation operation.

Examples
--------
The unseeded context does not access RNG methods:

>>> from kilin.llm._rng import torch_rng
>>> with torch_rng(None, "cpu", None):
...     print("ordinary generation")
ordinary generation

"""

from __future__ import annotations

from contextlib import contextmanager
from threading import Lock, local

__all__ = []

_TORCH_LOCK = Lock()
_TORCH_LOCAL = local()


def mlx_sampler(mx, sampling, temperature: float, active: dict):
    """Use native filters and a private PRNG key for one seeded MLX call.

    Parameters
    ----------
    mx: types.ModuleType
        Loaded MLX core module.
    sampling: types.ModuleType
        Loaded MLX-LM sample_utils module.
    temperature: float
        Positive native temperature.
    active: dict
        Active filter values and explicit seed.

    Returns
    -------
    collections.abc.Callable
        Per-token sampler following MLX-LM's native filter order. No global
        RNG state is seeded or replaced.

    Notes
    -----
    MLX-LM 0.31.3's make_sampler does not accept a random key. Reuse its
    filtering primitives and MLX's native categorical operation with a key.
    XTC and other unmanaged sampling methods are intentionally not enabled.

    """

    key = mx.random.key(active["seed"])

    def sample(logprobs):
        """Select a token using native operations and advance the local key.

        Parameters
        ----------
        logprobs: mlx.core.array
            Native normalized token log probabilities.

        Returns
        -------
        mlx.core.array
            Sampled token IDs.

        """

        nonlocal key
        if "top_p" in active:
            logprobs = sampling.apply_top_p(logprobs, active["top_p"])
        if "min_p" in active:
            logprobs = sampling.apply_min_p(logprobs, active["min_p"], 1)
        if "top_k" in active:
            logprobs = sampling.apply_top_k(logprobs, active["top_k"])
        key, subkey = mx.random.split(key)
        return mx.random.categorical(logprobs * (1 / temperature), key=subkey)

    return sample


@contextmanager
def torch_rng(torch, device: str, seed: int | None):
    """Scope Torch RNG use to a single KíLín native generation.

    Parameters
    ----------
    torch: types.ModuleType
        Loaded Torch module.
    device: str
        Selected CPU, CUDA, or MPS device.
    seed: int | None
        Explicit seed for a sampling call, or None for ordinary generation.

    Yields
    ------
    None
        While native generation owns the relevant RNG state.

    Raises
    ------
    RuntimeError
        If this thread is already generating with Torch.

    Notes
    -----
    Unseeded calls share the same guard but do not snapshot or reseed. Nested
    generation on the same thread is rejected rather than deadlocking or
    consuming the outer call's random sequence. Other libraries using Torch
    concurrently are outside this guard.

    """

    if getattr(_TORCH_LOCAL, "active", False):
        raise RuntimeError("Nested Torch generation is not supported.")
    with _TORCH_LOCK:
        _TORCH_LOCAL.active = True
        try:
            if seed is None:
                yield
                return
            cpu_state = torch.random.get_rng_state()
            accelerator = None
            index = None
            accelerator_state = None
            if device.startswith("cuda"):
                index = torch.device(device).index
                if index is None:
                    index = torch.cuda.current_device()
                accelerator = torch.cuda
                accelerator_state = accelerator.get_rng_state(index)
            elif device == "mps":
                accelerator = torch.mps
                accelerator_state = accelerator.get_rng_state()
            try:
                # torch.manual_seed would also mutate unrelated devices.
                torch.random.default_generator.manual_seed(seed)
                if device.startswith("cuda"):
                    torch.cuda.default_generators[index].manual_seed(seed)
                elif device == "mps":
                    torch.mps.manual_seed(seed)
                yield
            finally:
                try:
                    if accelerator is not None:
                        if index is None:
                            accelerator.set_rng_state(accelerator_state)
                        else:
                            accelerator.set_rng_state(accelerator_state, index)
                finally:
                    torch.random.set_rng_state(cpu_state)
        finally:
            _TORCH_LOCAL.active = False
