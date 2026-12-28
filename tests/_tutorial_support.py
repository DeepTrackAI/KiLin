"""Run the code cells of the tutorials without models, in a separate folder.

``tutorial_root()`` makes a small checkout in a temporary folder, with only
the files that a tutorial reads. ``run_tutorial()`` executes the code cells of
a notebook there, one after the other, as Jupyter does, so that a tutorial
writes nothing into the real checkout.

Loading a language model is an error, unless a test supplies one, for example
with ``writing_llm()``. Vectors that count words take the place of the
embedding model: a search finds the texts that have words in common with the
question.

"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import (
    ExitStack, chdir, contextmanager, redirect_stdout,
)
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import kilin
from kilin import embeddings
from kilin.llm._backends import BackendResult

from tests.kilin._llm_fakes import fake_llm


__all__ = [
    "ROOT", "TUTORIALS", "TutorialRun", "notebook_cells", "notebook_path",
    "run_tutorial", "stand_ins", "tutorial_root", "writing_llm",
]

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "tutorials"
_PLACES = 256
_COMMON_WORDS = frozenset(
    "and are does for from given how into not that the this which with".split()
)
# Every name under which a tutorial or KíLín itself loads a language model.
_LLM_LOADERS = (
    "kilin.create_llm",
    "kilin.rag.create_llm",
    "kilin.retrievals.source_cards.generation.create_llm",
    "kilin.system_testing.sweep.create_llm",
)


@dataclass(frozen=True)
class TutorialRun:
    """What the code cells of a tutorial left behind.

    Parameters
    ----------
    names: dict[str, object]
        Variables of the notebook after its last cell.
    output: str
        Everything that its cells printed.

    Attributes
    ----------
    names: dict[str, object]
        Variables of the notebook after its last cell.
    output: str
        Everything that its cells printed.

    """

    names: dict[str, object]
    output: str


def notebook_path(number: int) -> Path:
    """Find the notebook of a tutorial.

    Parameters
    ----------
    number: int
        Number of the tutorial.

    Returns
    -------
    pathlib.Path
        Its notebook.

    """

    path, = TUTORIALS.glob(f"{number}_*.ipynb")
    return path


def notebook_cells(number: int, kind: str = "code") -> dict[str, str]:
    """Read the cells of a tutorial.

    Parameters
    ----------
    number: int
        Number of the tutorial.
    kind: str, optional
        ``"code"``, the default, or ``"markdown"``.

    Returns
    -------
    dict[str, str]
        Their text by their identifiers, in the order of the notebook.

    """

    notebook = json.loads(notebook_path(number).read_text(encoding="utf-8"))
    return {
        cell["id"]: "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == kind
    }


def tutorial_root(folder: str | Path, *sources: str) -> Path:
    """Make a small checkout with only some files of the real one.

    Parameters
    ----------
    folder: str | pathlib.Path
        Temporary folder in which to make it.
    *sources: str
        Files and folders to copy, relative to the checkout.

    Returns
    -------
    pathlib.Path
        Root of the small checkout. It always has a folder ``kilin``, by
        which the tutorials recognize it.

    """

    root = Path(folder).resolve() / "KiLin"
    (root / "kilin").mkdir(parents=True)
    for source in sources:
        target = root / source
        if (ROOT / source).is_dir():
            shutil.copytree(
                ROOT / source, target, dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / source, target)
    return root


def run_tutorial(
    number: int,
    root: Path,
    *,
    changes: Mapping[str, str] | None = None,
    create_llm: Callable[..., object] | None = None,
) -> TutorialRun:
    """Execute all code cells of a tutorial in a small checkout.

    Parameters
    ----------
    number: int
        Number of the tutorial.
    root: pathlib.Path
        Checkout made by ``tutorial_root()``.
    changes: collections.abc.Mapping[str, str] | None, optional
        Variables that a cell sets, with the code of another value, such as
        ``{"RUN_REAL_MODEL": "True"}``. Defaults to None (no change).
    create_llm: collections.abc.Callable[..., object] | None, optional
        Replacement for ``kilin.create_llm()``. Defaults to None: a tutorial
        that loads a language model fails.

    Returns
    -------
    TutorialRun
        Its variables and what it printed.

    Notes
    -----
    The notebook runs from its own folder, as in Jupyter. Its first cells run
    too; only the check of the environment is replaced. If a cell fails, the
    error names it.

    """

    cells = _changed(notebook_cells(number), changes or {})
    folder = root / "tutorials"
    folder.mkdir(exist_ok=True)
    names: dict[str, object] = {"__name__": "__main__"}
    output = StringIO()
    with (
        stand_ins(root, create_llm),
        chdir(folder),
        redirect_stdout(output),
    ):
        for identifier, source in cells.items():
            place = f"tutorial {number}, cell {identifier}"
            try:
                exec(compile(source, place, "exec"), names)
            except BaseException as error:
                error.add_note(f"In {place}.")
                raise
    return TutorialRun(names, output.getvalue())


def writing_llm(
    write: Callable[[list[dict[str, str]], int | None], str],
) -> Callable[..., object]:
    """Make a ``create_llm()`` whose models write what a function returns.

    Parameters
    ----------
    write: collections.abc.Callable[[list[dict[str, str]], int | None], str]
        Gets the messages of a prompt, and the seed if the reply is drawn at
        random. It returns the reply.

    Returns
    -------
    collections.abc.Callable[..., object]
        Replacement for ``kilin.create_llm()``. It loads nothing, and it
        refuses to download. A word counts as a token, and a reply that is
        longer than its limit is cut off there. Without a limit, it can fill
        the context, which is as large as that of Qwen3.

    """

    def create_llm(model_id: str, **options: object) -> object:
        """Return a real LLM object around a stand-in for the backend."""

        if options.pop("allow_download", False):
            raise AssertionError("A tutorial must not download a model here.")
        options.pop("trace", None)
        llm = fake_llm(model_id, **options)
        llm._runtime.model.config.max_position_embeddings = 40_960
        prompt: list[dict[str, str]] = []

        def template(
            messages: list[dict[str, str]], tokenize: bool = True,
            **_: object,
        ) -> list[int] | str:
            """Keep the messages, and count the prompt as three tokens."""

            prompt[:] = messages
            return [4, 5, 6] if tokenize else json.dumps(messages)

        def generate(tokens: list[int], settings: object, call: object):
            """Let the function write the reply to the last prompt."""

            drawn = dict(settings.sampling) if settings.temperature else {}
            text = write(list(prompt), drawn.get("seed"))
            words = text.split()
            finish = "stop"
            if len(words) > settings.max_new_tokens:
                words = words[:settings.max_new_tokens]
                text = " ".join(words)
                finish = "length"
            call.count(0, len(words))
            return BackendResult(
                text, finish, len(words), "generated_token_ids",
            )

        tokenizer = llm._runtime.tokenizer
        tokenizer.apply_chat_template.side_effect = template
        tokenizer.encode.side_effect = (
            lambda text, **_: list(range(len(text.split())))
        )
        tokenizer.get_added_vocab.return_value = {}
        llm._runtime._cjk_token_ids = ()
        llm._runtime.generate = generate
        return llm

    return create_llm


def _changed(
    cells: dict[str, str], changes: Mapping[str, str],
) -> dict[str, str]:
    """Give variables that a notebook sets another value.

    Parameters
    ----------
    cells: dict[str, str]
        Text of the code cells.
    changes: collections.abc.Mapping[str, str]
        Code of the new value for each variable.

    Returns
    -------
    dict[str, str]
        Text of the cells with the new values.

    Raises
    ------
    ValueError
        If not exactly one line sets a variable.

    """

    for name, value in changes.items():
        pattern = re.compile(rf"^{re.escape(name)} = .*$", re.MULTILINE)
        found = sum(len(pattern.findall(text)) for text in cells.values())
        if found != 1:
            raise ValueError(f"{found} lines of the notebook set {name}.")
        line = f"{name} = {value}"
        cells = {
            identifier: pattern.sub(lambda _: line, text)
            for identifier, text in cells.items()
        }
    return cells


@contextmanager
def stand_ins(
    root: Path, create_llm: Callable[..., object] | None,
) -> Iterator[None]:
    """Replace the environment, the models and the display of a notebook.

    Parameters
    ----------
    root: pathlib.Path
        Checkout in which the notebook runs.
    create_llm: collections.abc.Callable[..., object] | None
        Replacement for ``kilin.create_llm()``, or None to refuse it.

    Yields
    ------
    None
        While the replacements hold.

    """

    refuse = AssertionError("A tutorial must not load a real model here.")
    display = SimpleNamespace(HTML=str, Markdown=str, display=Mock())
    # Beside the checkout: a second run finds the same embedding model.
    cache = root.parent / "cache"
    model = cache / "embedding-model"
    if not model.is_dir():
        model.mkdir(parents=True)
        (model / "model.safetensors").write_bytes(b"stand-in")
    replacements = [
        patch.object(sys, "path", list(sys.path)),
        patch.dict(sys.modules, {"IPython.display": display}),
        patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache)}),
        patch("setup.notebook.prepare_notebook", return_value=root),
        patch.object(kilin, "choose_backend", return_value="torch"),
        patch("kilin.rag.choose_backend", return_value="torch"),
        patch.object(embeddings, "choose_backend", return_value="torch"),
        patch.object(embeddings, "_model_source", return_value=str(model)),
        patch.object(embeddings.EmbeddingSession, "_load_torch", new=_load),
        patch.object(embeddings.EmbeddingSession, "_embed_torch", new=_embed),
        patch.object(embeddings.EmbeddingSession, "_clear_backend_cache"),
        *(
            patch(name, side_effect=create_llm or refuse)
            for name in _LLM_LOADERS
        ),
    ]
    with ExitStack() as stack:
        for replacement in replacements:
            stack.enter_context(replacement)
        yield


def _load(session: embeddings.EmbeddingSession, source: str) -> None:
    """Give an embedding session a tokenizer that counts words.

    Parameters
    ----------
    session: kilin.embeddings.EmbeddingSession
        Session that would load the model.
    source: str
        Folder of the model, which is not read.

    """

    session._model = object()
    session._tokenizer = Mock()
    session._tokenizer.encode.side_effect = (
        lambda text, **_: list(range(len(text.split())))
    )
    session.device = "cpu"


def _embed(
    session: embeddings.EmbeddingSession, texts: list[str], **_: object,
) -> list[list[float]]:
    """Mark which words a text has, in the places of a vector.

    Parameters
    ----------
    session: kilin.embeddings.EmbeddingSession
        Session that would run the model.
    texts: list[str]
        Chunks, or questions with their instruction.
    **_: object
        Further arguments of the real method.

    Returns
    -------
    list[list[float]]
        One vector of length one for each text.

    """

    session._last_embedding_input_token_counts = [
        len(text.split()) for text in texts
    ]
    return [_vector(text) for text in texts]


def _vector(text: str) -> list[float]:
    """Turn a text into a vector by the beginnings of its words.

    Parameters
    ----------
    text: str
        Chunk, or question behind its instruction. The parts of a name such as
        ``scan_repository`` or ``ChatSession`` count as words.

    Returns
    -------
    list[float]
        Vector of length one.

    """

    if text.startswith("Instruct:"):
        text = text.split("\nQuery:", 1)[-1]
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text).lower()
    places = {
        int(sha256(word[:4].encode()).hexdigest(), 16) % _PLACES
        for word in re.findall(r"[a-z]{3,}", words)
        if word not in _COMMON_WORDS
    }
    vector = [1.0 if place in places else 1e-3 for place in range(_PLACES)]
    length = sum(value * value for value in vector) ** 0.5
    return [value / length for value in vector]
