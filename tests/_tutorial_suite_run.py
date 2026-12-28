"""Run the notebook of a test suite in a process of its own, without models.

Tutorial 240 lets Jupyter execute ``run_all.ipynb`` in a fresh kernel. A test
starts this module instead, from the folder of the suite::

    python -m tests._tutorial_suite_run run_all.ipynb

The private settings, the installed project type, the recording, the replay,
the comparison and the pages are those of KíLín. Only the models, Jupyter and
the notebooks that present an experiment are replaced. A reply is a number
that depends on everything in the prompt.

"""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from kilin.system_testing import batch, recipes

from tests._tutorial_support import stand_ins, writing_llm


__all__ = ["main"]


def _write(messages: list[dict[str, str]], _seed: int | None) -> str:
    """Choose the intent for facts, or answer with a number.

    Parameters
    ----------
    messages: list[dict[str, str]]
        Messages of the prompt.
    _seed: int | None
        Seed, which is not used.

    Returns
    -------
    str
        Reply of the router or of the chat model.

    """

    if "You route questions" in messages[0]["content"]:
        return json.dumps({"intent": "evidence", "standalone": True})
    digest = sha256(json.dumps(messages).encode()).hexdigest()
    return f"It took {int(digest[:6], 16)} seconds [1]."


def _execute(path: Path) -> None:
    """Execute the code cells of a notebook in the folder of the file.

    Parameters
    ----------
    path: pathlib.Path
        Notebook.

    """

    before = Path.cwd()
    os.chdir(path.parent)
    names: dict[str, object] = {"__name__": "__main__"}
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                exec(compile(source, path.name, "exec"), names)
    finally:
        os.chdir(before)


def main() -> None:
    """Execute the notebook that the command line names."""

    notebook = Path(sys.argv[1]).resolve()
    run_batch = batch.run_batch
    display = SimpleNamespace(HTML=str, display=lambda page: None)
    with (
        stand_ins(notebook.parent, writing_llm(_write)),
        # A recipe gets the backend of the run from its kernel.
        patch.dict(os.environ, {"KILIN_SYSTEM_TEST_BACKEND": "torch"}),
        patch.dict(sys.modules, {
            "IPython": SimpleNamespace(display=display),
            "IPython.display": display,
        }),
        patch.object(
            recipes, "execute_recipe",
            lambda path, *_arguments, **_options: _execute(Path(path)),
        ),
        patch.object(
            batch, "run_batch",
            lambda originals, root, **options: run_batch(
                originals, root, **{
                    **options,
                    "run_notebooks": False, "refresh_notebooks": False,
                },
            ),
        ),
    ):
        _execute(notebook)


if __name__ == "__main__":
    main()
