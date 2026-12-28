# A small test suite

Two experiments that show what a suite of your own needs. Copy this folder to a place
of its own, not into the checkout of KíLín, and replace the experiments by yours.
[A test suite of your own](../../docs/system_testing.md#a-test-suite-of-your-own)
explains each step, and [Tutorial 240](../../tutorials/240_system_tests.ipynb) adds
an experiment to a copy of it.

| File | What it is |
| --- | --- |
| `run_all.ipynb` | Records, replays and compares the experiments |
| `suite.py` | What must hold, whatever a model writes |
| `workspaces/010_first_chat_generator.ipynb` | Two questions without a document |
| `workspaces/020_lab_notes_generator.ipynb` | Two questions about two documents |
| `workspaces/020_lab_notes_fixtures/` | These documents |
| `workspaces/GENERATOR_FIXTURES.md` | Fingerprints of the input files |

The copy has to be beside the checkout of KíLín. `setup/setup.sh` or, on Windows,
`setup/setup.ps1` installs KíLín and Jupyter there. A link lets both use the same environment:

```bash
ln -s ../KiLin/.venv .venv
uv run jupyter lab
```

On Windows, `mklink /J .venv ..\KiLin\.venv` in the command prompt makes the link.

Open `run_all.ipynb`, set the backend, and run all cells. The first run records and
replays both experiments, which takes a few minutes. Then read
`transcripts/README.md`.
