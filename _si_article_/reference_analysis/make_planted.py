"""Make the copy of the reference-example article with planted miscitations.

Each planted miscitation changes one bracketed citation number in the
article, such as ``[15]`` to ``[25]``, so that the sentence now cites a work
in the project that does not support it.

The copy is a plain-text file: the article's text read with the PDF reader
KíLín itself uses (pdfminer.six, with the same layout settings), with the
numbers changed. Editing the PDF instead (covering a number and printing
another) splits the edited lines into separate text blocks for that
reader, so the sentences around each change would no longer be read as
they are printed.

The script writes the copy next to the annotation file under the name in
its ``planted_file`` key, and records the changes in its ``planted`` key,
which ``reference_example.py`` scores. Run it from the repository root,
then check the copy::

    uv run --no-sync python \\
        _si_article_/reference_analysis/make_planted.py
    uv run --no-sync python \\
        _si_article_/reference_analysis/reference_example.py --only planted

The six "clear" changes cite a work on an unrelated subject; the two
"near" changes cite a related work (another toolbox; another paper that
uses BRAPH 2), which the tool may judge partly supported rather than flag.
Only citations that the unmodified run judged supported, with an exact
quotation, are changed, so a flag can come only from the change.

"""

from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Sequence
import json
from pathlib import Path
import re
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIRECTORY = Path(__file__).resolve().parent
ANNOTATIONS_FILE = ANALYSIS_DIRECTORY / "reference_annotations.json"

# Each change: the words printed just before the marker (to find it), the
# original and planted numbers, how clear the mismatch is, and a few
# distinctive words of the citing sentence (for scoring).
PLANTS: tuple[dict[str, object], ...] = (
    {"before": "[14], GAT", "original": 15, "planted": 25,
     "kind": "clear",
     "text": "Many free and open-source software platforms"},
    {"before": "BrainNet Viewer", "original": 17, "planted": 20,
     "kind": "clear",
     "text": "Many free and open-source software platforms"},
    {"before": "elimination pipeline for deep learning", "original": 22,
     "planted": 3, "kind": "clear",
     "text": "recursive feature elimination pipeline for deep learning"},
    {"before": "loss in postmortem brain tissue", "original": 25,
     "planted": 18, "kind": "clear",
     "text": "dendritic spine loss in postmortem brain tissue"},
    {"before": "approaches for evaluating cognitive decline", "original": 23,
     "planted": 15, "kind": "clear",
     "text": "reservoir computing approaches for evaluating cognitive"},
    {"before": "pipeline for recursive feature elimination", "original": 22,
     "planted": 17, "kind": "clear",
     "text": "Its flexibility is illustrated through three case studies"},
    {"before": "Viewer [17], GRETNA", "original": 18, "planted": 15,
     "kind": "near",
     "text": "Many free and open-source software platforms"},
    {"before": "study brain network memory capacity", "original": 23,
     "planted": 22, "kind": "near",
     "text": "standalone distribution for reservoir computing to study"},
)


def article_text(article: Path) -> str:
    """Read the article's text as KíLín reads a PDF file.

    Parameters
    ----------
    article: pathlib.Path
        The article.

    Returns
    -------
    str
        The text from pdfminer.six with default layout settings.

    """

    from pdfminer.high_level import extract_text
    from pdfminer.layout import LAParams

    return extract_text(str(article), laparams=LAParams())


def marker_pattern(plant: dict[str, object]) -> re.Pattern[str]:
    """Return the pattern of one marker after its preceding words.

    Parameters
    ----------
    plant: dict[str, object]
        One entry of ``PLANTS``.

    Returns
    -------
    re.Pattern[str]
        Matches the words (separated by any white space) and the marker;
        the number is the group ``number``.

    """

    words = [re.escape(word) for word in str(plant["before"]).split()]
    return re.compile(
        r"\s+".join(words)
        + r"\s*\[(?P<number>" + str(plant["original"]) + r")\]"
    )


def make_copy(article: Path, output: Path) -> list[dict[str, object]]:
    """Write the text copy of the article with every planned change.

    Parameters
    ----------
    article: pathlib.Path
        The original article.
    output: pathlib.Path
        Path of the copy.

    Returns
    -------
    list[dict[str, object]]
        The changes made, for the annotation file.

    Raises
    ------
    SystemExit
        If a marker is not found exactly once.

    """

    text = article_text(article)
    spans = []
    for plant in PLANTS:
        matches = list(marker_pattern(plant).finditer(text))
        if len(matches) != 1:
            raise SystemExit(
                f"Expected one [{plant['original']}] after "
                f"'{plant['before']}', found {len(matches)}."
            )
        spans.append((matches[0].span("number"), plant))
    # Replace from the end, so earlier positions stay valid.
    for (start, end), plant in sorted(spans, key=lambda s: -s[0][0]):
        text = text[:start] + str(plant["planted"]) + text[end:]
    output.write_text(text, encoding="utf-8")
    return [dict(plant) for _, plant in spans]


def check_copy(output: Path, changes: list[dict[str, object]]) -> None:
    """Confirm that every planted number follows its words in the copy.

    Parameters
    ----------
    output: pathlib.Path
        The copy.
    changes: list[dict[str, object]]
        The changes made.

    Raises
    ------
    SystemExit
        If a planted number is missing.

    """

    text = output.read_text(encoding="utf-8")
    for change in changes:
        # The preceding words can hold another changed marker.
        before = str(change["before"])
        for other in changes:
            before = before.replace(
                f"[{other['original']}]", f"[{other['planted']}]"
            )
        planted = {**change, "before": before, "original": change["planted"]}
        if not marker_pattern(planted).search(text):
            raise SystemExit(
                f"[{change['planted']}] after '{change['before']}' is not "
                "in the copy."
            )


def main(argv: Sequence[str] | None = None) -> int:
    """Make the planted copy and record it in the annotation file.

    Parameters
    ----------
    argv: Sequence[str] | None, optional
        Command-line arguments. Defaults to ``None``, which reads
        ``sys.argv``.

    Returns
    -------
    int
        Exit status, 0 on success.

    """

    parser = ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--annotations", type=Path, default=ANNOTATIONS_FILE,
        help="annotation file (default: reference_annotations.json)",
    )
    args = parser.parse_args(argv)

    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    article = REPOSITORY_ROOT / annotations["corpus_folder"] / (
        annotations["article"]
    )
    output = args.annotations.parent / annotations["planted_file"]
    changes = make_copy(article, output)
    check_copy(output, changes)
    annotations["planted"] = [
        {key: change[key] for key in
         ("text", "original", "planted", "kind", "before")}
        for change in changes
    ]
    args.annotations.write_text(
        json.dumps(annotations, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for change in changes:
        print(f"[{change['original']}] → "
              f"[{change['planted']}] ({change['kind']}) after "
              f"'{change['before']}'")
    print(f"Wrote {output.relative_to(REPOSITORY_ROOT)} and the 'planted' "
          f"list of {args.annotations.name}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
