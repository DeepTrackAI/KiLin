"""Write each experiment's chats as a side-by-side Markdown transcript.

A transcript shows what an experiment asked and answered, turn by turn: the
reference recording on the left and its replay on the right. It is made for
people, to read the answers and to see at a glance what another version of
KíLín changed.

Every turn has a table with both answers, and with the model's thoughts folded
above them. Facts that agree are listed once; different intents, tools, models,
finish reasons and cited sources get their own rows, and changed words in
similar answers are marked. Under each turn, a collapsible *Details* table
compares what can explain a difference: operations before the question, earlier
turns in context, reused evidence, memory, routing, retrieval, coverage, source
versions, tool results, thinking, generation settings, prompts and prompt size.
The turn's status names the details that differ.

Key Features
------------
- Pages are deterministic: timestamps, identifiers, timings and absolute
  paths are left out, so a diff of two pages shows changed behavior only.
- Saved conversations are read with KíLín's own validating reader. Neither
  the reference nor the replay is modified. Deleted chats are included.
- An answer that was regenerated is shown with all its earlier versions. Each
  one says which turn it replaces and which one replaced it.
- The list of turns at the top links to each turn, and each turn links back.
- The reports next to the workspaces add both KíLín versions, how the replay
  ended and the review findings at the question that they concern.
- Reviewers' comments are shown at the original question and answer, and
  marked when the answer has changed since. ``COMMENTS.md`` lists all of
  them, each with a link to its question.
- Everything that belongs to one test suite is an argument: its folders, the
  helpers in its recipes and its own script.
- A command writes the pages again, for example after new comments::

      python -m kilin.system_testing.transcripts            # all
      python -m kilin.system_testing.transcripts 020_papers # some
      python -m kilin.system_testing.transcripts --check    # only look

Module Structure
----------------
- ``export_transcripts``

    Write or check the pages of all or some experiments, and their index.

- ``render_transcript``

    One page as text, without writing it.

- ``load_chats``, ``ordered_turns``

    The saved chats of a workspace and its distinct turns in order.

- ``generated_marker``

    The first line that identifies a generated page.

- ``main``

    The command.

Notes
-----
Question labels such as ``Q03`` come from the experiment's recipe, a notebook
named ``<stem>_generator.ipynb``. When the comparison report shows that every
question was saved, turn N is question N, as in the analysis reports.
Otherwise a label is shown only where the saved question is the literal text
of an ``ask`` call; questions built in loops or from variables have none.

Examples
--------
>>> from kilin.system_testing.transcripts import export_transcripts
>>> # export_transcripts("workspaces")  # writes transcripts/ beside it

"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from typing import Final

from kilin._model_completion import extract_thinking, strip_thinking
from kilin._profile_file import read_profile
from kilin.conversation_format import (
    read_conversation_json, validate_conversation_payload,
)
from kilin.regeneration import REPLACES_FIELD

from ._experiment_files import (
    BATCH_SUMMARY, ORIGINAL, ExperimentFiles, experiment_name, references,
)
from .timeline import QUESTION_KINDS
from .traces import TRACES
from .transcript_comments import Target, load_reviews, review_targets

__all__ = [
    "export_transcripts", "render_transcript", "load_chats",
    "ordered_turns", "generated_marker", "main",
]

_INDEX = "README.md"
_COMMENTS = "COMMENTS.md"
_TURNS = "Turns"  # heading of the list to which each turn links back
_COMMAND: Final[str] = "python -m kilin.system_testing.transcripts"
# recipe_support.ask_report(recorder, label, question, ...)
_HELPERS: Final[Mapping[str, int]] = {"ask_report": 1}

_LABEL = re.compile(r"Q\d+")
# A block of code stands between two lines with marks, or goes on to the end of
# the text. Code inside a line stands between two marks of the same length.
_CODE_BLOCK = re.compile(
    r"^[ \t]*(?P<mark>`{3,})[^`\n]*\n(?P<code>.*?)"
    r"(?:^[ \t]*(?P=mark)`*\s*?$|\Z)", re.M | re.S)
_INLINE_CODE = re.compile(r"(?<!`)(?P<mark>`+)(?!`).+?(?<!`)(?P=mark)(?!`)")
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# A comment as ``_comment_cell`` writes it. It can begin with a word such as
# "TODO:". Asterisks of a reviewer or a question are escaped.
_COMMENT = re.compile(r"\*\*[\w\\-]+( \(STALE\))?:\*\* (?:([A-Z]+):)?")

_FACT_ROWS = (("intent", "Intent"), ("tool", "Tool"), ("model", "Model"),
              ("finish", "Finish"), ("sources", "Cited sources"))


@dataclass(frozen=True)
class _Suite:
    """What one test suite decides about its transcripts.

    Attributes
    ----------
    output: pathlib.Path
        Folder of the pages. Links to the workspaces start here.
    comments: pathlib.Path
        Folder with the reviewers' comments; it need not exist.
    helpers: Mapping[str, int]
        Functions in the suite's recipes that ask a question, with the
        position of the question's label among their arguments.
    script: str | None
        The suite's own script that writes the pages.
    command: str | None
        How the pages are written again. None if they are not where KíLín's
        own command would look for them.

    """

    output: Path
    comments: Path
    helpers: Mapping[str, int]
    script: str | None
    command: str | None


def _suite(workspaces: Path, *, output: str | Path | None,
           comments: str | Path | None,
           question_helpers: Mapping[str, int] | None,
           script: str | None) -> _Suite:
    """Collect a suite's choices, with the usual folders as defaults.

    Parameters
    ----------
    workspaces: pathlib.Path
        Folder with the workspaces.
    output: str | pathlib.Path | None
        Folder of the pages; ``transcripts`` beside the workspaces if None.
    comments: str | pathlib.Path | None
        Folder with the comments; ``comments`` beside the workspaces if None.
    question_helpers: Mapping[str, int] | None
        See ``export_transcripts``.
    script: str | None
        See ``export_transcripts``.

    Returns
    -------
    _Suite
        Complete choices.

    """

    beside = workspaces.parent
    usual = workspaces.name == "workspaces" and output is comments is None
    return _Suite(
        output=beside / "transcripts" if output is None else Path(output),
        comments=beside / "comments" if comments is None else Path(comments),
        helpers={**_HELPERS, **(question_helpers or {})},
        script=script,
        command=f"python {script}" if script else _COMMAND if usual
        else None,
    )


def generated_marker(script: str | None = None) -> str:
    """Return the first line of every page, which marks it as generated.

    Parameters
    ----------
    script: str | None, optional
        The suite's own script that writes the pages. Defaults to None, which
        names KíLín.

    Returns
    -------
    str
        A Markdown comment. Only files that begin with it are ever removed.

    """

    return f"<!-- Generated by {script or 'KíLín'}. Do not edit. -->"


@dataclass(frozen=True)
class Chat:
    """One saved conversation of a recorded project.

    Attributes
    ----------
    name: str
        Display name of the chat.
    conversation_id: str
        Stable identifier, used only to resolve branch parents.
    parent_conversation_id: str | None
        Parent chat of a branch, or None.
    created_at_utc: str
        Creation time, used only for ordering.
    deleted: bool
        Whether the chat was deleted in the project.
    turns: tuple[dict, ...]
        Validated saved turns in conversation order.

    """

    name: str
    conversation_id: str
    parent_conversation_id: str | None
    created_at_utc: str
    deleted: bool
    turns: tuple[dict, ...]


def load_chats(original: Path) -> list[Chat]:
    """Read every saved chat of a recorded project in creation order.

    Parameters
    ----------
    original: pathlib.Path
        Closed original or replay workspace.

    Returns
    -------
    list[Chat]
        Active and deleted chats, ordered by creation time.

    Raises
    ------
    ValueError
        If a conversation file is not a valid KíLín conversation.

    """

    traces = original / TRACES
    chats = []
    for path in sorted(traces.glob("**/conversation_*.json")):
        try:
            state = validate_conversation_payload(
                read_conversation_json(path.read_text(encoding="utf-8"))
            )
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        chats.append(Chat(
            name=state["name"],
            conversation_id=state["conversation_id"],
            parent_conversation_id=state["parent_conversation_id"],
            created_at_utc=state["created_at_utc"],
            deleted=path.parent != traces,
            turns=tuple(state.get("turns", ())),
        ))
    return sorted(chats, key=lambda c: (c.created_at_utc, c.conversation_id))


def _recipe_labels(
    recipe: Path, helpers: Mapping[str, int],
) -> dict[str, list[str]]:
    """Map literal recipe questions to their labels, in recipe order.

    Parameters
    ----------
    recipe: pathlib.Path
        Notebook that recorded the experiment. A missing one has no labels.
    helpers: Mapping[str, int]
        The suite's own functions that ask a question, with the position of
        the label among their arguments. The question follows the label.

    Returns
    -------
    dict[str, list[str]]
        Question text to the labels of every call that asks it.

    """

    if not recipe.is_file():
        return {}
    notebook = json.loads(recipe.read_text(encoding="utf-8"))
    labels: dict[str, list[str]] = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        calls = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            # Recorder.ask(label, question, ...), or a helper of the suite.
            position = (
                0 if isinstance(node.func, ast.Attribute)
                and node.func.attr == "ask"
                else helpers.get(node.func.id)
                if isinstance(node.func, ast.Name) else None
            )
            if position is not None and len(node.args) >= position + 2:
                calls.append((node.lineno, node.col_offset, position,
                              node.args))
        for *_, position, arguments in sorted(
                calls, key=lambda call: call[:2]):
            try:
                label = ast.literal_eval(arguments[position])
                question = ast.literal_eval(arguments[position + 1])
            except ValueError:
                continue
            if (isinstance(label, str) and _LABEL.fullmatch(label)
                    and isinstance(question, str)):
                labels.setdefault(question, []).append(label)
    return labels


def _quote(text: str) -> str:
    """Render text verbatim as a Markdown blockquote.

    Parameters
    ----------
    text: str
        Question or answer text.

    Returns
    -------
    str
        Quoted lines; empty text becomes an explicit placeholder.

    """

    text = text.strip("\n")
    if not text.strip():
        return "> *(empty)*"
    return "\n".join(f"> {line}".rstrip() for line in text.splitlines())


def _location(item: dict) -> str:
    """Describe where an evidence passage comes from.

    Parameters
    ----------
    item: dict
        Saved evidence record.

    Returns
    -------
    str
        Relative path with lines, notebook cell and symbol when known.

    """

    parts = [f"`{item['path']}`"]
    start, end = item.get("start_line"), item.get("end_line")
    if start is not None:
        parts.append(f"line {start}" if end in (None, start)
                     else f"lines {start}–{end}")
    if item.get("page") is not None:
        parts.append(f"page {item['page']}")
    if item.get("section"):
        parts.append(str(item["section"]))
    if item.get("kind"):
        parts.append(str(item["kind"]))
    extraction = item.get("pdf_extraction") or {}
    if extraction:
        parts.append(f"extraction: {extraction.get('method', 'unknown')}")
        for key in ("engine_version", "model_id", "render_dpi",
                    "confidence", "diagnostic"):
            if extraction.get(key) is not None:
                parts.append(f"{key}: {extraction[key]}")
    if item.get("cell") is not None:
        parts.append(f"cell {item['cell']}")
    if item.get("symbol"):
        parts.append(f"“{item['symbol']}”")
    return ", ".join(parts)


def _turn_details(turn: dict) -> dict:
    """Extract the stable, comparable facts of one saved turn.

    Parameters
    ----------
    turn: dict
        Validated saved turn.

    Returns
    -------
    dict
        ``intent``, ``tool``, ``model``, ``finish``, ``incomplete``,
        ``memory`` (labels), ``cited`` (citation and location pairs) and
        ``uncited`` (number of retrieved passages not cited).

    """

    parameters = turn["parameters"]
    tool = parameters.get("tool")
    memory = parameters.get("memory_references") or []
    completion = parameters.get("completion") or {}
    evidence = turn["evidence"]
    numbers = {int(number) for group in _CITATION.findall(
        strip_thinking(turn["answer"])) for number in group.split(",")}
    cited = []
    for item in sorted(evidence, key=lambda e: (e["citation"], e["path"])):
        entry = (item["citation"], _location(item))
        if item["citation"] in numbers and entry not in cited:
            cited.append(entry)
    return {
        "intent": str(parameters.get("intent", "unknown")),
        "tool": (str(tool["name"]) if isinstance(tool, dict)
                 and tool.get("name") else None),
        "model": (str(parameters["model_summary"])
                  if parameters.get("model_summary") else None),
        "finish": (str(parameters["finish_reason"])
                   if parameters.get("finish_reason") else None),
        # A reply that is cut off while the model is thinking leaves no draft.
        "incomplete": (completion.get("status") == "incomplete"
                       or parameters.get("incomplete_answer") is not None),
        "memory": [str(m["label"]) for m in memory
                   if isinstance(m, dict) and m.get("label")],
        "cited": cited,
        "uncited": sum(1 for item in evidence
                       if item["citation"] not in numbers),
    }


def _profile_line(original: Path) -> str:
    """Describe the project's stable creation settings.

    Parameters
    ----------
    original: pathlib.Path
        Reference project directory.

    Returns
    -------
    str
        Project type, backend, chat model and KíLín version, when saved.

    """

    profile = read_profile(original)
    backend = profile.get("models", "backend", fallback=None)
    values = [
        ("Project type", profile.get("project", "type_id", fallback=None)),
        ("Backend", backend),
        ("Chat model", profile.get("models", f"chat_{backend}",
                                   fallback=None) if backend else None),
        ("Created with KíLín", profile.get(
            "metadata", "created_with_kilin", fallback=None)),
    ]
    return " · ".join(f"{name}: {value}" for name, value in values if value)


def ordered_turns(chats: Sequence[Chat]) -> list[dict]:
    """Order each distinct turn of a project chronologically.

    Turns that a branch copied from its parent appear once, at their
    original position.

    Parameters
    ----------
    chats: Sequence[Chat]
        Chats in creation order.

    Returns
    -------
    list[dict]
        Distinct turns ordered by time, then chat and position.

    """

    first_seen: dict[str, tuple[str, int, int, dict]] = {}
    for chat_index, chat in enumerate(chats):
        for position, turn in enumerate(chat.turns):
            first_seen.setdefault(
                turn["conversation_turn_uuid"],
                (turn["timestamp"], chat_index, position, turn),
            )
    return [value[3] for value in sorted(
        first_seen.values(), key=lambda value: value[:3])]


def _titles(ordered: Sequence[dict], labels: Mapping[str, list[str]], *,
            numbered: bool = False) -> Callable[[str], str]:
    """Build turn titles with numbers and question labels.

    Parameters
    ----------
    ordered: Sequence[dict]
        Distinct turns in chronological order.
    labels: Mapping[str, list[str]]
        Labels of the recipe's literal questions, from ``_recipe_labels``.
    numbered: bool, optional
        Label turn N as question QNN, as the analysis reports do, when
        questions and saved turns correspond one to one. Otherwise only
        literal recipe questions are labelled. Defaults to False.

    Returns
    -------
    Callable[[str], str]
        Function mapping a turn UUID to a title such as ``Turn 3 · Q03``.

    """

    pending = {question: list(names) for question, names in labels.items()}
    numbers, shown = {}, {}
    for number, turn in enumerate(ordered, start=1):
        uuid = turn["conversation_turn_uuid"]
        numbers[uuid] = number
        queue = pending.get(turn["question"])
        if numbered:
            shown[uuid] = f"Q{number:02d}"
        # A regenerated answer repeats a question that has its label already.
        elif queue and REPLACES_FIELD not in turn["parameters"]:
            shown[uuid] = queue.pop(0)

    def title(uuid: str) -> str:
        """Return the display title of one turn.

        Parameters
        ----------
        uuid: str
            Saved turn identifier.

        Returns
        -------
        str
            Turn number with its recipe label, when known.

        """
        label = shown.get(uuid)
        return f"Turn {numbers[uuid]}" + (f" · {label}" if label else "")

    return title


def _replacement_note(turn: dict, chat: Chat,
                      title: Callable[[str], str]) -> str:
    """Say which answer a turn replaces and which one replaced it.

    Parameters
    ----------
    turn: dict
        Saved turn.
    chat: Chat
        Chat that shows it. A branch made before an answer was regenerated
        still uses the earlier one.
    title: Callable[[str], str]
        Title of a turn by its identifier, from ``_titles``.

    Returns
    -------
    str
        Italic sentence, or "" for an ordinary turn.

    """

    parts = []
    replaced = turn["parameters"].get(REPLACES_FIELD)
    if replaced is not None:
        parts.append(f"Regenerated answer, replaces {title(replaced)}.")
    for later in chat.turns:
        if later["parameters"].get(REPLACES_FIELD) == (
                turn["conversation_turn_uuid"]):
            parts.append("Replaced by "
                         f"{title(later['conversation_turn_uuid'])}.")
    return f"*{' '.join(parts)}*" if parts else ""


def _cell(text: str) -> str:
    """Make text safe and readable inside one Markdown table cell.

    Parameters
    ----------
    text: str
        Markdown text, possibly with several lines and blocks of code.

    Returns
    -------
    str
        Escaped text with line breaks as ``<br>`` and blocks of code as
        ``<pre>``; ``—`` when empty.

    """

    cell, end = "", 0
    for block in _CODE_BLOCK.finditer(text):
        code = "<br>".join(map(_cell_code, block["code"].splitlines()))
        cell += f"{_cell_lines(text[end:block.start()])}<pre>{code}</pre>"
        end = block.end()
    return (cell + _cell_lines(text[end:])) or "—"


def _cell_code(line: str) -> str:
    """Write one line of a block of code for a table cell.

    Parameters
    ----------
    line: str
        Line of code.

    Returns
    -------
    str
        Inline code, in which Markdown shows every sign as it is. Its marks
        are longer than all backticks in the line.

    """

    line = line.rstrip()
    if not line:
        return ""
    mark = "`" * (1 + max(map(len, re.findall("`+", line)), default=0))
    space = " " if "`" in line else ""
    return f"{mark}{space}{line}{space}{mark}".replace("|", "\\|")


def _cell_lines(text: str) -> str:
    """Escape text without blocks of code for a table cell.

    All lines of a cell are one line for Markdown. A backtick without a
    partner in its own line would find one in another line, and turn all text
    between them into code. So it is escaped, and inline code stays.

    Parameters
    ----------
    text: str
        Lines of Markdown text.

    Returns
    -------
    str
        Escaped lines, joined by ``<br>``.

    """

    lines = []
    for line in text.strip().splitlines():
        cell, end = "", 0
        for code in _INLINE_CODE.finditer(line):
            cell += _cell_text(line[end:code.start()])
            cell += code[0].replace("|", "\\|")
            end = code.end()
        lines.append(cell + _cell_text(line[end:].rstrip()))
    return "<br>".join(lines)


def _cell_text(text: str) -> str:
    """Escape a part of a line without code for a table cell.

    Parameters
    ----------
    text: str
        Markdown text without inline code.

    Returns
    -------
    str
        Text in which tags, pipes and backticks are literal. Bold type and
        links stay.

    """

    # A backslash in front would undo an escape; two of them are shown as one.
    text = re.sub(r"(?<!\\)(\\+)(?=[&<>`]|$)", r"\1\1", text)
    text = (text.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))
    return re.sub(r"([|`])", r"\\\1", text)


def _comment_text(text: str) -> str:
    """Render a reviewer's text literally, also inside a table cell.

    Parameters
    ----------
    text: str
        Comment, username or question.

    Returns
    -------
    str
        Text in which nothing is read as Markdown or HTML, with line breaks
        as ``<br>``.

    """

    text = (text.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))
    text = re.sub(r"([\\`*_{}\[\]()!#|~])", r"\\\1", text)
    return "<br>".join(text.splitlines())


def _comment_cell(reviews: dict, key: str, target: Target | None) -> str:
    """Show every reviewer's comment on one target.

    Parameters
    ----------
    reviews: dict
        Comments by username, from ``load_reviews``.
    key: str
        Key of the target.
    target: Target | None
        The target as it is now, or None if its question no longer exists.

    Returns
    -------
    str
        Cell text; comments written for another answer are marked as stale.

    """

    lines = []
    for username, comments in reviews.items():
        if key not in comments:
            continue
        record = comments[key]
        stale = target is None or (
            record["original_sha256"] != target.original_sha256)
        label = _comment_text(username) + (" (STALE)" if stale else "")
        lines.append(f"**{label}:** {_comment_text(record['text'])}")
    return "<br>".join(lines) or "—"


def _anchor(heading: str) -> str:
    """Return the fragment that leads to a heading, as GitHub makes it.

    Parameters
    ----------
    heading: str
        Text of a Markdown heading.

    Returns
    -------
    str
        Such as ``turn-3--q03`` for ``Turn 3 · Q03``.

    """

    return re.sub(r"[^\w -]", "", heading.lower()).replace(" ", "-")


def _comment_row(page: str, title: str, question: str, comment: str,
                 status: str) -> str:
    """Write one row of the overview of all comments.

    Parameters
    ----------
    page: str
        File name of the experiment's page.
    title: str
        Turn title, which is the heading on that page.
    question: str
        Question that the comment belongs to.
    comment: str
        Cell from ``_comment_cell``.
    status: str
        What the replay made of the answer.

    Returns
    -------
    str
        Table row with a link to the heading.

    """

    return (f"| [{title}]({page}#{_anchor(title)}): "
            f"{_comment_text(_shorten(question))} | {comment} | {status} |")


def _comment_counts(text: str) -> str:
    """Count comments by the word that they begin with.

    Parameters
    ----------
    text: str
        Rows of the overview.

    Returns
    -------
    str
        Such as ``3 TODO, 1 CHECK, 1 other, 1 stale``. Without a word in
        capital letters and a colon, a comment counts as other. Empty if
        there are no comments.

    """

    found = _COMMENT.findall(text)
    labels = Counter(label for _, label in found)
    parts = [f"{labels[label]} {label or 'other'}"
             for label in sorted(labels, reverse=True)]
    stale = sum(bool(mark) for mark, _ in found)
    return ", ".join([*parts, f"{stale} stale"] if stale else parts)


def _marked_cells(first: str, second: str) -> tuple[str, str]:
    """Format two texts for table cells, marking the words that changed.

    Removed words are wrapped in ``<del>`` on the reference side and added
    words in ``<ins>`` on the replay side. Texts that share less than half
    their words are shown without marks, since marks would cover nearly
    everything.

    Parameters
    ----------
    first: str
        Reference text.
    second: str
        Replay text.

    Returns
    -------
    tuple[str, str]
        Reference and replay cells.

    """

    a = re.split(r"(\s+)", first.strip("\n"))
    b = re.split(r"(\s+)", second.strip("\n"))
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    if first == second or matcher.ratio() < 0.5:
        return _cell(first), _cell(second)

    def piece(tokens: list[str], tag: str | None) -> str:
        """Escape a run of tokens and optionally wrap its words in a tag.

        Markdown symbols are escaped so that a mark never splits bold,
        italic or code formatting.

        Parameters
        ----------
        tokens: list[str]
            Words and whitespace in their original order.
        tag: str | None
            ``del``, ``ins`` or None for unchanged text.

        Returns
        -------
        str
            Escaped text with line breaks as ``<br>``.

        """
        text = re.sub(r"([\\*_`~#])", r"\\\1", "".join(tokens))
        text = (text.replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;").replace("|", "\\|"))
        if tag and text.strip():
            core = text.strip()
            lead = text[:len(text) - len(text.lstrip())]
            trail = text[len(text.rstrip()):]
            text = f"{lead}<{tag}>{core}</{tag}>{trail}"
        return text.replace("\n", "<br>")

    # Join changes separated only by whitespace or one unchanged word, so
    # a rewritten phrase is marked as one span rather than word by word.
    runs: list[list] = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        changed = op != "equal"
        words = sum(1 for token in a[i1:i2] if token.strip())
        if (not changed and words <= 1 and runs and runs[-1][0]
                and (i2 < len(a) or j2 < len(b))):
            changed = True
        if runs and runs[-1][0] == changed:
            runs[-1][1].extend(a[i1:i2])
            runs[-1][2].extend(b[j1:j2])
        else:
            runs.append([changed, list(a[i1:i2]), list(b[j1:j2])])
    left, right = [], []
    for changed, first_tokens, second_tokens in runs:
        left.append(piece(first_tokens, "del" if changed else None))
        right.append(piece(second_tokens, "ins" if changed else None))
    return "".join(left) or "—", "".join(right) or "—"


def _fact_cells(turn: dict | None) -> dict[str, str]:
    """Format the comparable facts of a turn for table cells.

    Parameters
    ----------
    turn: dict | None
        Validated saved turn, or None when the side has no such turn.

    Returns
    -------
    dict[str, str]
        Cell text keyed by the names in ``_FACT_ROWS``.

    """

    if turn is None:
        return {key: "" for key, _ in _FACT_ROWS}
    details = _turn_details(turn)
    sources = [f"[{number}] {where}" for number, where in details["cited"]]
    if details["uncited"]:
        sources.append(f"*+{details['uncited']} not cited*")
    finish = details["finish"] or ""
    if details["incomplete"]:
        finish = (finish + " · " if finish else "") + "**incomplete**"
    return {
        "intent": f"`{details['intent']}`",
        "tool": f"`{details['tool']}`" if details["tool"] else "",
        "model": (_cell(details["model"].removeprefix("Model: "))
                  if details["model"] else ""),
        "finish": finish,
        "sources": "<br>".join(
            item.replace("|", "\\|") for item in sources),
    }


def _shorten(text: str, limit: int = 90) -> str:
    """Shorten a question to one line for the overview table.

    Parameters
    ----------
    text: str
        Question text.
    limit: int, optional
        Maximum number of characters. Defaults to 90.

    Returns
    -------
    str
        Single-line text, ending in an ellipsis when shortened.

    """

    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


_STATUS_TEXT = {
    "same": "✅ same", "different": "⚠️ different",
    "question": "❌ other question", "missing": "❌ not reached",
    "unreplayed": "reference only",
}
_OPERATIONS = {
    "add_sources": "added sources",
    "close_project": "closed the project",
    "create_conversation": "new chat",
    "create_project": "created the project",
    "delete_conversation": "deleted a chat",
    "feedback": "gave feedback",
    "memory_exclusion": "excluded a message from memory",
    "open_project": "reopened the project",
    "regenerate_source_cards": "regenerated source cards",
    "remembered:keep_out": "kept a chat out of the overview",
    "remembered:include": "took a chat back into the overview",
    "remembered:remember": "made KíLín remember a message",
    "remembered:forget": "removed something that KíLín remembered",
    "remembered:for_project": "let something remembered hold in the whole "
                              "project",
    "rename_conversation": "renamed the chat",
    "save_llm_settings": "saved model settings",
    "select_conversation": "switched chat",
    "source_organization": "edited source organization",
    "sync_memory": "synchronized memory",
    "sync_sources": "synchronized sources",
}
_DETAIL_ROWS = (
    ("before", "Before this turn"), ("context", "Earlier turns in context"),
    ("reused", "Evidence from earlier turns"),
    ("quoted", "Questions quoted or listed"),
    ("remembered", "Remembered"), ("memory", "Memory"),
    ("routing", "Routing"), ("retrieval", "Retrieval"),
    ("coverage", "Coverage"), ("unfinished", "Unfinished parts"),
    ("versions", "Source versions"), ("tool", "Tool results"),
    ("thinking", "Thinking"), ("settings", "Generation settings"),
    ("prompts", "Prompts"), ("tokens", "Prompt size (tokens)"),
    ("output", "Answer size (tokens)"), ("invalid", "Invalid citations"),
    ("passages", "Retrieved passages"),
)
# Shown in the details but never reported as a difference: output length
# follows from the answer, and passages are summarized by other rows.
_UNFLAGGED = {"output", "passages"}
_HEX_ID = re.compile(r"[0-9a-f]{32}")
_VOLATILE = ("seconds", "duration", "elapsed", "_ms", "time")


@dataclass(frozen=True)
class _TurnIndex:
    """Number the distinct turns of one execution and resolve references.

    Attributes
    ----------
    ordered: tuple[dict, ...]
        Distinct turns in chronological order.
    numbers: dict[str, int]
        Turn UUID to its number on this page.
    chats: dict[str, tuple[str, ...]]
        Turn UUID to the turn UUIDs of the chat it was asked in.

    """

    ordered: tuple[dict, ...]
    numbers: dict[str, int]
    chats: dict[str, tuple[str, ...]]


def _index_turns(chats: Sequence[Chat]) -> _TurnIndex:
    """Number the distinct turns of an execution.

    Parameters
    ----------
    chats: Sequence[Chat]
        Chats in creation order.

    Returns
    -------
    _TurnIndex
        Ordered turns, their numbers and the chat each was asked in.

    """

    ordered = ordered_turns(chats)
    owners: dict[str, tuple[str, ...]] = {}
    for chat in chats:
        uuids = tuple(t["conversation_turn_uuid"] for t in chat.turns)
        for uuid in uuids:
            owners.setdefault(uuid, uuids)
    return _TurnIndex(
        tuple(ordered),
        {t["conversation_turn_uuid"]: n for n, t in enumerate(ordered, 1)},
        owners,
    )


def _turn_list(numbers: Iterable[int]) -> str:
    """Name turns compactly, such as ``Turns 1, 2``.

    Parameters
    ----------
    numbers: Iterable[int]
        Page turn numbers.

    Returns
    -------
    str
        Readable list; empty when there are no turns.

    """

    numbers = sorted(set(numbers))
    if not numbers:
        return ""
    word = "Turn" if len(numbers) == 1 else "Turns"
    return f"{word} {', '.join(str(n) for n in numbers)}"


def _chat_turns(turn: dict, index: _TurnIndex,
                positions: Iterable[int]) -> list[int]:
    """Convert positions within the turn's chat into page turn numbers.

    Parameters
    ----------
    turn: dict
        Turn whose chat the positions refer to.
    index: _TurnIndex
        Index of the execution the turn belongs to.
    positions: Iterable[int]
        One-based positions within that chat.

    Returns
    -------
    list[int]
        Page turn numbers of the positions that exist.

    """

    chat = index.chats.get(turn["conversation_turn_uuid"], ())
    return [index.numbers[chat[p - 1]] for p in positions
            if isinstance(p, int) and 0 < p <= len(chat)
            and chat[p - 1] in index.numbers]


def _short(digest: str) -> str:
    """Shorten a SHA-256 digest for display.

    Parameters
    ----------
    digest: str
        Hexadecimal digest.

    Returns
    -------
    str
        First seven characters.

    """

    return str(digest)[:7]


def _scalars(values: dict, skip: Iterable[str] = ()) -> str:
    """Join the short, stable scalar values of a mapping.

    Timings, absolute paths and internal identifiers are left out, since
    they change between runs without meaning anything.

    Parameters
    ----------
    values: dict
        Mapping to summarize.
    skip: Iterable[str], optional
        Keys to leave out. Defaults to ().

    Returns
    -------
    str
        ``key value`` pairs joined by middle dots.

    """

    skip = set(skip)
    parts = []
    for key in sorted(values):
        value = values[key]
        if (key in skip or any(word in key for word in _VOLATILE)
                or isinstance(value, (dict, list)) or value is None):
            continue
        if isinstance(value, str) and (
                len(value) > 60 or value.startswith(("/", "~"))
                or _HEX_ID.fullmatch(value) or ":\\" in value):
            continue
        if isinstance(value, bool):
            value = "yes" if value else "no"
        parts.append(f"{key.replace('_', ' ')} {value}")
    return " · ".join(parts)


def _remembered_cell(record: dict) -> str:
    """Tell what KíLín remembered with a turn, and what it knew for it.

    Parameters
    ----------
    record: dict
        ``remembered`` of the saved parameters.

    Returns
    -------
    str
        Each kind on a line of its own, with the words.

    """

    lines = []
    for key, label in (("made", "remembered now"), ("given", "given"),
                       ("shown", "shown below the answer")):
        # What was said with a turn also tells where it holds.
        words = [(item["text"], item["project"]) if isinstance(item, dict)
                 else (item, False) for item in record.get(key) or ()]
        if words:
            lines.append(_cell(f"{label}: " + "; ".join(
                f"\u201c{text}\u201d" + project * " (whole project)"
                for text, project in words)))
    if record.get("uncited"):
        lines.append(f"citations removed: {record['uncited']}")
    return "<br>".join(lines)


def _detail_cells(turn: dict | None, index: _TurnIndex,
                  before: str = "") -> dict[str, str]:
    """Format the context, retrieval and generation details of a turn.

    Parameters
    ----------
    turn: dict | None
        Validated saved turn, or None when the side has no such turn.
    index: _TurnIndex
        Index of the execution the turn belongs to.
    before: str, optional
        Operations between the previous question and this one. Defaults
        to "".

    Returns
    -------
    dict[str, str]
        Cell text keyed by the names in ``_DETAIL_ROWS``.

    """

    cells = {key: "" for key, _ in _DETAIL_ROWS}
    if turn is None:
        return cells
    p = turn["parameters"]
    cells["before"] = before
    cells["context"] = _turn_list(
        _chat_turns(turn, index, p.get("history_turn_ids") or ())) or (
        "none" if "history_turn_ids" in p else "")
    reused = []
    earlier = _turn_list(
        _chat_turns(turn, index, p.get("evidence_from_turns") or ()))
    if earlier:
        reused.append(f"reused from {earlier}")
    related = _turn_list(
        _chat_turns(turn, index, p.get("related_turn_ids") or ()))
    if related:
        count = p.get("related_evidence_count") or 0
        reused.append(f"{count} related passage{'s' if count != 1 else ''}"
                      f" from {related}")
    cells["reused"] = "; ".join(reused)
    cells["quoted"] = _turn_list(
        index.numbers[item["turn_uuid"]]
        for item in p.get("chat_references") or ()
        if item.get("turn_uuid") in index.numbers)
    cells["remembered"] = _remembered_cell(p.get("remembered") or {})
    memory = []
    for item in p.get("memory_references") or ():
        if not isinstance(item, dict) or not item.get("label"):
            continue
        number = index.numbers.get(item.get("turn_uuid"))
        part = {"assistant": "answer", "user": "question"}.get(
            item.get("role"), "message")
        memory.append(f"{item['label']}: {part} of Turn {number}"
                      if number else str(item["label"]))
    cells["memory"] = "; ".join(memory)
    routing = []
    if p.get("intent_history_policy"):
        routing.append(f"history {p['intent_history_policy']}")
    if p.get("intent_retrieval_mode"):
        routing.append(f"retrieval {p['intent_retrieval_mode']}")
    if p.get("standalone"):
        routing.append("standalone question")
    if p.get("historical_lookup"):
        routing.append("searched past chats")
    about = p.get("about_chat")
    if isinstance(about, dict):
        routing.append("answered from " + {
            "chat": "the chat itself", "other_chats": "other chats",
            "project": "all chats"}.get(about.get("where"), "saved turns"))
    if p.get("from_documents"):
        routing.append("from the documents, not from the chat")
    cells["routing"] = " · ".join(routing)
    retrieval = []
    if p.get("retrieval_mode"):
        retrieval.append(str(p["retrieval_mode"]))
    retrieval.append(f"{len(turn['evidence'])} passage"
                     f"{'s' if len(turn['evidence']) != 1 else ''}")
    cells["retrieval"] = " · ".join(retrieval)
    coverage = p.get("coverage")
    if isinstance(coverage, dict):
        parts = ["complete" if coverage.get("complete") else "incomplete"]
        if coverage.get("requested_sources") is not None:
            parts.append(f"{coverage.get('represented_sources')}/"
                         f"{coverage.get('requested_sources')} sources")
        for key, label in (("limits_hit", "limits"),
                           ("missing_sources", "missing"),
                           ("unindexed_sources", "unindexed")):
            if coverage.get(key):
                parts.append(f"{label}: " + ", ".join(
                    str(v) for v in coverage[key]))
        cells["coverage"] = _cell(" · ".join(parts))
    completion = p.get("completion")
    if isinstance(completion, dict):
        cells["unfinished"] = "<br>".join(
            _cell(f"{item.get('item', '?')} ({item.get('reason', '?')})")
            for item in completion.get("incomplete_items") or ()
            if isinstance(item, dict))
    versions = p.get("evidence_source_sha256") or {}
    cells["versions"] = "<br>".join(
        _cell(f"{name} {_short(digest)}")
        for name, digest in sorted(versions.items()))
    tool = p.get("tool")
    if isinstance(tool, dict):
        summary = _scalars(tool, skip=("name",))
        cells["tool"] = _cell(summary) if summary else ""
    thinking = [f"requested {'on' if p.get('thinking') else 'off'}"]
    if "thinking_effective" in p:
        thinking.append(
            f"used {'on' if p.get('thinking_effective') else 'off'}")
    if p.get("thinking_observed"):
        thinking.append("observed in output")
    if p.get("incomplete_thinking"):
        thinking.append("**cut off**")
    cells["thinking"] = " · ".join(thinking)
    applied = p.get("generation_applied")
    settings = _scalars(applied) if isinstance(applied, dict) else ""
    repetition = p.get("generation_repetition")
    if isinstance(repetition, dict) and repetition.get("detected"):
        settings += " · **repetition detected**"
    settings = settings.strip(" ·")
    cells["settings"] = _cell(settings) if settings else ""
    prompts = []
    for key, label in (("system_prompt", "system prompt"),
                       ("answer_guidance", "guidance")):
        if p.get(key):
            text = str(p[key])
            digest = sha256(text.encode("utf-8")).hexdigest()
            prompts.append(f"{label} {_short(digest)} ({len(text)} chars)")
    cells["prompts"] = " · ".join(prompts)
    usage = p.get("usage")
    if isinstance(usage, dict):
        for key, name in (("tokens", "input_tokens"),
                          ("output", "output_tokens")):
            if isinstance(usage.get(name), int):
                cells[key] = str(usage[name])
    invalid = p.get("invalid_citations") or ()
    cells["invalid"] = ", ".join(f"[{n}]" for n in invalid)
    cited = {number for number, _ in _turn_details(turn)["cited"]}
    cells["passages"] = "<br>".join(
        f"[{item['citation']}] {_location(item).replace('|', chr(92) + '|')}"
        + (" · cited" if item["citation"] in cited else "")
        for item in sorted(turn["evidence"],
                           key=lambda e: (e["citation"], e["path"])))
    return cells


def _describe_operations(kinds: Sequence[str]) -> str:
    """Describe a run of project operations in plain words.

    Parameters
    ----------
    kinds: Sequence[str]
        Operation kinds in order.

    Returns
    -------
    str
        Readable list with repeats collapsed, such as ``edited source
        organization ×3``.

    """

    parts: list[list] = []
    for kind in kinds:
        text = _OPERATIONS.get(kind, kind.replace("_", " "))
        if parts and parts[-1][0] == text:
            parts[-1][1] += 1
        else:
            parts.append([text, 1])
    return "; ".join(text + (f" ×{count}" if count > 1 else "")
                     for text, count in parts)


def _operations_by_turn(operations: Sequence[dict],
                        turns: int) -> tuple[list[str], str] | None:
    """Group recorded operations by the question they precede.

    Parameters
    ----------
    operations: Sequence[dict]
        Recorded operations with ``kind`` and ``status``, in order.
    turns: int
        Number of distinct saved turns of the same execution.

    Returns
    -------
    tuple[list[str], str] | None
        Description of the operations before each question and of those
        after the last one, or None when questions and saved turns do not
        correspond one to one.

    """

    asks = [op for op in operations if op.get("kind") in QUESTION_KINDS]
    if sum(op.get("status") == "completed" for op in asks) != turns:
        return None
    before, pending = [], []
    for op in operations:
        if op.get("kind") in QUESTION_KINDS:
            if op.get("status") == "completed":
                before.append(_describe_operations(pending))
                pending = []
        else:
            pending.append(":".join(str(op[key]) for key in (
                "kind", "operation") if op.get(key)))
    return before, _describe_operations(pending)


@dataclass(frozen=True)
class _RunInfo:
    """What the run reports say about one experiment's two executions.

    Attributes
    ----------
    turn_map: dict[str, str]
        Reference turn UUID to the matching replay turn UUID.
    numbered: bool
        Whether questions correspond one to one with saved turns, so that
        turn N is question QNN as in the analysis reports.
    reference_before: list[str] | None
        Operations before each reference question.
    replay_before: list[str] | None
        Operations before each replay question.
    after: tuple[str, str]
        Operations after the last question, for reference and replay.
    versions: str
        KíLín versions of both executions.
    outcome: str
        How the replay ended, when known.
    findings: dict[int, list[str]]
        Review findings by question number.
    general: list[str]
        Review findings not tied to one question.

    """

    turn_map: dict[str, str]
    numbered: bool
    reference_before: list[str] | None
    replay_before: list[str] | None
    after: tuple[str, str]
    versions: str
    outcome: str
    findings: dict[int, list[str]]
    general: list[str]


def _read_json(path: Path, kind: type = dict) -> dict | list:
    """Read a JSON report, or nothing when it is missing or unreadable.

    Parameters
    ----------
    path: pathlib.Path
        Report path.
    kind: type, optional
        Expected type of the whole report, dict or list. Defaults to dict.

    Returns
    -------
    dict | list
        Parsed report; empty when unavailable or of another type.

    """

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return kind()
    return data if isinstance(data, kind) else kind()


def _review_changes(first: object, second: object, path: str) -> list[str]:
    """Describe changed leaves of two recorded configuration values.

    Parameters
    ----------
    first: object
        Reference value from a review finding.
    second: object
        Replay value from the same finding.
    path: str
        Qualified setting name.

    Returns
    -------
    list[str]
        Deterministic descriptions of changed values only.

    """

    if type(first) is type(second) and first == second:
        return []
    if isinstance(first, dict) and isinstance(second, dict):
        changes = []
        for key in sorted(first.keys() | second.keys(), key=str):
            name = f"{path}.{key}" if path else str(key)
            if key not in first:
                changes.append(f"{name}: added {second[key]!r}")
            elif key not in second:
                changes.append(f"{name}: removed {first[key]!r}")
            else:
                changes.extend(_review_changes(first[key], second[key],
                                               name))
        return changes
    if isinstance(first, list) and isinstance(second, list):
        # Match named records by identity, not by their position.
        def identities(items: list) -> bool:
            """Tell whether records have unique string identifiers.

            Parameters
            ----------
            items: list
                Entries of one side.

            Returns
            -------
            bool
                Whether they can be matched by their ``id``.

            """

            return (all(isinstance(item, dict)
                        and isinstance(item.get("id"), str)
                        for item in items)
                    and len({item["id"] for item in items}) == len(items))

        if identities(first) and identities(second):
            left = {item["id"]: item for item in first}
            right = {item["id"]: item for item in second}
            changes = _review_changes(left, right, path)
            common = left.keys() & right.keys()
            before = [key for key in left if key in common]
            after = [key for key in right if key in common]
            if before != after:
                changes.append(f"{path}: order {before!r} -> {after!r}")
            return changes
        # Compare ordered entries without assuming they are hashable.
        matcher = SequenceMatcher(None, [repr(v) for v in first],
                                  [repr(v) for v in second], autojunk=False)
        changes = []
        for tag, a, b, c, d in matcher.get_opcodes():
            if tag == "equal":
                continue
            if tag == "replace" and b - a == d - c:
                for i, j in zip(range(a, b), range(c, d)):
                    changes.extend(_review_changes(first[i], second[j],
                                                   f"{path}[{i}]"))
            else:
                changes.append(f"{path}[{a}:{b}]: {first[a:b]!r} -> "
                               f"{second[c:d]!r} (replay [{c}:{d}])")
        return changes
    if (isinstance(first, str) and isinstance(second, str)
            and max(len(first), len(second)) > 120):
        # Keep whitespace in the tokens so whitespace-only edits survive.
        left = re.findall(r"\s+|\S+", first)
        right = re.findall(r"\s+|\S+", second)
        matcher = SequenceMatcher(None, left, right, autojunk=False)
        changes = []
        for tag, a, b, c, d in matcher.get_opcodes():
            if tag != "equal":
                old, new = "".join(left[a:b]), "".join(right[c:d])
                changes.append(f"{path}: {old!r} → {new!r}")
        return changes
    return [f"{path}: {first!r} → {second!r}"]


def _compact_review(message: str) -> str:
    """Format recorded setting differences without repeating equal values.

    Parameters
    ----------
    message: str
        Review message from a fresh or historical report.

    Returns
    -------
    str
        Compact review, or the unchanged message for unknown formats.

    """

    try:
        data = ast.literal_eval(message)
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return message
    if (not isinstance(data, dict)
            or not {"original", "replayed"} <= data.keys()):
        return message
    if "field" in data:
        path = str(data["field"])
    elif {"scope", "kind", "name", "status"} <= data.keys():
        path = f"{data['scope']}.{data['kind']}.{data['name']}"
    else:
        return message
    changes = _review_changes(data["original"], data["replayed"], path)
    if not changes:
        return message
    # Retain metadata outside the compared values for traceability.
    metadata = {key: value for key, value in data.items()
                if key not in ("original", "replayed", "field")}
    return "; ".join(changes) + (f" ({metadata!r})" if metadata else "")


def _saved_row(workspaces: Path, stem: str) -> dict:
    """Find what the last run recorded about one experiment.

    Parameters
    ----------
    workspaces: pathlib.Path
        Folder with the summary that ``batch.save_batch_summary`` writes.
    stem: str
        Experiment stem.

    Returns
    -------
    dict
        Result row, or an empty one when there is none.

    """

    for row in _read_json(workspaces / BATCH_SUMMARY[0], list):
        if (isinstance(row, dict)
                and row.get("experiment") == f"{stem}{ORIGINAL}"):
            return row
    return {}


def _run_info(workspaces: Path, stem: str, reference: _TurnIndex,
              replay: _TurnIndex | None, *,
              current: dict | None = None,
              comparison_data: dict | None = None) -> _RunInfo:
    """Collect run-level facts from the reports next to the workspaces.

    Uses ``<stem>_comparison.json`` (operations, turn matching, versions), the
    rows of the last run (how the replay ended) and ``<stem>_analysis.md``
    (review findings) when present; any missing report is skipped. During a
    run, its own results and comparison are used instead. Structured setting
    differences are compacted for display only.

    Parameters
    ----------
    workspaces: pathlib.Path
        Folder with the experiment's workspaces and reports.
    stem: str
        Experiment stem.
    reference: _TurnIndex
        Index of the reference execution.
    replay: _TurnIndex | None
        Index of the replay execution, or None.
    current: dict | None, optional
        Result row of this invocation. Defaults to None, for the saved
        reports of an earlier one.
    comparison_data: dict | None, optional
        Comparison of this invocation. Defaults to None.

    Returns
    -------
    _RunInfo
        Facts for the page header and the per-turn details.

    """

    files = ExperimentFiles(workspaces, stem)
    comparison = (
        (comparison_data or {}) if current is not None else
        _read_json(files.comparison)
        if replay is not None else {}
    )
    stale = False
    if current is None and replay is not None:
        for side, index in (("original", reference), ("replayed", replay)):
            catalog = (comparison.get(side) or {}).get("conversations")
            if isinstance(catalog, list):
                uuids = {uuid for chat in catalog
                         for uuid in chat.get("turn_uuids", [])}
                if uuids != set(index.numbers):
                    stale = True
        if stale:
            comparison = {}
    original = comparison.get("original") or {}
    replayed = comparison.get("replayed") or {}
    alignment = comparison.get("alignment") or {}
    turn_map = {
        key: value for key, value in (alignment.get("turn_uuids") or {}
                                      ).items()
        if key in reference.numbers
        and replay is not None and value in replay.numbers
    }
    grouped = _operations_by_turn(original.get("operations") or (),
                                  len(reference.ordered))
    replay_grouped = (_operations_by_turn(replayed.get("operations") or (),
                                          len(replay.ordered))
                      if replay is not None else None)
    result: dict = current or {}
    if current is None and not stale:
        result = _saved_row(workspaces, stem)
    versions = []
    environments = original.get("environments") or []
    if environments and isinstance(environments[0], dict):
        kilin = (environments[0].get("packages") or {}).get("kilin")
        if kilin:
            versions.append(f"reference KíLín {kilin}")
    environment = (((comparison.get("replay_execution") or {}).get(
        "recorded") or {}).get("environment")
        or (result.get("replay_execution") or {}).get("environment") or {})
    if not environment and current is not None:
        environment = ((result.get("replay_execution") or {}).get(
            "recorded") or {}).get("environment") or {}
    if replay is not None and environment.get("kilin_version"):
        text = f"replay KíLín {environment['kilin_version']}"
        if environment.get("git_revision"):
            text += f", commit {str(environment['git_revision'])[:7]}"
            if environment.get("git_dirty"):
                text += " with local changes"
        versions.append(text)
    outcome = ""
    if replay is not None:
        failed = [n for n, op in enumerate(
            [op for op in replayed.get("operations") or ()
             if op.get("kind") in QUESTION_KINDS], 1)
            if op.get("status") != "completed"]
        if result.get("replay_error"):
            outcome = "stopped: " + str(result["replay_error"])
        elif failed:
            outcome = f"stopped at Q{failed[0]:02d}"
        elif result.get("replay_status") or comparison:
            outcome = "completed"
        if failed and outcome.startswith("stopped: "):
            outcome = f"stopped at Q{failed[0]:02d}: " + outcome[9:]
    if current is not None:
        status = result.get("replay_status", "not requested")
        if result.get("replay_error"):
            outcome = "stopped: " + str(result["replay_error"])
        elif status == "completed":
            outcome = ("diagnostic (not strict)" if
                       result.get("interaction_policy") == "diagnostic"
                       else "completed (fresh)")
        elif status == "retained":
            outcome = "retained (not executed in this invocation)"
            if result.get("execution_status") == "diagnostic":
                outcome += "; diagnostic, not strict"
        elif status == "not requested":
            outcome = "not requested (historical inspection)"
        else:
            outcome = str(status)
    elif stale:
        outcome = "historical inspection; saved comparison does not match"
    elif outcome:
        outcome += " (historical report)"
    findings: dict[int, list[str]] = {}
    general = []
    if current is not None or (
            not stale and replay is not None
            and ("issue_groups" in result or "issues" in result)):
        groups = result.get("issue_groups") or [
            {"issues": [issue]} for issue in result.get("issues", [])
        ]
        for group in groups:
            number = group.get("question_number")
            target = (findings.setdefault(number, [])
                      if isinstance(number, int)
                      and number in reference.numbers.values()
                      else general)
            for issue in group["issues"]:
                if issue.get("severity") in ("review", "critical"):
                    target.append(_compact_review(
                        str(issue.get("message", ""))))
    elif not stale and replay is not None and files.analysis.is_file():
        for line in files.analysis.read_text(encoding="utf-8").splitlines():
            match = re.match(r"- REVIEW: (?:Q(\d+)\b[: ]*)?(.*)", line)
            if match and match[1]:
                findings.setdefault(int(match[1]), []).append(
                    _compact_review(match[2]))
            elif match:
                general.append(_compact_review(match[2]))
    return _RunInfo(
        turn_map=turn_map,
        numbered=grouped is not None,
        reference_before=grouped[0] if grouped else None,
        replay_before=replay_grouped[0] if replay_grouped else None,
        after=(grouped[1] if grouped else "",
               replay_grouped[1] if replay_grouped else ""),
        versions=" · ".join(versions),
        outcome=outcome,
        findings=findings,
        general=general,
    )


def _temperature_label(reference: dict, replay: dict) -> str:
    """Describe the recorded generation temperatures of two turns.

    Parameters
    ----------
    reference: dict
        Validated reference turn.
    replay: dict
        Matching replay turn.

    Returns
    -------
    str
        Shared temperature or reference and replay temperatures.

    """

    values = []
    for turn in (reference, replay):
        parameters = turn["parameters"]
        applied = parameters.get("generation_applied")
        temperature = (applied.get("temperature")
                       if isinstance(applied, dict) else None)

        # Fall back to the recorded model summary when the applied
        # generation settings are unavailable.
        if temperature is None:
            summary = parameters.get("model_summary") or ""
            match = re.search(r"\bT=(\d+(?:\.\d+)?)", summary)
            temperature = (
                f"{match.group(1)} (configured)" if match else None
            )

        values.append(
            str(temperature) if temperature is not None
            else "unavailable"
        )

    first, second = values
    if first == second:
        return f"T: {first}"
    return f"T: {first} → {second}"


def _answer_rows(reference: str, replay: str | None,
                 missing: str) -> list[tuple[str, str, str]]:
    """Show both answers, and the model's thoughts apart from them.

    Parameters
    ----------
    reference: str
        Saved answer of the reference, including any thoughts.
    replay: str | None
        The same of the replay, or None if it has no such turn.
    missing: str
        What stands in the place of the answer that the replay does not have.

    Returns
    -------
    list[tuple[str, str, str]]
        Label, reference cell and replay cell of each row: the folded
        thoughts, if there are any, and the answer. A label ends in ``≠`` if
        its two texts differ.

    """

    rows = []
    both = replay is not None
    first, second = extract_thinking(reference), extract_thinking(replay or "")
    if first or second:
        rows.append((
            "Thoughts" + " ≠" * (both and first != second),
            *(cell if cell == "—" else
              f"<details><summary>Show</summary>{cell}</details>"
              for cell in _marked_cells(first, second))))
    first, second = strip_thinking(reference), strip_thinking(replay or "")
    rows.append((
        "Answer" + " ≠" * (both and first != second),
        *(_marked_cells(first, second) if both
          else (_cell(first), missing))))
    return rows


def _compare_turn(reference: dict, replay: dict | None, title: str,
                  replayed: bool, details: tuple[dict, dict],
                  findings: Sequence[str] = (), comments: str = "—",
                  note: str = "") -> tuple[list[str], str, list[str]]:
    """Render one reference turn beside its repeat execution.

    Parameters
    ----------
    reference: dict
        Validated reference turn.
    replay: dict | None
        Matching replay turn, or None if there is none.
    title: str
        Turn title, such as ``Turn 3 · Q03``.
    replayed: bool
        Whether the experiment has a replay at all.
    details: tuple[dict, dict]
        Reference and replay cells from ``_detail_cells``.
    findings: Sequence[str], optional
        Review findings for this question. Defaults to ().
    comments: str, optional
        Formatted reviewer annotations for the original turn. Defaults to
        ``"—"``.
    note: str, optional
        Sentence below the status, from ``_replacement_note``. Defaults
        to "".

    Returns
    -------
    tuple[list[str], str, list[str]]
        Markdown lines, the status key (``same``, ``different``,
        ``question``, ``missing`` or ``unreplayed``) and the names of
        differing facts and details.

    """

    left, right = _fact_cells(reference), _fact_cells(replay)
    first, second = details
    differing = [] if replay is None else [
        label for key, label in _FACT_ROWS if left[key] != right[key]]
    differing += [] if replay is None else [
        (f"{label} ({_temperature_label(reference, replay)})"
         if key == "tokens" else label)
        for key, label in _DETAIL_ROWS
        if first[key] != second[key] and key not in _UNFLAGGED]
    if not replayed:
        status, text = "unreplayed", "Reference only: no replay yet"
    elif replay is None:
        status, text = "missing", "❌ Not reached in the replay"
    elif replay["question"] != reference["question"]:
        status, text = "question", "❌ Different question"
    elif replay["answer"] == reference["answer"]:
        status, text = "same", "✅ Same answer"
    else:
        status, text = "different", "⚠️ Different answer"
    if differing:
        text += " · differs in: " + ", ".join(differing)
    lines = [f"### {title}", "", f"**{text}**", "",
             *((note, "") if note else ()),
             _quote(reference["question"]), ""]
    for finding in findings:
        lines.extend([f"🔎 **Review:** {_cell(finding)}", ""])
    if findings:
        lines.append("")
    shared = [f"{label}: {left[key].replace('<br>', '; ')}"
              for key, label in _FACT_ROWS
              if left[key] and (replay is None or left[key] == right[key])]
    if shared:
        side = "Reference" if replay is None else "Both"
        lines += [f"{side} · " + " · ".join(shared), ""]
    rows = []
    if status == "question":
        rows.append(("Question ≠", *_marked_cells(
            reference["question"], replay["question"])))
    rows += [(f"{label} ≠", left[key] or "—", right[key] or "—")
             for key, label in _FACT_ROWS if label in differing]
    rows += _answer_rows(
        reference["answer"], None if replay is None else replay["answer"],
        "*Not reached*" if replayed else "*No replay*")
    rows.append(("User comments", comments, "—"))
    lines += ["| | Reference | Replay |", "| --- | --- | --- |"]
    lines += [f"| **{label}** | {one} | {two} |"
              for label, one, two in rows]
    detail_rows = [
        (label + (" ≠" if replay is not None and key not in _UNFLAGGED
                  and first[key] != second[key] else ""), first[key] or "—",
         second[key] or "—" if replay is not None else "—")
        for key, label in _DETAIL_ROWS if first[key] or second[key]]
    if detail_rows:
        lines += ["", "<details><summary>Details</summary>", "",
                  "| | Reference | Replay |", "| --- | --- | --- |"]
        lines += [f"| **{label}** | {one} | {two} |"
                  for label, one, two in detail_rows]
        lines += ["", "</details>"]
    lines += ["", f"[↑ Back to the list of turns](#{_anchor(_TURNS)})", ""]
    return lines, status, differing


def _workspace_links(original: Path, replay: Path | None, output: Path, *,
                     historical_reports: bool = False) -> str:
    """Link the reference and replay workspaces and their reports.

    Parameters
    ----------
    original: pathlib.Path
        Reference project directory.
    replay: pathlib.Path | None
        Replay project directory, or None.
    output: pathlib.Path
        Folder of the page, where relative links start.
    historical_reports: bool, optional
        Whether the reports were saved before the run that writes this page.
        Defaults to False.

    Returns
    -------
    str
        One Markdown line of relative links.

    """

    files = ExperimentFiles.beside(original)
    folder = Path(os.path.relpath(original.parent, output)).as_posix()
    links = [f"[reference]({folder}/{original.name}/)"]
    if replay is not None:
        links.append(f"[replay]({folder}/{replay.name}/)")
    for path, label in ((files.report, "comparison report"),
                        (files.analysis, "analysis")):
        if path.is_file():
            if historical_reports:
                label += " (saved)"
            links.append(f"[{label}]({folder}/{path.name})")
    return "Workspaces: " + " · ".join(links)


def _transcript(original: Path, recipe: Path | None, replay: Path | None,
                suite: _Suite, *, current: dict | None = None,
                comparison_data: dict | None = None,
                ) -> tuple[str, dict, list[str]]:
    """Render an experiment's reference and replay side by side.

    Parameters
    ----------
    original: pathlib.Path
        Reference project directory ending in ``_original``.
    recipe: pathlib.Path | None
        Notebook that recorded it, for the question labels, or None.
    replay: pathlib.Path | None
        Replay project directory. None shows the reference alone.
    suite: _Suite
        The suite's choices.
    current: dict | None, optional
        Result row of this invocation. Defaults to None.
    comparison_data: dict | None, optional
        Comparison of this invocation. Defaults to None.

    Returns
    -------
    tuple[str, dict, list[str]]
        Complete Markdown page, its status counts, and its rows for the
        overview of all comments.

    """

    stem = experiment_name(original.name)
    chats = load_chats(original)
    reference = _index_turns(chats)
    ordered = list(reference.ordered)
    targets = review_targets(ordered)
    comment_keys = list(targets)[1:]
    reviews = load_reviews(suite.comments, stem)
    replay_index, problem = None, None
    if replay is not None:
        try:
            replay_index = _index_turns(load_chats(replay))
        except ValueError as error:
            problem = str(error)
            replay_index = _TurnIndex((), {}, {})
    info = _run_info(original.parent, stem, reference, replay_index,
                     current=current, comparison_data=comparison_data)
    labels = _recipe_labels(recipe, suite.helpers) if recipe else {}
    title = _titles(ordered, labels, numbered=info.numbered)
    counts = {key: 0 for key in _STATUS_TEXT}
    counts.update(extra=0, facts=0, review=0, turns=len(ordered),
                  replayed=replay is not None)
    page = f"{stem}.md"
    overall = _comment_cell(reviews, "experiment", targets["experiment"])
    commented = [f"| [The whole experiment]({page}) | {overall} | |"
                 ] * (overall != "—")
    lines = [generated_marker(suite.script), "", f"# {stem}", ""]
    profile = _profile_line(original)
    if profile:
        lines += [profile, ""]
    lines += [_workspace_links(original, replay, suite.output,
                               historical_reports=current is not None), ""]
    run = []
    if info.versions:
        run.append("Runs: " + info.versions)
    if info.outcome:
        run.append("Replay " + info.outcome)
    if run:
        lines += [_cell(" · ".join(run)), ""]
    replayed = list(replay_index.ordered) if replay_index else []
    by_uuid = {t["conversation_turn_uuid"]: t for t in replayed}
    position = {turn["conversation_turn_uuid"]: index
                for index, turn in enumerate(ordered)}
    names = {chat.conversation_id: chat.name for chat in chats}
    sections, overview = [], []
    rendered: set[str] = set()
    matched: set[str] = set()
    for index, chat in enumerate(chats, start=1):
        heading = f"## Chat {index}: {chat.name}"
        sections += [heading + (" (deleted)" if chat.deleted else ""), ""]
        if chat.parent_conversation_id:
            parent = names.get(chat.parent_conversation_id, "an earlier chat")
            sections += [f"*Branch of “{parent}”.*", ""]
        shared = [turn["conversation_turn_uuid"] for turn in chat.turns
                  if turn["conversation_turn_uuid"] in rendered]
        if shared:
            sections += ["*Continues from "
                         + ", ".join(title(uuid) for uuid in shared)
                         + ", shown above.*", ""]
        if not chat.turns:
            sections += ["*No turns.*", ""]
        replaced = {turn["parameters"].get(REPLACES_FIELD)
                    for turn in chat.turns}
        for turn in chat.turns:
            uuid = turn["conversation_turn_uuid"]
            if uuid in rendered:
                continue
            rendered.add(uuid)
            at = position[uuid]
            if info.turn_map:
                other = by_uuid.get(info.turn_map.get(uuid))
            else:
                other = replayed[at] if at < len(replayed) else None
            if other is not None:
                matched.add(other["conversation_turn_uuid"])
            other_number = (
                replay_index.numbers[other["conversation_turn_uuid"]]
                if other is not None else None)
            details = (
                _detail_cells(turn, reference, info.reference_before[at]
                              if info.reference_before else ""),
                _detail_cells(other, replay_index or reference,
                              info.replay_before[other_number - 1]
                              if info.replay_before and other_number
                              else ""),
            )
            findings = info.findings.get(at + 1, []) if info.numbered else []
            comment = _comment_cell(reviews, comment_keys[at],
                                    targets[comment_keys[at]])
            body, status, differing = _compare_turn(
                turn, other, title(uuid), replay is not None, details,
                findings, comment, _replacement_note(turn, chat, title))
            sections += body
            if comment != "—":
                commented.append(_comment_row(
                    page, title(uuid), turn["question"], comment,
                    _STATUS_TEXT[status]))
            counts[status] += 1
            counts["facts"] += bool(differing)
            counts["review"] += bool(findings)
            note = _STATUS_TEXT[status] + (
                " · " + ", ".join(differing) if differing else "")
            if uuid in replaced:
                note += " · replaced"
            if findings:
                note += " · 🔎 review"
            link = f"[{title(uuid)}](#{_anchor(title(uuid))})"
            overview.append(f"| {link} | {note} | "
                            f"{_cell(_shorten(turn['question']))} |")
    extra = [turn for turn in replayed
             if turn["conversation_turn_uuid"] not in matched]
    if extra and replay is not None:
        counts["extra"] = len(extra)
        sections += ["## Only in the replay", ""]
        for turn in extra:
            number = replay_index.numbers[turn["conversation_turn_uuid"]]
            sections += [f"### Replay turn {number}", "",
                         _quote(turn["question"]), "",
                         "| | Replay |", "| --- | --- |",
                         *(f"| **{label}** | {cell} |" for label, cell, _
                           in _answer_rows(turn["answer"], None, "")), ""]
    after = [(label, text) for label, text in zip(
        ("Reference", "Replay"), info.after) if text]
    if after:
        sections += ["*After the last question:* " + " · ".join(
            f"{label}: {text}" for label, text in after), ""]
    # A missing question must not silently attach to a different question.
    historical = sorted({key for comments in reviews.values()
                         for key in comments if key not in targets})
    if historical:
        sections += ["## Historical user comments", ""]
        for key in historical:
            record = next(comments[key] for comments in reviews.values()
                          if key in comments)
            question = _comment_text(record["question"])
            comment = _comment_cell(reviews, key, None)
            sections += [f"**{record['question_id']} (saved):** {question}",
                         "", comment, ""]
            commented.append(f"| {record['question_id']} (saved): "
                             f"{question} | {comment} | |")
    turns = f"{len(ordered)} turn{'s' if len(ordered) != 1 else ''}"
    if replay is None:
        summary = (f"{turns} · No replay yet: the reference execution is "
                   "shown alone.")
    else:
        unmatched = counts["question"] + counts["missing"]
        summary = (f"{turns}: {counts['same']} same, "
                   f"{counts['different']} different answers, "
                   f"{unmatched} not matched")
        if counts["extra"]:
            summary += f", {counts['extra']} only in the replay"
        if problem:
            summary += f" · The replay could not be read: {_cell(problem)}"
    lines += [summary, ""]
    for finding in info.general:
        lines.extend([f"🔎 **Review:** {_cell(finding)}", ""])
    if info.general:
        lines.append("")
    if replay is not None:
        lines += ["Facts that match are listed once above each table; "
                  "rows marked ≠ differ. In similar answers, <del>removed"
                  "</del> and <ins>added</ins> words are marked. Open "
                  "*Details* under a turn for its context, memory, "
                  "retrieval, coverage, source versions, tool results and "
                  "generation settings; any that differ are named in the "
                  "turn's status.", ""]
    lines += ["## Experiment-level user comments", "", overall, ""]
    if overview:
        lines += [f"## {_TURNS}", "",
                  "| Turn | Status | Question |", "| --- | --- | --- |",
                  *overview, ""]
    else:
        lines += ["*No saved conversations.*", ""]
    text = "\n".join(lines + sections).rstrip("\n") + "\n"
    return text, counts, commented


def render_transcript(
    original: str | Path, recipe: str | Path | None = None,
    replay: str | Path | None = None, *, output: str | Path | None = None,
    comments: str | Path | None = None,
    question_helpers: Mapping[str, int] | None = None,
    script: str | None = None,
) -> str:
    """Render one experiment's transcript without writing it.

    Parameters
    ----------
    original: str | pathlib.Path
        Reference project directory ending in ``_original``.
    recipe: str | pathlib.Path | None, optional
        Notebook that recorded it, for the question labels. Defaults to None.
    replay: str | pathlib.Path | None, optional
        Replay project directory. Defaults to None, which shows the reference
        alone.
    output: str | pathlib.Path | None, optional
        Folder in which the page will be, for its relative links. Defaults to
        None, for ``transcripts`` beside the folder of the workspaces.
    comments: str | pathlib.Path | None, optional
        Folder with the reviewers' comments. Defaults to None, for
        ``comments`` beside the folder of the workspaces.
    question_helpers: Mapping[str, int] | None, optional
        See ``export_transcripts``. Defaults to None.
    script: str | None, optional
        See ``export_transcripts``. Defaults to None.

    Returns
    -------
    str
        Complete Markdown page ending in a newline.

    Raises
    ------
    ValueError
        If a conversation of the reference or a comment file is invalid.

    """

    original = Path(original)
    suite = _suite(original.parent, output=output, comments=comments,
                   question_helpers=question_helpers, script=script)
    return _transcript(original, None if recipe is None else Path(recipe),
                       None if replay is None else Path(replay), suite)[0]


def _index(rows: Sequence[tuple[str, dict]], comments: Mapping[str, str],
           suite: _Suite) -> str:
    """Render the index of the transcripts.

    Parameters
    ----------
    rows: Sequence[tuple[str, dict]]
        Experiment stem and the status counts of its transcript.
    comments: Mapping[str, str]
        Sections of the overview of all comments, by experiment stem.
    suite: _Suite
        The suite's choices.

    Returns
    -------
    str
        Markdown index ending in a newline.

    """

    text = ("Each page shows the reference execution of an experiment "
            "beside its repeat (replay) execution, turn by turn.")
    if comments:
        text += (f" [{_COMMENTS}]({_COMMENTS}) lists all comments of the "
                 "reviewers.")
    if suite.command:
        text += (f" Regenerate with `{suite.command}`; review changes "
                 f"with `git diff {suite.output.name}/`.")
    lines = [generated_marker(suite.script), "", "# Transcripts", "",
             text, "",
             "| Experiment | Turns | Same | Different | Not matched "
             "| Other facts differ | Comments |",
             "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for stem, c in rows:
        if c["replayed"]:
            unmatched = c["question"] + c["missing"] + c["extra"]
            cells = (f"{c['same']} | {c['different']} | {unmatched} "
                     f"| {c['facts']}")
        else:
            cells = "no replay | | |"
        written = ""
        if stem in comments:
            written = (f" [{_comment_counts(comments[stem])}]"
                       f"({_COMMENTS}#{_anchor(stem)})")
        lines.append(f"| [{stem}]({stem}.md) | {c['turns']} | {cells} "
                     f"|{written} |")
    return "\n".join(lines) + "\n"


def _comments_page(comments: Mapping[str, str], suite: _Suite) -> str:
    """Render the overview of all comments.

    Parameters
    ----------
    comments: Mapping[str, str]
        Its sections, by experiment stem; at least one.
    suite: _Suite
        The suite's choices.

    Returns
    -------
    str
        Markdown page ending in a newline.

    """

    lines = [generated_marker(suite.script), "", "# Comments", "",
             f"[All transcripts]({_INDEX})", "",
             _comment_counts("\n".join(comments.values()))
             + ". A stale comment was written for an answer that has changed "
             "since. *Replay* says whether the last repeat execution gave "
             "the same answer as the reference.", ""]
    for stem, section in sorted(comments.items()):
        lines += [f"## {stem}", "", section, ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def _saved_comments(page: str) -> dict[str, str]:
    """Read the sections of a saved overview.

    Parameters
    ----------
    page: str
        Text from ``_comments_page``.

    Returns
    -------
    dict[str, str]
        The sections by experiment stem.

    """

    return {stem: section.strip("\n") for stem, _, section in (
        part.partition("\n") for part in page.split("\n## ")[1:])}


def _merged_index(index: str, old: str, selected: set[str],
                  failed: set[str]) -> str:
    """Keep the index entries of experiments that were not exported.

    Parameters
    ----------
    index: str
        New index, with the exported experiments only.
    old: str
        Saved index.
    selected: set[str]
        Experiments that were to be exported.
    failed: set[str]
        Those of them whose page could not be made.

    Returns
    -------
    str
        New index with the other saved entries, without reading their
        workspaces.

    """

    def stem(line: str) -> str:
        """Read the experiment of one index entry.

        Parameters
        ----------
        line: str
            Table row that begins with a link.

        Returns
        -------
        str
            Experiment stem.

        """

        return line.split("]", 1)[0][3:]

    retained = [line for line in old.splitlines()
                if line.startswith("| [")
                and (stem(line) not in selected or stem(line) in failed)]
    lines = index.splitlines()
    entries = [line for line in lines if line.startswith("| [")]
    header = [line for line in lines if not line.startswith("| [")]
    return "\n".join(header + sorted(entries + retained)) + "\n"


def _shows_replay(current: dict | None) -> bool:
    """Tell whether an existing replay belongs on the page.

    A replay of an earlier run must never look like a failed attempt of this
    one. A replay that this run started and that then stopped is current: the
    page shows the turns that it reached.

    Parameters
    ----------
    current: dict | None
        Result row of this invocation, or None when saved workspaces are
        only inspected.

    Returns
    -------
    bool
        Whether to show the replay workspace, if there is one.

    """

    if current is None:
        return True
    status = current.get("replay_status")
    return (
        status in ("completed", "retained")
        or (status == "error" and current.get("replay_execution") is not None)
        or (status == "not requested" and current.get("snapshot") == "current")
    )


def export_transcripts(
    workspaces: str | Path, *, output: str | Path | None = None,
    comments: str | Path | None = None,
    stems: Iterable[str] | None = None, check: bool = False,
    results: Iterable[dict] | None = None,
    comparisons: Mapping[str, dict] | None = None,
    errors: list[dict] | None = None,
    question_helpers: Mapping[str, int] | None = None,
    script: str | None = None,
) -> list[Path]:
    """Write or check the transcripts of the recorded experiments.

    Parameters
    ----------
    workspaces: str | pathlib.Path
        Folder with the ``<stem>_original`` and ``<stem>_replay`` workspaces,
        their reports and recipes.
    output: str | pathlib.Path | None, optional
        Folder for the pages. Defaults to None, for ``transcripts`` beside
        the folder of the workspaces.
    comments: str | pathlib.Path | None, optional
        Folder with the reviewers' comments. Defaults to None, for
        ``comments`` beside the folder of the workspaces.
    stems: Iterable[str] | None, optional
        Experiments to export. The index and the overview of the comments
        keep their other entries. Defaults to None, for all of them; then
        generated pages whose reference no longer exists are removed.
    check: bool, optional
        Only report what is out of date; write nothing. Defaults to False.
    results: Iterable[dict] | None, optional
        Result rows of this invocation, from ``batch.run_batch``. They decide
        how a replay ended and whether it is current. Defaults to None, which
        reads the saved reports instead, among them ``_batch_summary.json``.
    comparisons: Mapping[str, dict] | None, optional
        Comparisons of this invocation by stem, from ``batch.run_batch``.
        Defaults to None.
    errors: list[dict] | None, optional
        Receives ``experiment`` and ``error`` of every page that could not be
        made, and the others are still written. Defaults to None, which
        raises the first error.
    question_helpers: Mapping[str, int] | None, optional
        The suite's own recipe functions that ask a question, with the
        position of the label among their arguments; the question follows it.
        ``{"ask_twice": 1}`` stands for ``ask_twice(recorder, "Q01",
        "Which ...?")``. ``Recorder.ask`` and ``recipe_support.ask_report``
        are always known. Defaults to None.
    script: str | None, optional
        The suite's own script that writes the pages, named in them so that
        readers know how to renew them. Defaults to None, which names KíLín.

    Returns
    -------
    list[pathlib.Path]
        Files that were (or, when checking, would be) written or removed.

    Raises
    ------
    ValueError
        If a recording or comment file is invalid and ``errors`` is None.

    """

    workspaces = Path(workspaces)
    suite = _suite(workspaces, output=output, comments=comments,
                   question_helpers=question_helpers, script=script)
    selected = None if stems is None else set(stems)
    current_rows = None if results is None else {
        experiment_name(row["experiment"]): row
        for row in results
    }
    expected: dict[Path, str] = {}
    rows, failed, commented = [], set(), {}
    for stem, original in references(workspaces).items():
        if not original.is_dir() or (
                selected is not None and stem not in selected):
            continue
        current = (None if current_rows is None else
                   current_rows.get(stem, {"replay_status": "not requested"}))
        files = ExperimentFiles(workspaces, stem)
        data = (comparisons or {}).get(stem)
        if current is not None and current.get("snapshot") == "saved":
            data = None
        try:
            text, counts, comment_rows = _transcript(
                original, files.recipe,
                files.replay if _shows_replay(current)
                and files.replay.is_dir() else None,
                suite, current=current, comparison_data=data,
            )
        except Exception as error:
            if errors is None:
                raise
            errors.append({"experiment": stem, "error": str(error)})
            failed.add(stem)
            continue
        rows.append((stem, counts))
        if comment_rows:
            commented[stem] = "\n".join([
                "| Question | Comment | Replay |", "| --- | --- | --- |",
                *comment_rows])
        expected[suite.output / f"{stem}.md"] = text
    marker = generated_marker(suite.script)
    overview, saved = suite.output / _COMMENTS, {}
    if selected is not None and overview.is_file():
        page = overview.read_text(encoding="utf-8")
        saved = _saved_comments(page) if page.startswith(marker) else {}
        commented.update((stem, section) for stem, section in saved.items()
                         if stem not in selected or stem in failed)
    index = _index(rows, commented, suite)
    saved_index = suite.output / _INDEX
    if selected is not None and saved_index.is_file():
        index = _merged_index(index, saved_index.read_text(encoding="utf-8"),
                              selected, failed)
    expected[saved_index] = index
    if commented:
        expected[overview] = _comments_page(commented, suite)
    changed = [path for path, text in expected.items()
               if not path.is_file()
               or path.read_text(encoding="utf-8") != text]
    stale = []
    if selected is None and suite.output.is_dir():
        stale = [path for path in sorted(suite.output.glob("*.md"))
                 if path not in expected
                 and path.read_text(encoding="utf-8").startswith(marker)]
    elif saved and not commented:
        stale = [overview]
    if not check:
        suite.output.mkdir(exist_ok=True)
        for path in changed:
            path.write_text(expected[path], encoding="utf-8", newline="\n")
        for path in stale:
            path.unlink()
    return changed + stale


def main(arguments: Sequence[str] | None = None) -> int:
    """Write or check transcripts from the command line.

    Parameters
    ----------
    arguments: Sequence[str] | None, optional
        Arguments without the name of the program. Defaults to None, for
        those of the process.

    Returns
    -------
    int
        1 if ``--check`` finds pages that are out of date, otherwise 0.

    """

    parser = argparse.ArgumentParser(
        prog=_COMMAND, description="Write the transcripts of a test suite.")
    parser.add_argument("--check", action="store_true",
                        help="only report what is out of date")
    parser.add_argument("--workspaces", default="workspaces", type=Path,
                        help="folder with the workspaces (default: "
                             "workspaces in this folder)")
    parser.add_argument("experiments", nargs="*",
                        help="names of experiments; all if none is given")
    options = parser.parse_args(arguments)
    if not options.workspaces.is_dir():
        parser.error(f"no such folder: {options.workspaces}")
    unknown = [stem for stem in options.experiments if not
               ExperimentFiles(options.workspaces, stem).original.is_dir()]
    if unknown:
        parser.error(f"nothing recorded for: {', '.join(unknown)}")
    paths = export_transcripts(options.workspaces, check=options.check,
                               stems=options.experiments or None)
    for path in paths:
        print("Out of date:" if options.check else "Updated:", path)
    if not paths:
        print("Transcripts are up to date.")
    return 1 if options.check and paths else 0


if __name__ == "__main__":
    sys.exit(main())
