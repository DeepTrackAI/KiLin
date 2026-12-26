"""Tool ``project_inventory``: exact facts about the project's files.

Questions such as "how many papers are in this project?", "list the PDFs
in papers", or "which files could not be read?" are about the project, not
its content. Ranked retrieval cannot count, and a model guessing from a few
passages gets them wrong. This tool answers from the source manifest (every
selected file and its size) and the index (which files have searchable
text, and in how many parts), and Python writes the answer. No model is
called.

The question can narrow the listing: file types it names ("PDFs",
"markdown", "notebooks", ".py") and folders it names ("in papers"), which can
be a folder that the user added or any folder in it. Counts are of files; the
answer says so, because a folder of PDFs may hold tutorials as well as
papers. Type and folder words are matched literally; the tool does not
understand other descriptions of files ("the long ones", "last year's").

Key Features
------------

- **Counts**

    Files by type and by folder. A file counts for the first folder inside
    the one that the user added, or for the added folder itself. Files that
    were added one by one are at the "(top level)".

- **Coverage**

    Which selected files have no searchable text.

- **Listing**

    Matching files with their parts and size, when the question asks for
    a list or narrows by type or folder.

Module Structure
----------------

- ``InventorySettings``

    Settings of ``project_inventory`` in a project type.

- ``parse_settings``

    Validate ``project_inventory`` settings from a project type.

- ``file_types_in``

    Return the file suffixes a question names.

- ``run``

    Answer a question about the project's files from exact counts.

Examples
--------
>>> from kilin.tools.project_inventory import file_types_in
>>> file_types_in("list the PDFs and notebooks")
('.pdf', '.ipynb')

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re

from kilin.languages import counted
from kilin.tools import (
    ToolContext,
    ToolRequest,
    ToolResult,
    check_int,
    reject_unknown,
)
from kilin.tools._shared.paths import short_names
from kilin.tools._shared.planning import number_of
from . import _configuration as _config
from .languages import MESSAGES as _WORDS

__all__ = [
    "InventorySettings",
    "file_types_in",
    "parse_settings",
    "run",
]


@dataclass(frozen=True, slots=True)
class InventorySettings:
    """Settings of ``project_inventory`` in a project type.

    Attributes
    ----------
    max_listed: int
        Files listed by name (1-2000); counts include all.
    max_folders: int
        Folders shown in the per-folder counts (1-100).

    """

    max_listed: int = _config.DEFAULT_MAX_LISTED
    max_folders: int = _config.DEFAULT_MAX_FOLDERS


def parse_settings(data: dict, where: str) -> InventorySettings:
    """Validate ``project_inventory`` settings from a project type.

    Parameters
    ----------
    data: dict
        Settings from the intent's ``tool`` object, without ``name``.
    where: str
        Location for errors.

    Returns
    -------
    InventorySettings
        Validated settings.

    Raises
    ------
    ValueError
        If a setting is unknown or out of range.

    """

    reject_unknown(where, data, ("max_listed", "max_folders"))

    defaults = InventorySettings()
    return InventorySettings(
        max_listed=check_int(
            where, data, "max_listed", defaults.max_listed, 1, 2000
        ),
        max_folders=check_int(
            where, data, "max_folders", defaults.max_folders, 1, 100
        ),
    )


def file_types_in(question: str) -> tuple[str, ...]:
    """Return the file suffixes a question names.

    Parameters
    ----------
    question: str
        The question.

    Returns
    -------
    tuple[str, ...]
        Suffixes such as ``(".pdf",)`` for "list the PDFs" or ".pdf"; empty
        when the question names no type.

    """

    found: list[str] = []
    text = question.casefold()

    if _WORDS.TEXT_FILES.search(text):
        found.append(".txt")
    if _WORDS.WORD_FILES.search(text):
        found.extend((".doc", ".docx"))
    if _WORDS.R_FILES.search(text):
        found.append(".r")

    for word in re.findall(r"\.?[a-z]+", text):
        if word.startswith(".") and word in _WORDS.TYPE_NAMES:
            found.append(word)
        for suffix in _WORDS.TYPE_WORDS.get(word.lstrip("."), ()):
            found.append(suffix)

    return tuple(dict.fromkeys(found))


def run(
    settings: InventorySettings, request: ToolRequest, context: ToolContext
) -> ToolResult:
    """Answer a question about the project's files from exact counts.

    Parameters
    ----------
    settings: InventorySettings
        The intent's settings.
    request: ToolRequest
        The question.
    context: ToolContext
        KíLín's services (``source_files`` and ``chunks``).

    Returns
    -------
    ToolResult
        Counts, coverage, and (when asked or narrowed) a file list. A
        question about files that could not be read gets only those. No
        model is called and no evidence is cited.

    """

    context.progress("Counting the project's files")
    sizes = context.source_files()
    parts = Counter(chunk.path for chunk in context.chunks)
    files = sorted(set(sizes) | set(parts), key=str)
    names = short_names(files)
    unsearchable = [path for path in files if not parts.get(path)]
    type_counts = Counter(path.suffix.lower() for path in files)
    folder_counts = Counter(_folder(path) for path in files)

    folder_names = short_names(sorted(
        {folder for path in files for folder in path.parents} - {Path()}
    ))

    types = file_types_in(request.question)
    named = _named_folders(request.question, folder_names)
    named_folders = [folder_names[folder] for folder in sorted(named)]
    unreadable_question = bool(
        _WORDS.UNREADABLE_WORDS.search(request.question))
    if unreadable_question:
        # The "No searchable text" section already lists them.
        selected = unsearchable
    else:
        selected = [
            path
            for path in files
            if (not types or path.suffix.lower() in types)
            and (not named or not named.isdisjoint(path.parents))
        ]

    lines = [_headline(files, unsearchable)]
    lines += ["", _WORDS.BY_TYPE, ""]
    lines += [
        f"- {_type_name(suffix)}: {count}"
        for suffix, count in type_counts.most_common()
    ]
    if len(folder_counts) > 1:
        lines += _folder_lines(
            files, folder_counts, folder_names, settings.max_folders
        )
    if unsearchable:
        lines += ["", _WORDS.WITHOUT_TEXT, ""]
        lines += [f"- {names[path]}" for path in unsearchable]

    narrowed = bool(types or named_folders)
    if not unreadable_question and (
        narrowed or _WORDS.LIST_WORDS.search(request.question)
    ):
        title = _selection_title(len(selected), types, named_folders)
        lines += ["", f"**{title}**", ""]
        for path in selected[: settings.max_listed]:
            size = _size(sizes.get(path))
            count = parts.get(path, 0)
            note = (counted(count, _WORDS.PARTS) if count
                    else _WORDS.NOT_SEARCHABLE)
            lines.append(f"- {names[path]} ({note}{size})")
        if len(selected) > settings.max_listed:
            lines.append(
                _WORDS.MORE_FILES.format(
                    number=len(selected) - settings.max_listed)
            )

    lines += [
        "",
        _WORDS.NOTE,
    ]

    summary: dict[str, object] = {
        "name": "project_inventory",
        "files": len(files),
        "searchable_files": len(files) - len(unsearchable),
        "unsearchable_files": [path.as_posix() for path in unsearchable],
        "types": dict(type_counts),
        "folders": {folder_names.get(folder, ""): count
                    for folder, count in folder_counts.items()},
        "filter_types": list(types),
        "filter_folders": named_folders,
        "selected": len(selected),
        "asked_about_unreadable": unreadable_question,
    }
    context.trace.emit(
        "tool.project_inventory.result",
        component="tool",
        data={key: value for key, value in summary.items() if key != "name"},
        turn_id=context.trace_turn_id,
    )
    context.done(
        f"Counted {number_of(len(files), 'file')}", evidence_count=0
    )
    answer = "\n".join(lines) if files else _WORDS.NO_FILES
    return ToolResult(answer, (), summary)


def _headline(files: Sequence[Path], unsearchable: Sequence[Path]) -> str:
    """Write the first line: how many files, and how many are searchable.

    Parameters
    ----------
    files: Sequence[Path]
        All files.
    unsearchable: Sequence[Path]
        Those without searchable text.

    Returns
    -------
    str
        The sentence.

    """

    if unsearchable:
        return counted(
            len(files), _WORDS.SOME_SEARCHABLE, others=len(unsearchable),
            searchable=len(files) - len(unsearchable),
        )

    return counted(len(files), _WORDS.ALL_SEARCHABLE)


def _folder_lines(
    files: Sequence[Path], folder_counts: Counter[Path],
    names: Mapping[Path, str], max_folders: int,
) -> list[str]:
    """Write the "By folder" section: the largest folders and their types.

    Parameters
    ----------
    files: Sequence[pathlib.Path]
        Every project file.
    folder_counts: Counter[pathlib.Path]
        Files per folder (see ``_folder``).
    names: Mapping[pathlib.Path, str]
        How to name each folder.
    max_folders: int
        Folders shown; the rest are counted in one closing line.

    Returns
    -------
    list[str]
        Markdown lines, starting with a blank line.

    """

    lines = ["", _WORDS.BY_FOLDER, ""]
    for folder, count in folder_counts.most_common(max_folders):
        kinds = Counter(
            _type_name(path.suffix.lower())
            for path in files
            if _folder(path) == folder
        )
        detail = ", ".join(f"{n} {kind}" for kind, n in kinds.items())
        name = names.get(folder, _WORDS.TOP_LEVEL)
        lines.append(f"- {name}: {count} ({detail})")

    if len(folder_counts) > max_folders:
        lines.append(
            counted(len(folder_counts) - max_folders, _WORDS.MORE_FOLDERS)
        )

    return lines


def _selection_title(
    number: int, types: Sequence[str], named_folders: Sequence[str]
) -> str:
    """Name the listed files, such as "3 PDF files in papers".

    Parameters
    ----------
    number: int
        How many there are.
    types: Sequence[str]
        Suffixes that the question names.
    named_folders: Sequence[str]
        Folders that the question names.

    Returns
    -------
    str
        The title.

    """

    names = ", ".join(_type_name(suffix) for suffix in types)
    title = (counted(number, _WORDS.FILES_OF_TYPE, types=names) if names
             else counted(number, _WORDS.FILES))
    if named_folders:
        title = _WORDS.IN_FOLDERS.format(
            files=title, folders=", ".join(named_folders))

    return title


def _named_folders(
    question: str, folders: Collection[Path]
) -> set[Path]:
    """Return the folders that a question names.

    Parameters
    ----------
    question: str
        The question.
    folders: Collection[pathlib.Path]
        All folders of the project.

    Returns
    -------
    set[pathlib.Path]
        The folders whose name or end of the path ("Data/raw") is in the
        question, ignoring case, without those inside another one of them.
        A name must stand there as that of a folder ("in Data", "the Data
        folder"). Only for the first folders inside an added one, it can
        stand anywhere ("list the tutorials"), unless it also means a type
        of file or the project.

    """

    text = question.casefold()
    named: set[Path] = set()
    for folder in sorted(folders):
        parts = folder.as_posix().casefold().split("/")
        anywhere = len(parts) == 2 and not (
            parts[-1] in _WORDS.NO_FOLDERS or parts[-1] in _WORDS.TYPE_WORDS
        )
        for size in range(1, len(parts) + 1):
            name = "/".join(parts[-size:])
            if name not in text:
                break
            name = re.escape(name)
            pattern = (rf"(?<![\w/]){name}(?!\w|/\w)"
                       if anywhere or size > 1
                       else _WORDS.AS_FOLDER.format(name=name))
            if re.search(pattern, text):
                if named.isdisjoint(folder.parents):
                    named.add(folder)
                break

    return named


def _folder(path: Path) -> Path:
    """Return the folder that counts for a file.

    Parameters
    ----------
    path: Path
        Path of the file in the project's sources. Its first part is the
        file or folder that the user added.

    Returns
    -------
    Path
        First folder inside the added folder, or the added folder for a file
        that is directly in it; ``Path()`` for a file that was added on its
        own.

    """

    return Path(*path.parts[:-1][:2])


def _type_name(suffix: str) -> str:
    """Name a suffix for the answer, such as "PDF" for ``.pdf``.

    Parameters
    ----------
    suffix: str
        Suffix with its dot, in lower case; ``""`` for a file without one.

    Returns
    -------
    str
        The name, or the suffix when it has none.

    """

    return _WORDS.TYPE_NAMES.get(suffix, suffix or _WORDS.NO_ENDING)


def _size(size: int | None) -> str:
    """Write a file size such as ", 2.0 kB"; "" when unknown or zero.

    Parameters
    ----------
    size: int | None
        Bytes; None when unknown.

    Returns
    -------
    str
        The size with a comma in front, to stand behind other text.

    """

    if not size:
        return ""

    for unit, scale in (("GB", 2**30), ("MB", 2**20), ("kB", 2**10)):
        if size >= scale:
            return f", {size / scale:.1f} {unit}"

    return f", {size} B"
