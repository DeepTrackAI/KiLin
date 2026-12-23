"""Store the comments of reviewers on the answers of recorded experiments.

A transcript shows what an experiment answered. Whether an answer is good is
a judgement of the people who read it, and it has to survive every new
transcript. Comments are therefore kept in files of their own, one for each
experiment and reviewer, and refer to the reference recording only.

Key Features
------------
- A comment belongs to a question by its exact text, and to the answer it was
  written for. It is recognized as stale when that answer changes.
- A comment whose question is gone is kept as a historical one and is never
  attached to another question.
- Replays and new transcripts never change a comment.
- Files are written atomically, and an edit that was made meanwhile in
  another session is refused instead of overwritten.

Module Structure
----------------
- ``Target``, ``review_targets``

    What can be commented on in a recording: the experiment as a whole and
    each of its questions.

- ``load_reviews``, ``usernames``

    The saved comments, and who wrote them.

- ``update_comments``, ``save_review``

    Apply edits in memory, then save one reviewer's file.

Examples
--------
>>> from kilin.system_testing.transcript_comments import (
...     review_targets, update_comments,
... )
>>> targets = review_targets([{"question": "Why?", "answer": "Because."}])
>>> comments = update_comments({}, targets, {"experiment": "Fine."})
>>> comments["experiment"]["text"]
'Fine.'

"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

__all__ = [
    "Target", "review_targets", "load_reviews", "save_review",
    "update_comments", "usernames",
]

_HASH = re.compile(r"[0-9a-f]{64}")
_KEY = re.compile(r"([0-9a-f]{64}):[1-9][0-9]*")
_USERNAME = re.compile(r"[a-z0-9_-]+")
_STEM = re.compile(r"[A-Za-z0-9_-]+")


@dataclass(frozen=True)
class Target:
    """Something in a reference recording that can be commented on.

    Attributes
    ----------
    original_sha256: str
        Hash of the exact answer, or of all questions and answers for the
        experiment as a whole.
    question: str | None
        Text of the question; None for the experiment as a whole.
    question_id: str | None
        Chronological number such as ``Q03``, for display and for comments
        whose question no longer exists.

    """

    original_sha256: str
    question: str | None = None
    question_id: str | None = None


def _digest(text: str) -> str:
    """Hash the exact text, without normalizing it.

    Parameters
    ----------
    text: str
        Question, answer or serialized experiment.

    Returns
    -------
    str
        Hexadecimal SHA-256 of its UTF-8 encoding.

    """

    return sha256(text.encode("utf-8")).hexdigest()


def review_targets(turns: Iterable[dict]) -> dict[str, Target]:
    """List what can be commented on in a reference recording.

    Parameters
    ----------
    turns: Iterable[dict]
        The recording's distinct turns in chronological order, each with a
        ``question`` and an ``answer``. Turns that a branch copied from its
        parent appear once.

    Returns
    -------
    dict[str, Target]
        The experiment under ``"experiment"``, then one target for each
        turn. A turn's key is the hash of its question and the number of its
        occurrence among equal questions.

    """

    targets = {}
    occurrences = Counter()
    pairs = []
    for number, turn in enumerate(turns, 1):
        question, answer = turn["question"], turn["answer"]
        pairs.append([question, answer])
        digest = _digest(question)
        occurrences[digest] += 1
        key = f"{digest}:{occurrences[digest]}"
        targets[key] = Target(_digest(answer), question, f"Q{number:02d}")
    overall = Target(_digest(json.dumps(
        pairs, ensure_ascii=False, separators=(",", ":"))))
    return {"experiment": overall, **targets}


def _validate_name(value: str, pattern: re.Pattern, name: str) -> None:
    """Reject identifiers that cannot safely form a file name.

    Parameters
    ----------
    value: str
        Experiment stem or username.
    pattern: re.Pattern
        Characters that it may contain.
    name: str
        What the value is, for the error message.

    Raises
    ------
    ValueError
        If the value is no text or contains other characters.

    """

    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"Invalid {name}: {value!r}.")


def _path(directory: Path, stem: str, username: str) -> Path:
    """Build the path of one reviewer's file inside the comments folder.

    Parameters
    ----------
    directory: pathlib.Path
        Folder with the comments.
    stem: str
        Experiment stem.
    username: str
        Reviewer.

    Returns
    -------
    pathlib.Path
        ``<stem>_<username>.json`` in the folder.

    Raises
    ------
    ValueError
        If a name is invalid, or the folder or file is a link or the folder
        is something else.

    """

    _validate_name(stem, _STEM, "experiment")
    _validate_name(username, _USERNAME, "username")
    path = directory / f"{stem}_{username}.json"
    if (directory.is_symlink() or directory.is_junction()
            or path.is_symlink() or path.is_junction()):
        raise ValueError(f"Linked comments path: {path}")
    if directory.exists() and not directory.is_dir():
        raise ValueError(f"Expected comments directory: {directory}")
    return path


def _validate_comments(comments: dict) -> None:
    """Require complete and consistent comments before reading or writing.

    Parameters
    ----------
    comments: dict
        Comment records by target key.

    Raises
    ------
    ValueError
        If a key or record is malformed, empty or inconsistent.

    """

    if not isinstance(comments, dict):
        raise ValueError("Expected a comments object.")
    for key, record in comments.items():
        fields = {"text", "original_sha256"}
        match = _KEY.fullmatch(key) if isinstance(key, str) else None
        if key != "experiment":
            fields.update(("question", "question_id"))
            if not match:
                raise ValueError(f"Invalid question key: {key!r}.")
        if (not isinstance(record, dict) or set(record) != fields
                or any(not isinstance(value, str)
                       for value in record.values())
                or not record["text"].strip()
                or not _HASH.fullmatch(record["original_sha256"])):
            raise ValueError(f"Invalid comment record: {key!r}.")
        if match and (match[1] != _digest(record["question"])
                      or not re.fullmatch(r"Q[0-9]+", record["question_id"])):
            raise ValueError(f"Inconsistent question identity: {key!r}.")


def _unique_object(items: list[tuple]) -> dict:
    """Reject duplicate JSON keys instead of silently losing comments.

    Parameters
    ----------
    items: list[tuple]
        Key and value pairs of one JSON object.

    Returns
    -------
    dict
        The same pairs as a mapping.

    Raises
    ------
    ValueError
        If a key occurs twice.

    """

    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}.")
        result[key] = value
    return result


def _read(path: Path) -> dict:
    """Read and validate one reviewer's file.

    Parameters
    ----------
    path: pathlib.Path
        File in the comments folder.

    Returns
    -------
    dict
        Its ``experiment``, ``username`` and ``comments``.

    Raises
    ------
    ValueError
        If the file is unreadable, malformed or named after another
        experiment or reviewer. The message names the file.

    """

    try:
        if path.is_symlink() or path.is_junction() or not path.is_file():
            raise ValueError("Expected a regular JSON file.")
        data = json.loads(path.read_text(encoding="utf-8"),
                          object_pairs_hook=_unique_object)
        if (not isinstance(data, dict)
                or set(data) != {"experiment", "username", "comments"}):
            raise ValueError("Expected experiment, username and comments.")
        if path != _path(path.parent, data["experiment"], data["username"]):
            raise ValueError("Filename does not match reviewer identity.")
        _validate_comments(data["comments"])
        return data
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def load_reviews(directory: Path, stem: str) -> dict[str, dict]:
    """Read every reviewer's comments on one experiment.

    Parameters
    ----------
    directory: pathlib.Path
        Folder with the comments, which may not exist yet.
    stem: str
        Experiment stem, without the suffix of the original workspace.

    Returns
    -------
    dict[str, dict]
        Validated comments by username, in alphabetical order.

    Raises
    ------
    ValueError
        If a file that belongs to the experiment is invalid.

    """

    _path(directory, stem, "reviewer")
    reviews = {}
    for path in sorted(directory.glob(f"{stem}_*.json")):
        data = _read(path)
        # A longer experiment stem may share this filename prefix.
        if data["experiment"] == stem:
            reviews[data["username"]] = data["comments"]
    return dict(sorted(reviews.items()))


def usernames(directory: Path) -> list[str]:
    """List everybody who has saved a comment.

    Parameters
    ----------
    directory: pathlib.Path
        Folder with the comments, which may not exist yet.

    Returns
    -------
    list[str]
        Usernames in alphabetical order.

    Raises
    ------
    ValueError
        If a file in the folder is invalid.

    """

    _path(directory, "experiment", "reviewer")
    return sorted({_read(path)["username"]
                   for path in directory.glob("*.json")})


def update_comments(
    existing: Mapping[str, dict],
    targets: Mapping[str, Target],
    edits: Mapping[str, str],
    reconfirm: Iterable[str] = (),
) -> dict[str, dict]:
    """Apply edits, erasures and reconfirmations in memory.

    Parameters
    ----------
    existing: Mapping[str, dict]
        Saved comments of one reviewer.
    targets: Mapping[str, Target]
        What can be commented on now, from ``review_targets``.
    edits: Mapping[str, str]
        New text by target key. Empty text erases the comment. Unchanged text
        keeps the answer that it was written for.
    reconfirm: Iterable[str], optional
        Keys of stale comments that also hold for the current answer.
        Defaults to none.

    Returns
    -------
    dict[str, dict]
        Updated comments. Those that were not edited are kept, also when
        their question is gone.

    Raises
    ------
    ValueError
        If a key is unknown, or a comment is reconfirmed whose question no
        longer exists.

    Notes
    -----
    A comment whose question is gone can be edited or erased.

    """

    confirmed = set(reconfirm)
    if confirmed - targets.keys():
        raise ValueError("Cannot reconfirm a missing original question.")
    updated = dict(existing)
    for key in edits.keys() | confirmed:
        old = existing.get(key)
        target = targets.get(key)
        if old is None and target is None:
            raise ValueError(f"Unknown comment target: {key!r}.")
        text = edits.get(key, old["text"] if old else "")
        if old is not None and text == old["text"] and key not in confirmed:
            continue
        text = text.strip()
        if not text:
            updated.pop(key, None)
        elif target is None:
            updated[key] = {**old, "text": text}
        else:
            record = {"text": text, "original_sha256": target.original_sha256}
            if target.question is not None:
                record.update(question=target.question,
                              question_id=target.question_id)
            updated[key] = record
    _validate_comments(updated)
    return updated


def save_review(directory: Path, stem: str, username: str, comments: dict,
                *, expected: dict) -> Path:
    """Save one reviewer's comments, replacing the file atomically.

    Parameters
    ----------
    directory: pathlib.Path
        Folder with the comments. It is created if it does not exist.
    stem: str
        Experiment stem.
    username: str
        Reviewer: lowercase ASCII letters, digits, underscores and hyphens.
    comments: dict
        Comments to save. An empty mapping removes the file.
    expected: dict
        Comments that the editor had loaded. If the file holds others by
        now, nothing is written.

    Returns
    -------
    pathlib.Path
        Path of the reviewer's file, also if it was removed.

    Raises
    ------
    ValueError
        If a name or comment is invalid, the file belongs to another
        experiment or reviewer, or it changed since it was loaded.

    """

    path = _path(directory, stem, username)
    _validate_comments(comments)
    previous = {}
    if path.exists():
        data = _read(path)
        if (data["experiment"], data["username"]) != (stem, username):
            raise ValueError(f"Reviewer filename collision: {path}")
        previous = data["comments"]
    if previous != expected:
        raise ValueError("Comments changed since loading; reload to edit.")
    if not comments:
        path.unlink(missing_ok=True)
        return path
    if comments == previous:
        return path

    directory.mkdir(exist_ok=True)
    data = {"experiment": stem, "username": username, "comments": comments}
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=directory,
            prefix=".review-", suffix=".tmp", delete=False,
        ) as file:
            temporary = Path(file.name)
            json.dump(data, file, ensure_ascii=False, indent=2,
                      sort_keys=True)
            file.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path
