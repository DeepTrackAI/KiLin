"""Identify the source code that a system-test run executes.

The results of a run belong to the code that produced them. A checkout can
be switched or edited while a long run or a notebook kernel is still using
the modules it imported earlier. Its later results would then be attributed
to code that never ran.

Key Features
------------
- Name the branch, commit and local changes of a KíLín checkout, or the
  package digest of an installed distribution.
- Refuse a KíLín source that changed on disk after its first use.
- Identify the Git checkout of a test repository in the same form.

Module Structure
----------------
- ``kilin_source``

    The KíLín source that this process runs.

- ``git_source``

    The state of any other Git checkout, such as a suite's own repository.

- ``source_label``

    One line that describes either of them.

Examples
--------
>>> from kilin.system_testing.source_identity import source_label
>>> source_label({"git_revision": "ffdc289754af", "git_branch": "develop",
...               "git_dirty": False})
'develop @ ffdc289, clean'

"""

from __future__ import annotations

from pathlib import Path
import subprocess

import kilin

from .replay_management import _environment

__all__ = ["git_source", "kilin_source", "source_label"]

# The KíLín source identified when this process first asked for it.
_first_source: dict | None = None


def _git(checkout: Path, *arguments: str) -> str | None:
    """Return the output of one Git command.

    Parameters
    ----------
    checkout: pathlib.Path
        Directory in which the command runs.
    *arguments: str
        Git command and its options.

    Returns
    -------
    str | None
        Output without surrounding whitespace, or None if Git is missing or
        the command fails, for example outside a checkout.

    """

    try:
        return subprocess.check_output(
            ["git", "-C", str(checkout), *arguments], text=True,
            stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _branch(checkout: Path) -> str | None:
    """Name the branch of a checkout.

    Parameters
    ----------
    checkout: pathlib.Path
        Git checkout.

    Returns
    -------
    str | None
        Branch name, or None when detached or unknown.

    """

    branch = _git(checkout, "rev-parse", "--abbrev-ref", "HEAD")
    return None if branch in (None, "HEAD") else branch


def kilin_source() -> dict:
    """Identify the KíLín source code that this process runs.

    The first call records the source on disk; make it right after importing
    KíLín. Later calls require the same source: Python keeps running the
    modules it already imported, so a checkout that was switched or edited
    meanwhile would otherwise be reported although it is not executed.

    Returns
    -------
    dict
        ``path`` of the imported package, its ``version`` and
        ``package_sha256`` and, for a Git checkout, ``git_revision``,
        ``git_branch`` (None when detached) and ``git_dirty`` (changes in the
        package). The Git values are None for an installed distribution.

    Raises
    ------
    RuntimeError
        If the source on disk has changed since the first call.

    """

    global _first_source

    environment = _environment()
    package = Path(kilin.__file__).resolve().parent
    source = {
        "path": str(package),
        "version": environment["kilin_version"],
        "package_sha256": environment["package_sha256"],
        "git_revision": environment["git_revision"],
        "git_branch": (_branch(package.parent)
                       if environment["git_revision"] else None),
        "git_dirty": environment["git_dirty"],
    }
    if _first_source is None:
        _first_source = source
    elif source != _first_source:
        raise RuntimeError(
            "KíLín changed on disk after this process imported it ("
            f"{source_label(_first_source)} → {source_label(source)}). "
            "Start a new process or notebook kernel; results would not "
            "match the recorded source."
        )
    return dict(source)


def git_source(directory: str | Path) -> dict:
    """Identify the Git checkout that contains a directory.

    Parameters
    ----------
    directory: str | pathlib.Path
        Directory inside the checkout, such as the root of a test suite.

    Returns
    -------
    dict
        ``path`` of the directory with the checkout's ``git_revision``,
        ``git_branch`` (None when detached) and ``git_dirty`` (changes to
        tracked files). The Git values are None outside a checkout.

    """

    directory = Path(directory).resolve()
    revision = _git(directory, "rev-parse", "HEAD")
    branch = dirty = None
    if revision:
        branch = _branch(directory)
        status = _git(directory, "status", "--porcelain",
                      "--untracked-files=no")
        dirty = None if status is None else bool(status)
    return {"path": str(directory), "git_revision": revision or None,
            "git_branch": branch, "git_dirty": dirty}


def source_label(source: dict) -> str:
    """Describe a source in one line.

    Parameters
    ----------
    source: dict
        Result of ``kilin_source`` or ``git_source``.

    Returns
    -------
    str
        Branch, short commit and local changes; the package digest of an
        installed distribution; or that it is no Git checkout.

    """

    if not source.get("git_revision"):
        if source.get("package_sha256"):
            return f"installed package {source['package_sha256'][:12]}"
        return "not a Git checkout"
    branch = source.get("git_branch") or "detached"
    state = "with local changes" if source.get("git_dirty") else "clean"
    return f"{branch} @ {source['git_revision'][:7]}, {state}"
