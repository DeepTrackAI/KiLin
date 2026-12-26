"""Coordinate plugin activation across cooperating KíLín processes.

A short exclusive gate serializes management operations and runtime startup.
Each runtime holds a separate OS-locked lease file until process exit. This
allows concurrent readers on POSIX and Windows without a PID-based registry.
Pending changes activate only before the first lease of a new runtime cohort.
The lease survives a POSIX fork through the inherited open-file description;
executing a new program closes the noninheritable descriptor.

Key Features
------------
- Stable coordination files outside discovered plugin packages.
- Crash-released OS locks and deterministic stale-lease collection.
- No disk access on importing the authoring API or resolving its path.

Module Structure
----------------
- ``_gate`` serializes changes to management state.
- ``_ensure_runtime`` acquires the process-lifetime lease before discovery;
  ``_end_runtime`` gives it back at exit.
- ``_active_leases`` checks for cooperating live runtimes under the gate.

Examples
--------
>>> from kilin.plugins import plugin_directory
>>> plugin_directory().is_absolute()
True

"""

from contextlib import contextmanager
import errno
import os
from pathlib import Path
import stat
from threading import RLock
from time import monotonic, sleep
from typing import Iterator
from uuid import uuid4

from kilin._paths import is_linked
from kilin.plugins._paths import plugin_directory

if os.name == "nt":
    import msvcrt
else:
    import fcntl

__all__ = []


class PluginManagementError(RuntimeError):
    """Indicate a plugin operation or lifecycle coordination failure."""


_MUTEX = RLock()
_GATE_FD: int | None = None
_LEASE_FD: int | None = None
_LEASE_PATH: Path | None = None
_LEASE_ROOT: Path | None = None
_GATE_TIMEOUT = 15.0


def _directory(path: Path) -> Path:
    """Create or verify an ordinary owned directory.

    Parameters
    ----------
    path: pathlib.Path
        Directory beneath an already verified parent.

    Returns
    -------
    pathlib.Path
        The verified directory.

    Raises
    ------
    PluginManagementError
        If it is a link or something else than a directory.

    """

    if is_linked(path):
        raise PluginManagementError(f"Linked plugin directory: {path}")
    path.mkdir(exist_ok=True)
    if is_linked(path) or not path.is_dir():
        raise PluginManagementError(f"Expected plugin directory: {path}")
    return path


def _try_lock(path: Path) -> int | None:
    """Lock a stable companion file, returning None only on contention.

    Parameters
    ----------
    path: pathlib.Path
        Regular coordination file under a verified directory.

    Returns
    -------
    int | None
        Owned descriptor, or None when another owner holds the lock.

    Raises
    ------
    PluginManagementError
        If the file is a link or not a regular file.
    OSError
        If it cannot be opened or locked for another reason.

    Notes
    -----
    Close descriptors to release locks. In particular do not explicitly
    unlock a POSIX lease inherited by another process through fork.

    """

    if is_linked(path):
        raise PluginManagementError(f"Linked plugin lock: {path}")
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PluginManagementError(f"Invalid plugin lock: {path}")
        try:
            if os.name == "nt":
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if (error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK)
                    or getattr(error, "winerror", None) in (32, 33)):
                os.close(fd)
                return None
            raise
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def _gate(root: Path) -> Iterator[Path]:
    """Serialize short filesystem transactions for the captured store.

    Parameters
    ----------
    root: pathlib.Path
        Canonical user plugin directory.

    Yields
    ------
    pathlib.Path
        Verified private management directory while the gate is held.

    Raises
    ------
    PluginManagementError
        If this process already holds the gate, another one does not release
        it in time, or the store cannot be used.

    """

    global _GATE_FD
    with _MUTEX:
        if _GATE_FD is not None:
            raise PluginManagementError("Recursive plugin management gate.")
        try:
            root.mkdir(parents=True, exist_ok=True)
            state = _directory(root / ".management")
            deadline = monotonic() + _GATE_TIMEOUT
            while (fd := _try_lock(state / "gate.lock")) is None:
                if monotonic() >= deadline:
                    raise PluginManagementError(
                        "Plugin management is busy in another process."
                    )
                sleep(0.025)
            _GATE_FD = fd
        except OSError as error:
            raise PluginManagementError(
                f"Cannot coordinate plugin directory {root}: {error}"
            ) from error
        try:
            yield state
        finally:
            _GATE_FD = None
            os.close(fd)


def _active_leases(state: Path) -> bool:
    """Collect abandoned leases and detect active readers under the gate.

    Parameters
    ----------
    state: pathlib.Path
        Verified management directory while the gate is held.

    Returns
    -------
    bool
        Whether any runtime lease remains locked.

    Raises
    ------
    PluginManagementError
        If the folder contains anything else than leases.

    """

    active = False
    leases = _directory(state / "leases")
    for path in sorted(leases.iterdir()):
        if path.suffix != ".lease" or is_linked(path) or not path.is_file():
            raise PluginManagementError(f"Invalid runtime lease: {path}")
        if path == _LEASE_PATH and _LEASE_FD is not None:
            active = True
            continue
        fd = _try_lock(path)
        if fd is None:
            active = True
        else:
            os.close(fd)
            # No new lease can appear at this name while the gate is held.
            path.unlink()
    return active


def _ensure_runtime() -> Path:
    """Reserve the current installation for the entire process lifetime.

    Returns
    -------
    pathlib.Path
        Captured plugin directory, with pending changes applied only if
        no earlier runtime is still using it.

    Raises
    ------
    PluginManagementError
        If the store cannot be used, or a pending change cannot be recovered.

    Notes
    -----
    Catalog access and desktop startup share this boundary. Do not release
    the lease when a workspace or engine closes: lazy imports and resource
    reads remain possible until the process exits.

    """

    global _LEASE_FD, _LEASE_PATH, _LEASE_ROOT
    root = plugin_directory()
    with _MUTEX:
        if _LEASE_FD is not None:
            if root != _LEASE_ROOT:
                raise PluginManagementError("Cannot switch plugin stores.")
            return root
        with _gate(root) as state:
            if not _active_leases(state):
                from kilin.plugins._management import _activate_pending

                _activate_pending(root, state)
            path = _directory(state / "leases") / (uuid4().hex + ".lease")
            fd = _try_lock(path)
            if fd is None:
                raise PluginManagementError("Cannot acquire runtime lease.")
            _LEASE_FD, _LEASE_PATH, _LEASE_ROOT = fd, path, root
    return root


def _end_runtime() -> None:
    """Release the lease of this process, which is about to end.

    Only for whoever removes the plugin directory at exit: Windows removes no
    file that is open. Everybody else leaves the lease to the end of the
    process, because code can still be read from the directory.

    """

    global _LEASE_FD
    with _MUTEX:
        if _LEASE_FD is not None:
            os.close(_LEASE_FD)
            _LEASE_FD = None


def _before_fork() -> None:
    """Avoid inheriting a gate or lease halfway through acquisition."""

    _MUTEX.acquire()


def _after_fork_parent() -> None:
    """Resume management in the parent after creating a child."""

    _MUTEX.release()


def _after_fork() -> None:
    """Reset the gate mutex but retain any inherited runtime lease.

    The child may still use the parent's imported code. Keep the shared
    open-file description until both processes exit; close an inherited
    short gate descriptor without unlocking the parent's lock.

    """

    global _MUTEX, _GATE_FD
    _MUTEX = RLock()
    if _GATE_FD is not None:
        os.close(_GATE_FD)
        _GATE_FD = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(
        before=_before_fork, after_in_parent=_after_fork_parent,
        after_in_child=_after_fork,
    )
