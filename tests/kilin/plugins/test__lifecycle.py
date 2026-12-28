"""Test the locks that keep plugins unchanged while KíLín runs.

What happens between several running programs is tested in
``test__management.py``.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import errno
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.plugins import PluginManagementError
from kilin.plugins import _lifecycle


class TestPluginLocks(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.state = self.root / ".management"
        self.held = set()
        self.addCleanup(lambda: [os.close(fd) for fd in self.held])

    def _lock(self, path):
        """Hold a lock as another program does."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = _lifecycle._try_lock(path)
        self.assertIsNotNone(fd)
        self.held.add(fd)
        return fd

    def _release(self, fd):
        self.held.remove(fd)
        os.close(fd)

    def test_gate_waits_for_another_program_and_gives_up(self):
        fd = self._lock(self.state / "gate.lock")
        with patch.object(_lifecycle, "_GATE_TIMEOUT", 0.05):
            with self.assertRaisesRegex(PluginManagementError, "is busy"):
                with _lifecycle._gate(self.root):
                    self.fail("Two programs have the gate.")
        with patch.object(_lifecycle, "sleep",
                          side_effect=lambda _: self._release(fd)) as wait:
            with _lifecycle._gate(self.root) as state:
                self.assertEqual(state, self.state)
                with self.assertRaisesRegex(PluginManagementError,
                                            "Recursive"):
                    with _lifecycle._gate(self.root):
                        self.fail("The gate is open twice.")
        wait.assert_called_once()
        self.assertIsNone(_lifecycle._GATE_FD)

    def test_store_that_cannot_be_used_is_reported(self):
        store = self.root / "store"
        store.write_text("A file", encoding="utf-8")
        with self.assertRaisesRegex(PluginManagementError,
                                    "Cannot coordinate"):
            with _lifecycle._gate(store):
                self.fail("A file is no store.")
        self.state.mkdir()
        (self.state / "gate.lock").mkdir()
        with self.assertRaises(PluginManagementError):
            with _lifecycle._gate(self.root):
                self.fail("A folder is no lock.")

    def test_links_and_other_files_are_no_locks(self):
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        link = self.root / "link"
        try:
            link.symlink_to(elsewhere, target_is_directory=True)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symbolic links are not available: {error}")
        for action, message in (
            (lambda: _lifecycle._directory(link), "Linked plugin directory"),
            (lambda: _lifecycle._try_lock(link), "Linked plugin lock"),
        ):
            with self.assertRaisesRegex(PluginManagementError, message):
                action()
        path = self.root / "lock"
        with patch.object(_lifecycle.stat, "S_ISREG", return_value=False):
            with self.assertRaisesRegex(PluginManagementError,
                                        "Invalid plugin lock"):
                _lifecycle._try_lock(path)
        self.assertTrue(stat.S_ISREG(path.stat().st_mode))
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_only_a_taken_lock_means_that_it_is_taken(self):
        path = self.root / "lock"
        self._lock(path)
        self.assertIsNone(_lifecycle._try_lock(path))
        system = "msvcrt" if os.name == "nt" else "fcntl"
        with patch.object(_lifecycle, system) as locks:
            locks.flock.side_effect = OSError(errno.EIO, "broken")
            locks.locking.side_effect = OSError(errno.EIO, "broken")
            with self.assertRaisesRegex(OSError, "broken"):
                _lifecycle._try_lock(self.root / "other")

    def test_leases_of_ended_programs_are_removed(self):
        leases = self.state / "leases"
        ended = leases / "ended.lease"
        self._release(self._lock(ended))
        self.assertFalse(_lifecycle._active_leases(self.state))
        self.assertFalse(ended.exists())
        running = leases / "running.lease"
        fd = self._lock(running)
        self.assertTrue(_lifecycle._active_leases(self.state))
        self.assertTrue(running.exists())
        with patch.multiple(_lifecycle, _LEASE_PATH=running, _LEASE_FD=fd):
            self.assertTrue(_lifecycle._active_leases(self.state))
        self._release(fd)
        (leases / "notes.txt").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(PluginManagementError,
                                    "Invalid runtime lease"):
            _lifecycle._active_leases(self.state)

    def test_a_program_keeps_its_store(self):
        with patch.multiple(
            _lifecycle, _LEASE_FD=None, _LEASE_PATH=None, _LEASE_ROOT=None,
        ), patch.object(_lifecycle, "plugin_directory",
                        return_value=self.root) as store:
            with patch.object(_lifecycle, "_try_lock", side_effect=[
                os.open(os.devnull, os.O_RDONLY), None,
            ]):
                with self.assertRaisesRegex(PluginManagementError,
                                            "Cannot acquire runtime lease"):
                    _lifecycle._ensure_runtime()
            self.assertEqual(_lifecycle._ensure_runtime(), self.root)
            self.held.add(_lifecycle._LEASE_FD)
            [lease] = (self.state / "leases").iterdir()
            self.assertEqual(lease, _lifecycle._LEASE_PATH)
            self.assertEqual(_lifecycle._ensure_runtime(), self.root)
            store.return_value = self.root / "other"
            with self.assertRaisesRegex(PluginManagementError,
                                        "Cannot switch plugin stores"):
                _lifecycle._ensure_runtime()
            _lifecycle._end_runtime()
            self.held.clear()
            self.assertIsNone(_lifecycle._LEASE_FD)
            self.assertFalse(_lifecycle._active_leases(self.state))

    def test_a_copy_of_the_process_has_no_open_gate(self):
        """Another program that is started this way must not hold it."""
        fd = self._lock(self.state / "gate.lock")
        mutex = _lifecycle._MUTEX
        with patch.multiple(_lifecycle, _GATE_FD=fd, _MUTEX=mutex):
            _lifecycle._before_fork()
            _lifecycle._after_fork_parent()
            self.assertEqual(_lifecycle._GATE_FD, fd)
            _lifecycle._after_fork()
            self.held.clear()
            self.assertIsNone(_lifecycle._GATE_FD)
            self.assertIsNot(_lifecycle._MUTEX, mutex)
        with self.assertRaises(OSError):
            os.fstat(fd)
        with _lifecycle._gate(self.root):
            pass


if __name__ == "__main__":
    unittest.main()
