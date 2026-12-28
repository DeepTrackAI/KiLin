"""Test the queue of pending changes with project types, in this process.

Project types are JSON files, so nothing is executed. What several processes
do with the queue is tested in ``test__management.py``.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin import plugins
from kilin.plugins import PendingPluginChange, PluginManagementError
from kilin.plugins import _management
from kilin.plugins._lifecycle import _gate
from kilin.tools import PLUGIN_API_VERSION
from tests.kilin._project_type_support import _type_data

_NAME = "example-type"


class TestPendingQueue(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self._store("store")
        self.drafts = self.root / "drafts"
        self.drafts.mkdir()
        self.draft = self.drafts / f"{_NAME}.json"
        self.old, self.new = (json.dumps(
            {**_type_data(), "version": version},
        ).encode() for version in ("0.1.0", "0.2.0"))
        self.draft.write_bytes(self.new)

    def _store(self, name):
        """Manage another, empty directory of plugins."""
        self.store = self.root / name
        self.target = self.store / "project_types" / f"{_NAME}.json"
        self.state = self.store / ".management"
        self.operation = self.state / "pending" / "project_types" / _NAME
        patcher = patch.object(_management, "plugin_directory",
                               return_value=self.store)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _activate(self):
        """Do what the first KíLín after all others have closed does."""
        with _gate(self.store) as state:
            _management._activate_pending(self.store, state)

    def _content(self):
        return self.target.read_bytes() if self.target.exists() else None

    def test_changes_wait_for_the_next_start(self):
        for change, before, after in (
            (lambda: plugins.install_project_type(self.draft),
             None, self.old),
            (lambda: plugins.update_project_type(self.draft),
             self.old, self.new),
            (lambda: plugins.uninstall_project_type(_NAME), self.new, None),
        ):
            self.draft.write_bytes(after or b"")
            queued = change()
            with self.subTest(action=queued.action):
                self.assertEqual(self._content(), before)
                self.assertEqual(plugins.pending_changes(), (queued,))
                self._activate()
                self.assertEqual(self._content(), after)
                self.assertEqual(plugins.pending_changes(), ())
                self.assertEqual(len(plugins.list_installed_plugins()),
                                 after is not None)
        for folder in ("staging", "retired"):
            self.assertEqual(list((self.state / folder).iterdir()), [])

    def test_only_one_change_of_a_plugin_waits(self):
        plugins.install_project_type(self.draft)
        for change in (
            lambda: plugins.install_project_type(self.draft),
            lambda: plugins.update_project_type(self.draft),
            lambda: plugins.uninstall_project_type(_NAME),
        ):
            with self.assertRaisesRegex(PluginManagementError,
                                        "already pending"):
                change()
        self._activate()
        with self.assertRaisesRegex(PluginManagementError, "explicit update"):
            plugins.install_project_type(self.draft)

    def test_wrong_requests_leave_nothing_behind(self):
        other = self.drafts / "Bad Name.json"
        other.write_bytes(self.new)
        folder = self.drafts / "folder.json"
        folder.mkdir()
        broken = self.drafts / "broken.json"
        broken.write_text("{", encoding="utf-8")
        for request, message in (
            (lambda: plugins.cancel_pending_change("theme", "a"), "category"),
            (lambda: plugins.cancel_pending_change("tool", "A-b"), "tool plu"),
            (lambda: plugins.cancel_pending_change("tool", None), "tool plu"),
            (lambda: plugins.cancel_pending_change("tool", "a"), "recover"),
            (lambda: plugins.uninstall_project_type("a" * 33), "plugin ID"),
            (lambda: plugins.uninstall_project_type(_NAME), "No installed"),
            (lambda: plugins.update_project_type(self.draft), "No installed"),
            (lambda: plugins.install_project_type(other), "plugin ID"),
            (lambda: plugins.install_project_type(folder), "regular JSON"),
            (lambda: plugins.install_project_type(broken), "JSON"),
            (lambda: plugins.install_project_type(self.drafts), "a .json"),
            (lambda: plugins.update_project_type(self.drafts), "a .json"),
            (lambda: plugins.install_tool(self.drafts), "trusted=True"),
            (lambda: plugins.update_tool(self.drafts), "trusted=True"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(
                    (ValueError, PluginManagementError), message,
                ):
                    request()
        self.assertEqual(plugins.pending_changes(), ())
        self.assertEqual(plugins.list_installed_plugins(), ())
        self.assertEqual(list((self.state / "staging").iterdir()), [])

    def test_a_draft_cannot_contain_the_store(self):
        tool = self.root / "my_tool"
        tool.mkdir()
        (tool / "__init__.py").write_text("PLUGIN = None", encoding="utf-8")
        self._store("my_tool/store")
        with self.assertRaisesRegex(ValueError, "recursively nested"):
            plugins.install_tool(tool, trusted=True)

    def test_links_are_not_installed(self):
        link = self.drafts / "linked.json"
        try:
            link.symlink_to(self.draft)
        except (NotImplementedError, OSError) as error:
            self.skipTest(f"Symbolic links are not available: {error}")
        with self.assertRaisesRegex(ValueError, "regular JSON"):
            plugins.install_project_type(link)

    def test_only_plugins_are_listed(self):
        self.target.parent.mkdir(parents=True)
        for name in (self.target.name, "notes.txt", "Bad Name.json"):
            (self.target.parent / name).write_bytes(self.old)
        tools = self.store / "tools"
        (tools / "a_tool").mkdir(parents=True)
        (tools / "Not-a-tool").mkdir()
        (tools / "file").write_text("", encoding="utf-8")
        self.assertEqual(
            [(item.kind, item.name) for item in
             plugins.list_installed_plugins()],
            [("tool", "a_tool"), ("project_type", _NAME)],
        )

    def test_a_failed_preparation_can_be_repeated(self):
        with patch.object(_management, "_retire",
                          side_effect=OSError("denied")):
            with self.assertRaisesRegex(OSError, "denied"):
                plugins.install_project_type(self.draft)
        plugins.install_project_type(self.draft)
        self.assertEqual(len(plugins.pending_changes()), 1)

    def _interrupted(self, number, action, payload, backup, target):
        """Write the files that an interrupted activation can leave."""
        self._store(f"store{number}")
        change = PendingPluginChange("project_type", _NAME, action)
        if action != "remove":
            change = _management._validate_payload(change, self.draft,
                                                   runtime=True)
        for path, content in (
            (self.operation / "payload" / self.target.name, payload),
            (self.operation / "backup", backup), (self.target, target),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            if content is not None:
                path.write_bytes(content)
        self._journal(change)

    def _journal(self, change):
        (self.operation / "change.json").write_text(json.dumps({
            "format": _management.PENDING_OPERATION_FORMAT_VERSION,
            **asdict(change),
        }), encoding="utf-8")

    def test_every_interrupted_activation_ends_in_a_known_state(self):
        old, new = self.old, self.new
        for number, (
            action, payload, backup, target, message, after,
        ) in enumerate((
            # It was finished, apart from the queue.
            ("install", None, None, new, None, new),
            ("update", None, old, new, None, new),
            ("remove", None, old, None, None, None),
            # It is done now.
            ("install", new, None, None, None, new),
            ("update", new, old, None, None, new),
            ("remove", None, None, old, None, None),
            # It cannot be done, so everything stays and tells why.
            ("install", None, None, None, "staged entry is missing", None),
            ("install", new, None, old, "already exists", old),
            ("install", old, None, None, "changed after validation", None),
            ("update", None, old, None, "staged entry is missing", old),
            ("update", new, None, None, "destination is missing", None),
            ("update", old, None, old, "changed after validation", old),
            ("remove", None, None, None, "entry is missing", None),
        )):
            with self.subTest(action=action, payload=payload is not None,
                              backup=backup is not None, target=target):
                self._interrupted(number, action, payload, backup, target)
                self._activate()
                self.assertEqual(self._content(), after)
                left = plugins.pending_changes()
                self.assertEqual(len(left), message is not None)
                for change in left:
                    self.assertIn(message, change.error)
                    plugins.cancel_pending_change("project_type", _NAME)
                    self.assertEqual(self._content(), after)

    def test_unclear_states_are_not_touched(self):
        old, new = self.old, self.new
        for number, (action, payload, backup, target) in enumerate((
            ("install", new, old, None), ("install", None, old, new),
            ("update", None, old, old), ("update", new, old, new),
            ("remove", None, old, new),
        )):
            with self.subTest(action=action, payload=payload is not None,
                              target=target is not None):
                self._interrupted(number, action, payload, backup, target)
                with self.assertRaisesRegex(PluginManagementError,
                                            "Ambiguous interrupted"):
                    self._activate()
                self.assertEqual(self._content(), target)
                self.assertEqual((self.operation / "backup").read_bytes(),
                                 backup)
                with self.assertRaisesRegex(PluginManagementError,
                                            "Recover interrupted"):
                    plugins.cancel_pending_change("project_type", _NAME)

    def test_a_published_installation_cannot_be_cancelled(self):
        for number, (content, left) in enumerate((
            (self.new, 0), (self.old, 1),
        )):
            with self.subTest(edited=bool(left)):
                self._interrupted(number, "install", None, None, content)
                with self.assertRaisesRegex(PluginManagementError,
                                            "Recover published"):
                    plugins.cancel_pending_change("project_type", _NAME)
                self._activate()
                self.assertEqual(self._content(), content)
                self.assertEqual(len(plugins.pending_changes()), left)

    def test_a_backup_that_cannot_be_restored_stops_the_start(self):
        self._interrupted(0, "update", None, self.old, None)
        with patch.object(Path, "rename", side_effect=OSError("denied")):
            with self.assertRaisesRegex(PluginManagementError,
                                        "Cannot restore plugin backup"):
                self._activate()
        self.assertEqual((self.operation / "backup").read_bytes(), self.old)
        self._activate()
        self.assertEqual(self._content(), self.old)

    def test_damaged_queues_stop_the_start(self):
        def folder(path):
            path.unlink()
            path.mkdir()

        change = self.operation / "change.json"
        for number, (damage, message) in enumerate((
            (lambda: change.unlink(), "Missing regular operation manifest"),
            (lambda: folder(change), "Missing regular operation manifest"),
            (lambda: change.write_text("[]"), "Cannot recover"),
            (lambda: self._journal(replace(self.change, name="other")),
             "does not match its queue"),
            (lambda: self._journal(replace(self.change, action="copy")),
             "does not match its queue"),
            (lambda: self._journal(replace(self.change, error="Failed")),
             "does not match its queue"),
            (lambda: (self.operation / "error.txt").mkdir(),
             "Invalid activation diagnostic"),
            (lambda: (self.operation.parent / "file").write_text(""),
             "Expected an ordinary operation directory"),
            (lambda: (self.state / "staging" / "other").mkdir(),
             "Invalid staging entry"),
            (lambda: (self.state / "staging" / f"stage-{'a' * 32}")
             .write_text(""), "Invalid staging directory"),
        )):
            with self.subTest(number=number, message=message):
                self._store(f"store{number}")
                change = self.operation / "change.json"
                self.change = plugins.install_project_type(self.draft)
                damage()
                with self.assertRaisesRegex(PluginManagementError, message):
                    self._activate()
                self.assertIsNone(self._content())

    def test_leftovers_of_an_interrupted_cleanup_are_removed(self):
        for path in (self.state / "retired" / "abc" / "payload",
                     self.state / "staging" / f"stage-{'a' * 32}"):
            path.mkdir(parents=True)
        (self.state / "retired" / "file").write_text("", encoding="utf-8")
        self._activate()
        self.assertEqual(
            [path.name for path in (self.state / "retired").iterdir()],
            ["file"],
        )
        self.assertEqual(list((self.state / "staging").iterdir()), [])

    def test_a_tool_for_another_api_is_not_activated(self):
        """KíLín can be updated while a change waits."""
        tool = self.root / "my_tool"
        tool.mkdir()
        (tool / "__init__.py").write_text("PLUGIN = None", encoding="utf-8")
        digest = plugins.validate_tool(tool).sha256
        change = PendingPluginChange(
            "tool", "my_tool", "install", sha256=digest, version="0.1.0",
            api_version=PLUGIN_API_VERSION,
        )
        self.assertEqual(
            _management._validate_payload(change, tool, runtime=False),
            change,
        )
        with self.assertRaisesRegex(ValueError, "no longer compatible"):
            _management._validate_payload(
                replace(change, api_version=PLUGIN_API_VERSION + 1), tool,
                runtime=False,
            )

    def test_digest_of_a_type_is_that_of_its_file(self):
        plugins.install_project_type(self.draft)
        [change] = plugins.pending_changes()
        self.assertEqual(change.sha256, sha256(self.new).hexdigest())
        self.assertEqual(change.version, "0.2.0")


if __name__ == "__main__":
    unittest.main()
