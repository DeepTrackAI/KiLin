"""Check what happens to files that are dragged over the window and dropped.

The tests need PySide6, but no Qt application: the events are stand-ins.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from tests.kilin.gui._window_support import window_module

BOUNDS = {
    "x": 0, "y": 0, "width": 100, "height": 50,
    "folders": [
        {"name": "outputs", "x": 0, "y": 60, "width": 100, "height": 100},
        # Drawn inside its parent.
        {"name": "outputs/deep", "x": 10, "y": 80, "width": 80, "height": 20},
        {"name": "templates", "x": 0, "y": 200, "width": 100, "height": 20},
        "damaged",
    ],
}


class TestDrops(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.window = window_module()

    def setUp(self) -> None:
        self.view = MagicMock()
        for name in ("_target", "_local_drag"):
            method = getattr(self.window.SourceDropView, name)
            setattr(self.view, name,
                    lambda event, method=method: method(self.view, event))
        self._call("set_drop_target", json.dumps(BOUNDS))

    def _call(self, name, *arguments):
        return getattr(self.window.SourceDropView, name)(
            self.view, *arguments)

    def _event(self, x, y, *urls):
        event = MagicMock()
        event.position.return_value = self.window.QRectF(
            x, y, 0, 0).topLeft()
        urls = [self.window.QUrl(url) for url in urls or ("file:///a.md",)]
        event.mimeData.return_value = SimpleNamespace(
            urls=lambda: urls, hasUrls=lambda: bool(urls))
        return event

    def test_deepest_folder_below_the_pointer(self) -> None:
        for x, y, target in ((5, 5, "sources"), (5, 70, "outputs"),
                             (20, 90, "outputs/deep"),
                             (5, 210, "templates"), (5, 190, None)):
            with self.subTest(x=x, y=y):
                self.assertEqual(
                    self._call("_target", self._event(x, y)), target)

    def test_drop_on_the_sources_and_on_a_folder(self) -> None:
        urls = ("file:///a.md", "file:///folder/b.md")
        paths = [self.window.QUrl(url).toLocalFile() for url in urls]
        event = self._event(5, 5, *urls)
        self._call("dropEvent", event)
        self.view.pathsDropped.emit.assert_called_once_with(paths)
        self.view.folderDropped.emit.assert_not_called()
        event.acceptProposedAction.assert_called_once_with()
        self.view.pathsDropped.emit.reset_mock()
        self._call("dropEvent", self._event(20, 90, *urls))
        self.view.folderDropped.emit.assert_called_once_with(
            "outputs/deep", paths)
        self.view.pathsDropped.emit.assert_not_called()
        self.view.dragChanged.emit.assert_called_with(False)

    def test_other_places_and_remote_files_are_refused(self) -> None:
        for event in (self._event(5, 190),
                      self._event(5, 5, "https://example.org/a.md"),
                      self._event(5, 5, "file:///a.md",
                                  "https://example.org/a.md")):
            self._call("dropEvent", event)
            event.ignore.assert_called_once_with()
            event.acceptProposedAction.assert_not_called()
        self.view.pathsDropped.emit.assert_not_called()
        self.view.folderDropped.emit.assert_not_called()

    def test_drag_enters_where_something_can_be_dropped(self) -> None:
        event = self._event(5, 190)
        self._call("dragEnterEvent", event)
        event.acceptProposedAction.assert_called_once_with()
        self.view.dragChanged.emit.assert_called_once_with(True)
        # No place on the page: the start screen while something runs.
        self.view.dragChanged.emit.reset_mock()
        self._call("set_drop_target", "{}")
        event = self._event(5, 5)
        self._call("dragEnterEvent", event)
        event.ignore.assert_called_once_with()
        self.view.dragChanged.emit.assert_not_called()

    def test_drag_moves_over_the_page(self) -> None:
        for x, y, accepted in ((5, 5, True), (5, 190, False)):
            event = self._event(x, y)
            self._call("dragMoveEvent", event)
            self.assertEqual(event.acceptProposedAction.called, accepted)
            self.assertEqual(event.ignore.called, not accepted)


if __name__ == "__main__":
    unittest.main()
